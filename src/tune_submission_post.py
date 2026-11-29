"""Calibrate and verify exact conservative weights for Sprint-85 v1 Kaggle submission."""
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from scipy.special import logsumexp, softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

sys.path.insert(0, "I:/llm/sprint_85/src")
from run_phase1_tracks import (
    apply_typographic_invariants,
    extract_stylometry,
    infer_prompt_clusters,
    run_realistic_mc_simulator,
    soft_cluster_repulsion,
    zscore_rows,
)

OUT_DIR = Path("I:/llm/sprint_85")
TRAIN_PATH = Path("I:/llm/workspace/work/kaggle_official_train_mirror.csv")
POOL_PATH = Path("I:/llm/workspace/work/original_external_assets/ntl_open_pool.parquet")
MANIFEST_PATH = OUT_DIR / "data/clean_pool_manifest.parquet"
SPLIT_DIR = Path("I:/llm/workspace/work/public_oof/ntl-native-q8-multidepth-fivefold-0679")
WEMM_PATH = Path("I:/llm/workspace/work/public_oof/ntl-native-wemm4-fivefold-0679/oof_reference.npz")
HELD_PATH = Path("I:/llm/workspace/work/calibrator_trial/heldout_scores.npz")
FLASH_FEAT_PATH = Path("I:/llm/workspace/work/pb115_validation/flash_features.csv")
GLM53_FEAT_PATH = Path("I:/llm/workspace/work/pb115_validation/glm53_features.csv")
PAIRED_FEAT_PATH = Path("I:/llm/workspace/work/pb115_validation/paired_token_features.parquet")
SPEC_PATH = Path("I:/llm/workspace/work/pb115_validation/spec.json")


def build_pb_matrices(ff, gf, pf, spec, stylo):
    """Build exact 115-dim PB115 and 212-dim PB212 (115 + 18 extra diffs + 79 stylo)."""
    F = pd.concat([ff.add_prefix("flash:"), gf.add_prefix("glm53:")], axis=1)
    for c in spec["diff_features"]:
        F[f"d:{c}"] = F[f"flash:{c}"] - F[f"glm53:{c}"]
    X_54 = F[spec["features_54"]].to_numpy(np.float64)
    X_61 = pf[spec["features_61"]].to_numpy(np.float64)
    X_115 = np.hstack([X_54, X_61]).astype(np.float32)

    # Extra summary diffs not already in spec['diff_features']
    extra_diff_cols = [c for c in ff.columns if c not in spec["diff_features"]]
    X_extra_diffs = (gf[extra_diff_cols].to_numpy(np.float32) - ff[extra_diff_cols].to_numpy(np.float32))
    assert X_extra_diffs.shape[1] == 18, f"Expected 18 extra diffs, got {X_extra_diffs.shape[1]}"
    X_212 = np.nan_to_num(np.hstack([X_115, X_extra_diffs, stylo]), nan=0.0, posinf=0.0, neginf=0.0)
    assert X_212.shape[1] == 212, f"Expected 212 dims, got {X_212.shape[1]}"
    return X_115, X_212


def propagate_glm_cluster_delta(p_post, p_base, clusters, delta_w=0.25):
    """Propagate post-GLM log-probability shifts negatively to same-cluster peers."""
    if delta_w <= 0.0:
        return p_post
    lp_post = np.log(np.clip(p_post, 1e-12, 1.0))
    lp_base = np.log(np.clip(p_base, 1e-12, 1.0))
    delta = np.clip(lp_post - lp_base, -2.5, 2.5)
    out = lp_post.copy()
    counts = np.bincount(clusters)
    for cid in np.where(counts >= 2)[0]:
        sub = np.where(clusters == cid)[0]
        k = len(sub)
        scale = min(1.0, (k - 1) / 6.0)
        d_sum = delta[sub].sum(axis=0, keepdims=True)
        # Peer mean shift excluding self
        d_other = (d_sum - delta[sub]) / max(1, k - 1)
        out[sub] -= (delta_w * scale) * d_other
    return softmax(out, axis=1)


def main():
    t0 = time.time()
    tr = pd.read_csv(TRAIN_PATH)
    held = np.load(HELD_PATH, allow_pickle=True)
    q8 = np.load(SPLIT_DIR / "oof_reference.npz")
    wemm = np.load(WEMM_PATH)
    spec = json.loads(SPEC_PATH.read_text())

    ff = pd.read_csv(FLASH_FEAT_PATH, dtype={"id": str}).set_index("id").loc[tr["id"]]
    gf = pd.read_csv(GLM53_FEAT_PATH, dtype={"id": str}).set_index("id").loc[tr["id"]]
    pf = pd.read_parquet(PAIRED_FEAT_PATH).loc[tr["id"]]
    assert list(pf.index) == tr["id"].tolist()

    labels = sorted(tr["model"].unique())
    lbl2i = {l: i for i, l in enumerate(labels)}
    # Reorder q8, wemm, held to sorted labels!
    held_labels = list(held["labels"])
    perm = [held_labels.index(l) for l in labels]
    q8_p = q8["plain"][:, perm]
    q8_c = q8["centered"][:, perm]
    wm_p = wemm["plain"][:, perm]
    wm_c = wemm["centered"][:, perm]

    y = np.array([lbl2i[m] for m in tr["model"].values], dtype=np.int64)
    prompts = tr["prompt_id"].values
    texts = tr["text"].fillna("").astype(str).tolist()

    folds = []
    for k in range(5):
        sp = json.loads((SPLIT_DIR / f"fold{k}/split.json").read_text())
        folds.append((np.array(sp["training_rows"], dtype=np.int64), np.array(sp["validation_rows"], dtype=np.int64)))

    stylo = np.nan_to_num(extract_stylometry(texts), nan=0.0, posinf=0.0, neginf=0.0)
    X_115, X_212 = build_pb_matrices(ff, gf, pf, spec, stylo)

    # 1. Compare PB115 vs PB212 5-fold OOF
    oof_pb115 = np.zeros((len(tr), 18))
    oof_pb212 = np.zeros((len(tr), 18))
    for f_i, (tr_i, va_i) in enumerate(folds):
        sc1 = StandardScaler().fit(X_115[tr_i])
        lr1 = LogisticRegression(C=0.025, max_iter=600).fit(sc1.transform(X_115[tr_i]), y[tr_i])
        xg1 = XGBClassifier(
            n_estimators=220, max_depth=3, learning_rate=0.03, subsample=0.8,
            colsample_bytree=0.7, reg_alpha=1.0, reg_lambda=5.0,
            tree_method="hist", device="cuda", random_state=42 + f_i,
        ).fit(sc1.transform(X_115[tr_i]), y[tr_i])
        oof_pb115[va_i] = np.log(np.clip(0.55 * lr1.predict_proba(sc1.transform(X_115[va_i])) + 0.45 * xg1.predict_proba(sc1.transform(X_115[va_i])), 1e-8, 1.0))

        sc2 = StandardScaler().fit(X_212[tr_i])
        lr2 = LogisticRegression(C=0.025, max_iter=600).fit(sc2.transform(X_212[tr_i]), y[tr_i])
        xg2 = XGBClassifier(
            n_estimators=260, max_depth=3, learning_rate=0.03, subsample=0.8,
            colsample_bytree=0.65, reg_alpha=1.0, reg_lambda=4.5,
            tree_method="hist", device="cuda", random_state=42 + f_i,
        ).fit(sc2.transform(X_212[tr_i]), y[tr_i])
        oof_pb212[va_i] = np.log(np.clip(0.45 * lr2.predict_proba(sc2.transform(X_212[va_i])) + 0.55 * xg2.predict_proba(sc2.transform(X_212[va_i])), 1e-8, 1.0))

    print(f"PB115 solo BA: {balanced_accuracy_score(y, oof_pb115.argmax(1)):.5f}")
    print(f"PB212 solo BA: {balanced_accuracy_score(y, oof_pb212.argmax(1)):.5f}")

    # Regime A (plain base + PB) & Regime B (already-centered base + PB)
    base_plain = 0.55 * zscore_rows(q8_p) + 0.45 * zscore_rows(wm_p)
    base_cent = 0.35 * zscore_rows(q8_p) + 0.25 * zscore_rows(q8_c) + 0.25 * zscore_rows(wm_p) + 0.15 * zscore_rows(wm_c)

    regA_115 = softmax(0.72 * base_plain + 0.28 * zscore_rows(oof_pb115), axis=1)
    regA_212 = softmax(0.72 * base_plain + 0.28 * zscore_rows(oof_pb212), axis=1)
    regB_115 = softmax(0.72 * base_cent + 0.28 * zscore_rows(oof_pb115), axis=1)
    regB_212 = softmax(0.72 * base_cent + 0.28 * zscore_rows(oof_pb212), axis=1)
    print(f"Regime A (plain base + PB115 vs PB212): {balanced_accuracy_score(y, regA_115.argmax(1)):.5f} -> {balanced_accuracy_score(y, regA_212.argmax(1)):.5f}")
    print(f"Regime B (cent  base + PB115 vs PB212): {balanced_accuracy_score(y, regB_115.argmax(1)):.5f} -> {balanced_accuracy_score(y, regB_212.argmax(1)):.5f}")

    # 2. Fit fast Track S (LR on word 1..3 + char 2..5 + stylo with 14,400 strict_clean rows)
    # and Track E (strict_clean LR specialists for gemini_flash and openai_core)
    manifest = pd.read_parquet(MANIFEST_PATH)
    pool = pd.read_parquet(POOL_PATH, columns=["id", "text", "model"])
    assert (manifest["id"].values == pool["id"].values).all()

    rng = np.random.default_rng(101)
    ext_indices = []
    for m in labels:
        cand = np.where((pool["model"].values == m) & manifest["strict_clean"].values)[0]
        if len(cand) > 800:
            cand = rng.choice(cand, size=800, replace=False)
        ext_indices.extend(cand.tolist())
    ext_indices = np.array(sorted(ext_indices), dtype=np.int32)
    ext_texts = pool["text"].iloc[ext_indices].tolist()
    ext_y = np.array([lbl2i[m] for m in pool["model"].iloc[ext_indices].values], dtype=np.int64)
    ext_sty = np.nan_to_num(extract_stylometry(ext_texts), 0.0, 0.0, 0.0)
    del pool, manifest
    gc.collect()

    oof_s = np.zeros((len(tr), 18))
    oof_e_gem = np.zeros((len(tr), 3))
    oof_e_gpt = np.zeros((len(tr), 4))
    gem_lbls = ["gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"]
    gpt_lbls = ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra"]
    gem_idx = [lbl2i[l] for l in gem_lbls]
    gpt_idx = [lbl2i[l] for l in gpt_lbls]

    for f_i, (tr_i, va_i) in enumerate(folds):
        # Track S 18-way LR
        tr_t = [texts[i] for i in tr_i] + ext_texts
        tr_y = np.concatenate([y[tr_i], ext_y])
        sw = np.ones(len(tr_y), dtype=np.float32)
        sw[:len(tr_i)] = 4.0

        wv = TfidfVectorizer(ngram_range=(1, 3), min_df=2, max_features=22000, sublinear_tf=True, dtype=np.float32)
        cv = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=3, max_features=28000, sublinear_tf=True, dtype=np.float32)
        Xw_tr, Xc_tr = wv.fit_transform(tr_t), cv.fit_transform(tr_t)
        Xw_va, Xc_va = wv.transform([texts[i] for i in va_i]), cv.transform([texts[i] for i in va_i])
        sc = StandardScaler()
        st_tr = np.clip(sc.fit_transform(np.vstack([stylo[tr_i], ext_sty])), -6.0, 6.0)
        st_va = np.clip(sc.transform(stylo[va_i]), -6.0, 6.0)
        lr_s = LogisticRegression(C=1.5, class_weight="balanced", max_iter=120, tol=3e-3, random_state=42 + f_i)
        lr_s.fit(hstack([Xw_tr, Xc_tr, csr_matrix(st_tr * 0.25)], format="csr"), tr_y, sample_weight=sw)
        oof_s[va_i] = np.log(np.clip(lr_s.predict_proba(hstack([Xw_va, Xc_va, csr_matrix(st_va * 0.25)], format="csr")), 1e-12, 1.0))

        # Track E specialists
        for members, m_idx, oof_mat in [(gem_lbls, gem_idx, oof_e_gem), (gpt_lbls, gpt_idx, oof_e_gpt)]:
            tr_c = [i for i in tr_i if y[i] in m_idx]
            va_c = [i for i in va_i if y[i] in m_idx]
            ext_m = np.isin(ext_y, m_idx)
            ext_sub_t = [ext_texts[j] for j in np.where(ext_m)[0]]
            ext_sub_y = np.array([m_idx.index(int(ext_y[j])) for j in np.where(ext_m)[0]])
            y_tr_loc = np.array([m_idx.index(int(y[i])) for i in tr_c])
            all_t = [texts[i] for i in tr_c] + ext_sub_t
            all_y = np.concatenate([y_tr_loc, ext_sub_y])
            sw_e = np.ones(len(all_y), dtype=np.float32)
            sw_e[:len(tr_c)] = 3.0
            wv_e = TfidfVectorizer(ngram_range=(1, 3), min_df=2, max_features=16000, sublinear_tf=True, dtype=np.float32)
            cv_e = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=3, max_features=20000, sublinear_tf=True, dtype=np.float32)
            X_e_tr = hstack([wv_e.fit_transform(all_t), cv_e.fit_transform(all_t)], format="csr")
            X_e_va = hstack([wv_e.transform([texts[i] for i in va_c]), cv_e.transform([texts[i] for i in va_c])], format="csr")
            clf_e = LogisticRegression(C=1.0, class_weight="balanced", max_iter=150, tol=2e-3, random_state=42)
            clf_e.fit(X_e_tr, all_y, sample_weight=sw_e)
            oof_mat[va_c] = clf_e.predict_proba(X_e_va)

    print(f"Track S LR BA: {balanced_accuracy_score(y, oof_s.argmax(1)):.5f}")

    # Infer clusters within validation folds (leak-free!)
    val_clusters = np.zeros(len(tr), dtype=np.int32)
    off = 0
    for _, va_i in folds:
        cl, _ = infer_prompt_clusters([texts[i] for i in va_i], sim_threshold=0.40, max_cluster=18)
        val_clusters[va_i] = cl + off
        off += int(cl.max()) + 1

    # Grid-check conservative post-processing knobs on Regime B (already-centered base + PB212)
    glm_idx = [lbl2i["glm-5.3"], lbl2i["glm-5.3-flash"]]
    glm_mask = np.isin(regB_212.argmax(1), glm_idx)

    def apply_post(p_in, p_base_preglm, w_s, w_e, delta_w, repel_w, center_w):
        lp = np.log(np.clip(p_in, 1e-12, 1.0))
        if w_s > 0:
            ls = oof_s - logsumexp(oof_s, axis=1, keepdims=True)
            lp[~glm_mask] = (1.0 - w_s) * lp[~glm_mask] + w_s * ls[~glm_mask]
        p = softmax(lp, axis=1)
        if w_e > 0:
            for m_idx, q_sp in [(gem_idx, oof_e_gem), (gpt_idx, oof_e_gpt)]:
                in_pred = np.isin(p.argmax(1), m_idx) & (~glm_mask)
                c_mass = p[:, m_idx].sum(1)
                top2 = np.sort(p[:, m_idx], axis=1)[:, -2:]
                margin = (top2[:, 1] - top2[:, 0]) / np.maximum(c_mass, 1e-8)
                gate = in_pred & (c_mass >= 0.40) & (margin < 0.75)
                if gate.any():
                    p_sub = p[gate][:, m_idx] / np.maximum(c_mass[gate, None], 1e-12)
                    q_sub = np.clip(q_sp[gate], 1e-6, 1.0)
                    q_sub /= q_sub.sum(1, keepdims=True)
                    mixed = (1.0 - w_e) * p_sub + w_e * q_sub
                    for j, col in enumerate(m_idx):
                        p[gate, col] = c_mass[gate] * mixed[:, j]
        if delta_w > 0:
            p = propagate_glm_cluster_delta(p, p_base_preglm, val_clusters, delta_w=delta_w)
        if repel_w > 0 or center_w > 0:
            p = soft_cluster_repulsion(p, val_clusters, center_w=center_w, repel_w=repel_w, steps=3)
        return apply_typographic_invariants(p, texts, labels)

    p_base_preglm = softmax(base_cent, axis=1)
    b_start = apply_typographic_invariants(regB_212, texts, labels)
    a_start = apply_typographic_invariants(regA_212, texts, labels)
    print(f"Start (with typo) -> Regime A: {balanced_accuracy_score(y, a_start.argmax(1)):.5f} | Regime B: {balanced_accuracy_score(y, b_start.argmax(1)):.5f}")

    best = None
    grid_logs = []
    for w_s in (0.0, 0.04, 0.07):
        for w_e in (0.0, 0.12, 0.18):
            for delta_w in (0.0, 0.25):
                for repel_w, center_w in [(0.0, 0.0), (0.12, 0.0), (0.18, 0.05), (0.25, 0.10)]:
                    p_b = apply_post(regB_212, p_base_preglm, w_s, w_e, delta_w, repel_w, center_w)
                    ba_b = float(balanced_accuracy_score(y, p_b.argmax(1)))
                    p_a = apply_post(regA_212, softmax(base_plain, axis=1), w_s, w_e, delta_w, repel_w, center_w)
                    ba_a = float(balanced_accuracy_score(y, p_a.argmax(1)))
                    rec = {"w_s": w_s, "w_e": w_e, "delta_w": delta_w, "repel_w": repel_w, "center_w": center_w, "ba_regA": ba_a, "ba_regB": ba_b}
                    grid_logs.append(rec)
                    # Select best balanced across Regime B and Regime A
                    score = 0.7 * ba_b + 0.3 * ba_a
                    if best is None or score > best[0]:
                        best = (score, rec, p_a, p_b)

    _, best_cfg, best_pa, best_pb = best
    print("Best conservative config:", best_cfg)

    # Verify best_cfg on 50-draw Dirichlet imbalanced + partial MC simulator
    mc = run_realistic_mc_simulator(
        y, tr["prompt_id"].values,
        {
            "BaseBlend": apply_typographic_invariants(regB_115, texts, labels),
            "TrackF_MetaTypo": b_start,
            "Sprint85_RegB_Post": best_pb,
            "Sprint85_RegA_Post": best_pa,
        },
        texts, labels, n_draws=50,
    )
    print("MC Simulator (50 draws Dirichlet alpha=1.5 + partial prompts):")
    for k in ("BaseBlend", "TrackF_MetaTypo", "Sprint85_RegB_Post", "Sprint85_RegA_Post"):
        print(f"  {k:24s}: {mc[k]['mean']:.5f} +/- {mc[k]['std']:.5f}")

    # Export compressed uint32 indices for the 14,400 strict_clean rows
    import base64, zlib
    idx_bytes = zlib.compress(ext_indices.astype(np.uint32).tobytes(), level=9)
    idx_b64 = base64.b64encode(idx_bytes).decode("ascii")
    print(f"Compressed 14,400 strict_clean uint32 indices: {len(idx_b64)} base64 chars")

    out = {
        "pb115_solo": float(balanced_accuracy_score(y, oof_pb115.argmax(1))),
        "pb212_solo": float(balanced_accuracy_score(y, oof_pb212.argmax(1))),
        "regA_115": float(balanced_accuracy_score(y, regA_115.argmax(1))),
        "regA_212": float(balanced_accuracy_score(y, a_start.argmax(1))),
        "regB_115": float(balanced_accuracy_score(y, regB_115.argmax(1))),
        "regB_212": float(balanced_accuracy_score(y, b_start.argmax(1))),
        "best_cfg": best_cfg,
        "mc_simulator": mc,
        "strict_clean_indices_b64": idx_b64,
        "strict_clean_count": int(len(ext_indices)),
        "pool_expected_rows": 231036,
        "pool_first_id": "ntlop_000000",
        "pool_last_id": "ntlop_320247",
        "elapsed_s": float(time.time() - t0),
    }
    (OUT_DIR / "results/submission_v1_cv_check.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved -> I:/llm/sprint_85/results/submission_v1_cv_check.json")


if __name__ == "__main__":
    main()
