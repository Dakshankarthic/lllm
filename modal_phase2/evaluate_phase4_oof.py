"""Phase 4 Evaluation: Stanford String-Kernel MMD + Contrastive Sibling-ATLAS + 2x2 Anti-Swap Resolver."""
import gc
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import hstack as sp_hstack
from scipy.special import logsumexp, softmax
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, balanced_accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

sys.path.insert(0, "I:/llm/sprint_85/src")
sys.path.insert(0, "I:/llm/sprint_85/modal_phase2")
from evaluate_phase3_oof import (
    CKPT_DIR,
    OUT_DIR,
    PHASE3_8LLM_PQ,
    POOL_PATH,
    QEMB_PATH,
    SIBLING_CLUSTERS,
    SPLIT_DIR,
    TRAIN_PATH,
    _load_gauss_ns,
    capped_agglo,
    fit_oof_tabular_clustered,
    fit_track_s_v2,
    slack_sinkhorn,
)
from run_phase1_tracks import apply_typographic_invariants, cluster_center_scores, train_eval_mlp, zscore_rows
from spend_ledger import load_ledger

WORD_SHAPE_RX = re.compile(r"[^\W\d_]+")
PUNCT_ONLY_RX = re.compile(r"[A-Za-z0-9]+")

SWAP_PAIRS = [
    ("gemini-3.7-flash", "gemini-3.8-flash"),
    ("gemini-3.6-flash", "gemini-3.7-flash"),
    ("gemini-3.6-flash", "gemini-3.8-flash"),
    ("gpt-5.6-luna", "gpt-5.6-sol"),
    ("gpt-5.6-sol", "gpt-5.6-terra"),
    ("gpt-5.6-luna", "gpt-5.6-terra"),
    ("claude-fable-5", "glm-5.3"),
    ("claude-fable-5", "glm-5.3-flash"),
    ("claude-fable-5", "claude-opus-4-8"),
    ("gpt-5.5", "kimi-k3"),
]


def extract_mmd_views_oof(texts, y, ext_texts, ext_y, folds, tr_qcl, val_qcl):
    """Stanford Model Equality Testing: 4-view string-kernel MMD^2 with exact LOO train estimation."""
    all_t = texts + ext_t_safe(ext_texts)
    n_off = len(texts)
    t_shape = [WORD_SHAPE_RX.sub(lambda m: "X" if m[0].isupper() else "x", t) for t in all_t]
    t_punct = [PUNCT_ONLY_RX.sub("W", t) for t in all_t]

    v_mats = [
        TfidfVectorizer(analyzer="char", ngram_range=(2, 6), lowercase=False, sublinear_tf=True, min_df=3, max_features=90000, norm="l2", dtype=np.float32).fit_transform(all_t),
        TfidfVectorizer(analyzer="word", token_pattern=r"(?u)\b\w+\b|[^\w\s]", ngram_range=(1, 3), lowercase=False, sublinear_tf=True, min_df=2, max_features=70000, norm="l2", dtype=np.float32).fit_transform(all_t),
        TfidfVectorizer(analyzer="char", ngram_range=(2, 6), lowercase=False, sublinear_tf=True, min_df=3, max_features=45000, norm="l2", dtype=np.float32).fit_transform(t_shape),
        TfidfVectorizer(analyzer="char", ngram_range=(1, 5), lowercase=False, sublinear_tf=True, min_df=3, max_features=35000, norm="l2", dtype=np.float32).fit_transform(t_punct),
    ]

    oof_mmd_4view = np.zeros((n_off, 18, 4), dtype=np.float32)
    oof_mmd_lp = np.zeros((n_off, 18), dtype=np.float64)

    for f_i, (tr_i, va_i) in enumerate(folds):
        tr_blocks, va_blocks = [], []
        for vm in v_mats:
            X_off = vm[:n_off]
            X_ext = vm[n_off:]
            mus = np.zeros((18, vm.shape[1]), dtype=np.float32)
            sums = np.zeros((18, vm.shape[1]), dtype=np.float32)
            wts = np.zeros(18, dtype=np.float32)
            self_k = np.zeros(18, dtype=np.float32)
            for c in range(18):
                idx_oc = tr_i[y[tr_i] == c]
                idx_ec = np.where(ext_y == c)[0]
                s_vec = 3.0 * np.asarray(X_off[idx_oc].sum(0)).ravel() + (1.0 * np.asarray(X_ext[idx_ec].sum(0)).ravel() if len(idx_ec) else 0.0)
                w_tot = 3.0 * len(idx_oc) + 1.0 * len(idx_ec)
                sums[c] = s_vec
                wts[c] = max(w_tot, 1.0)
                mus[c] = sums[c] / wts[c]
                self_k[c] = float(np.dot(mus[c], mus[c]))

            # Validation negative MMD^2
            dot_va = (X_off[va_i] @ mus.T).astype(np.float32)
            va_sc = 2.0 * dot_va - self_k[None, :]
            va_blocks.append(va_sc)

            # Leak-free Leave-One-Out adjusted MMD^2 on tr_i (adjust only own-class column)
            X_tr_f = X_off[tr_i]
            dot_tr = (X_tr_f @ mus.T).astype(np.float32)
            tr_sc = 2.0 * dot_tr - self_k[None, :]
            y_tr_f = y[tr_i]
            row_n2 = np.asarray(X_tr_f.multiply(X_tr_f).sum(1)).ravel()
            for c in range(18):
                m_c = y_tr_f == c
                if not m_c.any():
                    continue
                w = float(wts[c])
                # Exact LOO: mu_{-x} = (sums[c] - 3*x)/(w - 3)
                d_self = dot_tr[m_c, c]  # <x, sums[c]> / w
                n2 = row_n2[m_c]
                d_loo = (w * d_self - 3.0 * n2) / max(w - 3.0, 1.0)
                k_loo = (w * w * self_k[c] - 6.0 * w * d_self + 9.0 * n2) / (max(w - 3.0, 1.0) ** 2)
                tr_sc[m_c, c] = 2.0 * d_loo - k_loo
            tr_blocks.append(tr_sc)

        for v_i in range(4):
            oof_mmd_4view[va_i, :, v_i] = va_blocks[v_i]

        X_tr_m = np.hstack(tr_blocks)
        X_va_m = np.hstack(va_blocks)
        X_tr_aug = np.hstack([X_tr_m, cluster_center_scores(X_tr_m, tr_qcl[f_i])])
        X_va_aug = np.hstack([X_va_m, cluster_center_scores(X_va_m, val_qcl[va_i])])
        sc = StandardScaler().fit(X_tr_aug)
        Xt = np.clip(sc.transform(X_tr_aug), -8.0, 8.0)
        Xv = np.clip(sc.transform(X_va_aug), -8.0, 8.0)
        lr = LogisticRegression(C=0.05, class_weight="balanced", max_iter=500, random_state=42 + f_i).fit(Xt, y[tr_i])
        xg = XGBClassifier(
            n_estimators=240, max_depth=3, learning_rate=0.035, subsample=0.8,
            colsample_bytree=0.55, reg_alpha=1.0, reg_lambda=4.0,
            tree_method="hist", device="cuda", random_state=42 + f_i,
        ).fit(Xt, y[tr_i])
        oof_mmd_lp[va_i] = 0.50 * np.log(np.clip(lr.predict_proba(Xv), 1e-8, 1.0)) + 0.50 * np.log(np.clip(xg.predict_proba(Xv), 1e-8, 1.0))

    return oof_mmd_lp, oof_mmd_4view


def ext_t_safe(ext_texts):
    return [t if isinstance(t, str) else "" for t in ext_texts]


def fit_antiswap_models(stream_list, atlas_c, mmd_4view, y, prompts, folds, labels, lbl2i):
    """Train antisymmetric logistic models P(u=A, v=B vs u=B, v=A) strictly inside each fold."""
    # Precompute pair index tuples
    pair_specs = [(a, b, lbl2i[a], lbl2i[b]) for a, b in SWAP_PAIRS if a in lbl2i and b in lbl2i]
    # Compact contrast feature builder per pair (ia, ib)
    def _pair_phi(ia, ib):
        feats = [s[:, ia] - s[:, ib] for s in stream_list]
        feats.extend([atlas_c[:, ia, t] - atlas_c[:, ib, t] for t in range(atlas_c.shape[2])])
        feats.extend([mmd_4view[:, ia, v] - mmd_4view[:, ib, v] for v in range(mmd_4view.shape[2])])
        return np.column_stack(feats).astype(np.float64)

    phi_by_pair = {(ia, ib): _pair_phi(ia, ib) for _, _, ia, ib in pair_specs}
    models_by_fold = []
    for f_i, (tr_i, _) in enumerate(folds):
        p_map = {}
        for r in tr_i:
            p_map.setdefault(prompts[r], []).append(int(r))
        fold_mdls = {}
        for _, _, ia, ib in pair_specs:
            phi = phi_by_pair[(ia, ib)]
            diffs, targets = [], []
            for rows in p_map.values():
                ua = [r for r in rows if y[r] == ia]
                vb = [r for r in rows if y[r] == ib]
                for u in ua:
                    for v in vb:
                        d = phi[u] - phi[v]
                        diffs.append(d); targets.append(1)
                        diffs.append(-d); targets.append(0)
            X_d = np.asarray(diffs, dtype=np.float64)
            y_d = np.asarray(targets, dtype=np.int64)
            sc = StandardScaler(with_mean=False).fit(X_d)
            clf = LogisticRegression(C=0.06, fit_intercept=False, max_iter=500, random_state=42 + f_i).fit(np.clip(sc.transform(X_d), -8.0, 8.0), y_d)
            fold_mdls[(ia, ib)] = (sc, clf)
        models_by_fold.append(fold_mdls)
    return pair_specs, phi_by_pair, models_by_fold


def apply_antiswap_pass(probs, clusters, row_global_idx, fold_mdls, phi_by_pair, margin_gate=1.8, w_swap=0.35):
    """Evaluate 2x2 predicted sibling swaps within each inferred cluster and apply safe flips."""
    if w_swap <= 0.0:
        return probs
    P = probs.copy()
    lp = np.log(np.clip(P, 1e-12, 1.0))
    pred = P.argmax(1)
    counts = np.bincount(clusters)
    for cid in np.where(counts >= 2)[0]:
        sub = np.where(clusters == cid)[0]
        # Iterative single-pass checks on pairs present in the cluster
        pos_by_cls = {}
        for loc in sub:
            pos_by_cls.setdefault(int(pred[loc]), []).append(int(loc))
        for (ia, ib), (sc, clf) in fold_mdls.items():
            la = pos_by_cls.get(ia, [])
            lb = pos_by_cls.get(ib, [])
            if len(la) != 1 or len(lb) != 1:
                continue
            u, v = la[0], lb[0]
            gu, gv = int(row_global_idx[u]), int(row_global_idx[v])
            sink_diff = float((lp[u, ia] + lp[v, ib]) - (lp[u, ib] + lp[v, ia]))
            if sink_diff >= margin_gate:
                continue
            d_phi = (phi_by_pair[(ia, ib)][gu] - phi_by_pair[(ia, ib)][gv])[None, :]
            p_ab = float(clf.predict_proba(np.clip(sc.transform(d_phi), -8.0, 8.0))[0, 1])
            anti_diff = float(np.log(np.clip(p_ab, 1e-5, 1.0 - 1e-5) / np.clip(1.0 - p_ab, 1e-5, 1.0 - 1e-5)))
            comb = (1.0 - w_swap) * sink_diff + w_swap * anti_diff
            if comb < 0.0:
                # Swap P[u] and P[v] on classes {ia, ib} preserving remaining probabilities
                s_u = P[u, ia] + P[u, ib]
                s_v = P[v, ia] + P[v, ib]
                # Assign swap posterior cleanly
                r_hi = 0.5 + 0.45 * min(1.0, abs(comb) / 1.5)
                P[u, ib] = s_u * r_hi; P[u, ia] = s_u * (1.0 - r_hi)
                P[v, ia] = s_v * r_hi; P[v, ib] = s_v * (1.0 - r_hi)
                pred[u], pred[v] = ib, ia
    return P


def main():
    t0 = time.time()
    gauss_ns = _load_gauss_ns()
    tr = pd.read_csv(TRAIN_PATH, dtype={"id": str})
    labels = sorted(tr["model"].unique())
    lbl2i = {l: i for i, l in enumerate(labels)}
    y = tr["model"].map(lbl2i).to_numpy(dtype=np.int64)
    texts = tr["text"].fillna("").astype(str).tolist()
    prompts = tr["prompt_id"].values
    p_int = pd.factorize(prompts)[0]

    folds = []
    fold_of = np.zeros(len(tr), dtype=np.int32)
    for k in range(5):
        sp = json.loads((SPLIT_DIR / f"fold{k}/split.json").read_text())
        tr_i = np.array(sp["training_rows"], dtype=np.int64)
        va_i = np.array(sp["validation_rows"], dtype=np.int64)
        folds.append((tr_i, va_i))
        fold_of[va_i] = k

    emb = np.load(QEMB_PATH).astype(np.float32)
    tr_qcl = [capped_agglo(emb[tr_i] @ emb[tr_i].T, cap=18, thr=0.64) for tr_i, _ in folds]
    val_qcl = np.zeros(len(tr), dtype=np.int32)
    off = 0
    for _, va_i in folds:
        cl = capped_agglo(emb[va_i] @ emb[va_i].T, cap=18, thr=0.64)
        val_qcl[va_i] = cl + off
        off += int(cl.max()) + 1

    # Load strict_clean 14.4k external rows
    st3 = np.load(OUT_DIR / "data/phase3_oof_stack.npz", allow_pickle=True)
    ext_idx = st3["ext_idx"].astype(np.int64)
    pool = pd.read_parquet(POOL_PATH, columns=["text", "model"]).iloc[ext_idx]
    ext_texts = pool["text"].fillna("").astype(str).tolist()
    ext_y = pool["model"].map(lbl2i).to_numpy(dtype=np.int64)
    del pool
    gc.collect()

    # Pillar 7A: Stanford String-Kernel MMD^2 (4 views)
    oof_mmd_lp, oof_mmd_4view = extract_mmd_views_oof(texts, y, ext_texts, ext_y, folds, tr_qcl, val_qcl)
    ba_mmd = float(balanced_accuracy_score(y, oof_mmd_lp.argmax(1)))
    print(f"Stanford 4-View String-Kernel MMD BA: {ba_mmd:.5f}")

    # Pillar 7B: Contrastive Sibling-ATLAS (Qwen3-4B-Base)
    az_path = CKPT_DIR / "qwen3_4b_sibling_atlas/oof.npz"
    atlas_valid = False
    if az_path.exists():
        az = np.load(az_path, allow_pickle=True)
        assert (az["ids"].astype(str) == tr["id"].astype(str).values).all()
        a_lbls = [str(x) for x in az["labels"]]
        perm_a = [a_lbls.index(l) for l in labels]
        atlas_raw = az["scores"][:, perm_a, :].astype(np.float64)  # (N, 18, 5)
        if np.isfinite(atlas_raw).all() and float(np.std(atlas_raw)) > 1e-8:
            atlas_valid = True
            atlas_c = atlas_raw - atlas_raw.mean(axis=1, keepdims=True)
            ba_atlas_t2 = float(balanced_accuracy_score(y, atlas_c[:, :, 2].argmax(1)))
            ba_atlas_lp = float(balanced_accuracy_score(y, atlas_c[:, :, 0].argmax(1)))
            lp_atlas_raw, lp_atlas_cen, lp_atlas_mlp = fit_oof_tabular_clustered(
                atlas_c.reshape(len(tr), -1).astype(np.float32), y, folds, tr_qcl, val_qcl, c_lr=0.04, with_mlp=True, seed=66,
            )
            ba_atlas_cal = float(balanced_accuracy_score(y, lp_atlas_cen.argmax(1)))
            atlas_within = {}
            for cname, members in SIBLING_CLUSTERS.items():
                m_idx = [lbl2i[m] for m in members]
                mask = np.isin(y, m_idx)
                y_loc = np.array([m_idx.index(int(v)) for v in y[mask]])
                atlas_within[cname] = float(balanced_accuracy_score(y_loc, lp_atlas_cen[mask][:, m_idx].argmax(1)))
            print(f"Sibling-ATLAS (Qwen3-4B) -> mean_lp={ba_atlas_lp:.5f} | T2={ba_atlas_t2:.5f} | +QwenClusCal={ba_atlas_cal:.5f} | within={ {k: round(v, 4) for k, v in atlas_within.items()} }")
    if not atlas_valid:
        atlas_c = np.zeros((len(tr), 18, 5), dtype=np.float64)
        lp_atlas_raw = np.zeros((len(tr), 18), dtype=np.float64)
        lp_atlas_cen = np.zeros((len(tr), 18), dtype=np.float64)
        lp_atlas_mlp = np.zeros((len(tr), 18), dtype=np.float64)
        ba_atlas_lp = ba_atlas_t2 = ba_atlas_cal = 0.0
        atlas_within = {}
        print("Sibling-ATLAS (Qwen3-4B) -> SKIPPED (OOF missing, NaN, or constant)")

    # Load Phase 3 pillars & reference streams cleanly
    held = np.load("I:/llm/workspace/work/calibrator_trial/heldout_scores.npz", allow_pickle=True)
    q8 = np.load(SPLIT_DIR / "oof_reference.npz")
    wm = np.load("I:/llm/workspace/work/public_oof/ntl-native-wemm4-fivefold-0679/oof_reference.npz")
    perm_h = [list(held["labels"]).index(l) for l in labels]
    q8_p = q8["plain"][:, perm_h].astype(np.float64)
    wm_p = wm["plain"][:, perm_h].astype(np.float64)
    h_style = held["style"][:, perm_h].astype(np.float64)
    h_pb115 = held["pb115"][:, perm_h].astype(np.float64)
    q8_c_inf = np.zeros_like(q8_p)
    for _, va_i in folds:
        q8_c_inf[va_i] = cluster_center_scores(q8_p[va_i], val_qcl[va_i])

    oof_svc4 = st3["oof_svc4"].astype(np.float64)
    lp10_cen = st3["lp10_cen"].astype(np.float64)
    oof_pair = st3["oof_pair"].astype(np.float64)

    tdf8 = pd.read_parquet(PHASE3_8LLM_PQ)
    cols8 = [c for c in tdf8.columns if c != "id"]
    X_8llm = np.nan_to_num(tdf8[cols8].to_numpy(np.float32), copy=True, nan=0.0, posinf=0.0, neginf=0.0)
    X_10llm = np.hstack([st3["X_pb212"].astype(np.float32), X_8llm])

    backbones = {}
    z512_q3 = None
    for bname in ("deberta_v3_multires", "llama31_8b_multires", "gemma2_9b_multires", "qwen3_8b_multiview"):
        z = np.load(CKPT_DIR / bname / "oof.npz", allow_pickle=True)
        z_lbls = [str(x) for x in z["labels"]]
        perm = [z_lbls.index(l) for l in labels]
        p_lg = z["plain"][:, perm].astype(np.float64)
        c_inf = np.zeros_like(p_lg)
        for _, va_i in folds:
            c_inf[va_i] = cluster_center_scores(p_lg[va_i], val_qcl[va_i])
        mix_inf = 0.65 * zscore_rows(p_lg) + 0.35 * zscore_rows(c_inf)
        backbones[bname] = (p_lg, c_inf, mix_inf)
        if bname == "qwen3_8b_multiview":
            z512_q3 = z["z512"].astype(np.float64)

    # Pillar 7C: Two-Way Empirical Bayes (gauss.py) with ATLAS + MMD included
    gauss_blocks = [
        zscore_rows(q8_p), zscore_rows(wm_p), zscore_rows(h_style), zscore_rows(h_pb115),
        zscore_rows(oof_svc4), zscore_rows(oof_mmd_lp), zscore_rows(lp10_cen),
        zscore_rows(lp_atlas_raw), zscore_rows(atlas_c[:, :, 2]),
        zscore_rows(oof_pair),
    ] + [zscore_rows(backbones[k][0]) for k in sorted(backbones)]
    X_base_gauss = np.hstack(gauss_blocks + [X_10llm]).astype(np.float64)

    oof_gauss_inf = np.zeros((len(tr), 18), dtype=np.float64)
    oof_gauss_ora = np.zeros((len(tr), 18), dtype=np.float64)
    gauss_prms, pca_models = [], []
    for f_i, (tr_i, va_i) in enumerate(folds):
        pca = PCA(n_components=128, random_state=42).fit(z512_q3[tr_i])
        X_tr_g = np.hstack([X_base_gauss[tr_i], pca.transform(z512_q3[tr_i])])
        X_va_g = np.hstack([X_base_gauss[va_i], pca.transform(z512_q3[va_i])])
        pca_models.append(pca)
        prm = gauss_ns["fit"](X_tr_g, y[tr_i], prompts[tr_i], {"d": 128, "repel": True, "iters": 5})
        gauss_prms.append(prm)
        oof_gauss_inf[va_i] = gauss_ns["scores"](X_va_g, val_qcl[va_i], prm, Tg=2.0)
        oof_gauss_ora[va_i] = gauss_ns["scores"](X_va_g, p_int[va_i], prm, Tg=2.0)
    ba_gauss_inf = float(balanced_accuracy_score(y, oof_gauss_inf.argmax(1)))
    print(f"Upgraded Two-Way EB (gauss.py + ATLAS + MMD) InferredQ={ba_gauss_inf:.5f} | Oracle={balanced_accuracy_score(y, oof_gauss_ora.argmax(1)):.5f}")

    # Level-2 Meta Stacker
    meta_blocks = [
        zscore_rows(q8_p), zscore_rows(q8_c_inf), zscore_rows(wm_p),
        zscore_rows(h_style), zscore_rows(h_pb115), zscore_rows(oof_svc4),
        zscore_rows(oof_mmd_lp), zscore_rows(lp_atlas_cen),
        zscore_rows(lp10_cen), zscore_rows(oof_pair), zscore_rows(oof_gauss_inf),
    ]
    for k in sorted(backbones):
        meta_blocks.extend([zscore_rows(backbones[k][0]), zscore_rows(backbones[k][1])])
    X_meta_streams = np.hstack(meta_blocks).astype(np.float32)

    oof_meta_lr = np.zeros((len(tr), 18), dtype=np.float64)
    oof_meta_xgb = np.zeros((len(tr), 18), dtype=np.float64)
    oof_meta_mlp = np.zeros((len(tr), 18), dtype=np.float64)
    for f_i, (tr_i, va_i) in enumerate(folds):
        X_tr_m = np.nan_to_num(np.hstack([X_meta_streams[tr_i], X_10llm[tr_i], cluster_center_scores(X_10llm[tr_i], tr_qcl[f_i])]).astype(np.float32), copy=True, nan=0.0, posinf=0.0, neginf=0.0)
        X_va_m = np.nan_to_num(np.hstack([X_meta_streams[va_i], X_10llm[va_i], cluster_center_scores(X_10llm[va_i], val_qcl[va_i])]).astype(np.float32), copy=True, nan=0.0, posinf=0.0, neginf=0.0)
        sc = StandardScaler().fit(X_tr_m)
        X_tr_s = np.clip(sc.transform(X_tr_m), -8.0, 8.0)
        X_va_s = np.clip(sc.transform(X_va_m), -8.0, 8.0)
        lr_m = LogisticRegression(C=0.02, class_weight="balanced", max_iter=600, random_state=99 + f_i).fit(X_tr_s, y[tr_i])
        xgb_m = XGBClassifier(
            n_estimators=260, max_depth=3, learning_rate=0.035, subsample=0.8,
            colsample_bytree=0.55, reg_alpha=1.0, reg_lambda=4.0,
            tree_method="hist", device="cuda", random_state=99 + f_i,
        ).fit(X_tr_s, y[tr_i])
        oof_meta_lr[va_i] = np.log(np.clip(lr_m.predict_proba(X_va_s), 1e-8, 1.0))
        oof_meta_xgb[va_i] = np.log(np.clip(xgb_m.predict_proba(X_va_s), 1e-8, 1.0))
        oof_meta_mlp[va_i] = train_eval_mlp(X_tr_s.astype(np.float32), y[tr_i], X_va_s.astype(np.float32), epochs=30, lr=1e-3, wd=2e-2)
    oof_meta = 0.35 * oof_meta_lr + 0.40 * oof_meta_xgb + 0.25 * oof_meta_mlp
    ba_meta = float(balanced_accuracy_score(y, oof_meta.argmax(1)))

    lin_base = (
        0.17 * zscore_rows(q8_p) + 0.10 * zscore_rows(wm_p) + 0.10 * zscore_rows(h_style)
        + 0.14 * zscore_rows(h_pb115) + 0.08 * zscore_rows(lp10_cen) + 0.04 * zscore_rows(oof_svc4)
        + 0.05 * zscore_rows(oof_mmd_lp) + 0.08 * zscore_rows(lp_atlas_cen)
        + 0.09 * zscore_rows(backbones["qwen3_8b_multiview"][2]) + 0.07 * zscore_rows(backbones["llama31_8b_multires"][2])
        + 0.05 * zscore_rows(backbones["gemma2_9b_multires"][2]) + 0.03 * zscore_rows(backbones["deberta_v3_multires"][2])
        + 0.08 * zscore_rows(oof_pair)
    )
    p_single_pass = apply_typographic_invariants(softmax(0.45 * zscore_rows(lin_base) + 0.55 * zscore_rows(oof_meta), axis=1), texts, labels)
    ba_single_pass = float(balanced_accuracy_score(y, p_single_pass.argmax(1)))
    print(f"Level-2 Meta BA={ba_meta:.5f} | Phase 4 Single-Passage (no cluster) BA={ba_single_pass:.5f}")

    # Pillar 7D: Fit 2x2 Anti-Swap models strictly per fold
    stream_list = [
        zscore_rows(q8_p), zscore_rows(wm_p), zscore_rows(h_style), zscore_rows(h_pb115),
        zscore_rows(oof_svc4), zscore_rows(oof_mmd_lp), zscore_rows(lp10_cen),
        zscore_rows(backbones["deberta_v3_multires"][0]), zscore_rows(oof_pair),
        zscore_rows(backbones["llama31_8b_multires"][0]), zscore_rows(backbones["gemma2_9b_multires"][0]),
        zscore_rows(backbones["qwen3_8b_multiview"][0]), zscore_rows(lp_atlas_cen),
    ]
    pair_specs, phi_by_pair, anti_models = fit_antiswap_models(stream_list, atlas_c, oof_mmd_4view, y, prompts, folds, labels, lbl2i)

    z_g = zscore_rows(oof_gauss_inf)
    z_m = zscore_rows(oof_meta)
    z_l = zscore_rows(lin_base)
    cand_blends = [(0.55, 0.25, 0.20), (0.60, 0.25, 0.15), (0.50, 0.30, 0.20)]
    cand_sink = [(0.20, 1.02, 0.85), (0.22, 1.03, 0.82), (0.25, 1.04, 0.78)]
    cand_anti = [(0.0, 0.0), (1.4, 0.25), (1.8, 0.35), (2.2, 0.45)]

    rng_tune = np.random.default_rng(777)
    p_phase4_pre_swap = np.zeros((len(tr), 18), dtype=np.float64)
    p_phase4_final = np.zeros((len(tr), 18), dtype=np.float64)
    chosen_cfgs = []

    for f_i, (tr_i, va_i) in enumerate(folds):
        tr_p_uniq = np.unique(prompts[tr_i])
        draws_tr = []
        for _ in range(10):
            cw = rng_tune.dirichlet(np.full(18, 1.5))
            sub_pos = []
            for pid in tr_p_uniq:
                pos_l = np.where(prompts[tr_i] == pid)[0]
                kd = int(rng_tune.integers(1, len(pos_l) + 1))
                if kd < len(pos_l):
                    pw = cw[y[tr_i][pos_l]]; pw /= pw.sum()
                    sub_pos.extend(rng_tune.choice(pos_l, size=kd, replace=False, p=pw).tolist())
                else:
                    sub_pos.extend(pos_l.tolist())
            draws_tr.append(np.array(sorted(sub_pos), dtype=np.int64))

        tr_texts_f = [texts[i] for i in tr_i]
        best_s1, best_b1 = -1.0, (cand_blends[0], cand_sink[0])
        for wb in cand_blends:
            lp_tr = wb[0] * z_g[tr_i] + wb[1] * z_m[tr_i] + wb[2] * z_l[tr_i]
            for ws in cand_sink:
                p_tr = apply_typographic_invariants(slack_sinkhorn(lp_tr, tr_qcl[f_i], tau=ws[0], col_cap=ws[1], iters=25, blend_w=ws[2]), tr_texts_f, labels)
                sc = 0.65 * float(balanced_accuracy_score(y[tr_i], p_tr.argmax(1))) + 0.35 * float(np.mean([balanced_accuracy_score(y[tr_i][d], p_tr[d].argmax(1)) for d in draws_tr]))
                if sc > best_s1:
                    best_s1, best_b1 = sc, (wb, ws)

        wb, ws = best_b1
        lp_tr_best = wb[0] * z_g[tr_i] + wb[1] * z_m[tr_i] + wb[2] * z_l[tr_i]
        p_tr_sink = slack_sinkhorn(lp_tr_best, tr_qcl[f_i], tau=ws[0], col_cap=ws[1], iters=25, blend_w=ws[2])

        best_s2, best_ant = -1.0, (0.0, 0.0)
        for mg, wa in cand_anti:
            p_sw = apply_typographic_invariants(apply_antiswap_pass(p_tr_sink, tr_qcl[f_i], tr_i, anti_models[f_i], phi_by_pair, margin_gate=mg, w_swap=wa), tr_texts_f, labels)
            sc = 0.65 * float(balanced_accuracy_score(y[tr_i], p_sw.argmax(1))) + 0.35 * float(np.mean([balanced_accuracy_score(y[tr_i][d], p_sw[d].argmax(1)) for d in draws_tr]))
            if sc > best_s2:
                best_s2, best_ant = sc, (mg, wa)

        chosen_cfgs.append({"blend": wb, "sinkhorn": ws, "antiswap": best_ant, "tr_score": best_s2})
        lp_va = wb[0] * z_g[va_i] + wb[1] * z_m[va_i] + wb[2] * z_l[va_i]
        cl_va = np.unique(val_qcl[va_i], return_inverse=True)[1]
        p_va_sink = slack_sinkhorn(lp_va, cl_va, tau=ws[0], col_cap=ws[1], iters=30, blend_w=ws[2])
        p_phase4_pre_swap[va_i] = apply_typographic_invariants(p_va_sink, [texts[i] for i in va_i], labels)
        p_sw_va = apply_antiswap_pass(p_va_sink, cl_va, va_i, anti_models[f_i], phi_by_pair, margin_gate=best_ant[0], w_swap=best_ant[1])
        p_phase4_final[va_i] = apply_typographic_invariants(p_sw_va, [texts[i] for i in va_i], labels)

    ba_pre_swap = float(balanced_accuracy_score(y, p_phase4_pre_swap.argmax(1)))
    ba_final = float(balanced_accuracy_score(y, p_phase4_final.argmax(1)))
    lp_ora = 0.55 * zscore_rows(oof_gauss_ora) + 0.25 * z_m + 0.20 * z_l
    p_ora = apply_typographic_invariants(slack_sinkhorn(lp_ora, p_int, tau=0.20, col_cap=1.02, iters=30, blend_w=0.85), texts, labels)
    ba_ora = float(balanced_accuracy_score(y, p_ora.argmax(1)))
    print(f"\nPhase 4 Inferred-Cluster Pre-AntiSwap BA : {ba_pre_swap:.5f}")
    print(f"Phase 4 Final (+2x2 Anti-Swap) BA        : {ba_final:.5f} (Oracle Clusters: {ba_ora:.5f})")

    # 50-Draw Dirichlet(1.5) Imbalanced + Dynamic Partial-Prompt Simulator
    base_blend = softmax(0.50 * zscore_rows(h_pb115) + 0.30 * zscore_rows(wm_p) + 0.20 * zscore_rows(q8_p), axis=1)
    rng_mc = np.random.default_rng(2026)
    uniq_p = np.unique(prompts)
    mc_vals = {"BaseBlend": [], "SinglePassage_Phase4": [], "Grandmaster_Phase4_Sinkhorn": [], "Grandmaster_Phase4_PlusAntiSwap": []}

    for _ in range(50):
        cw = rng_mc.dirichlet(np.full(18, 1.5))
        keep = []
        for pid in uniq_p:
            rows = np.where(prompts == pid)[0]
            kd = int(rng_mc.integers(1, len(rows) + 1))
            if kd < len(rows):
                pw = cw[y[rows]]; pw /= pw.sum()
                sub = rng_mc.choice(rows, size=kd, replace=False, p=pw)
            else:
                sub = rows
            keep.extend(sub.tolist())
        keep = np.array(sorted(keep), dtype=np.int64)
        E_k = emb[keep]
        cl_k = capped_agglo(E_k @ E_k.T, cap=18, thr=0.64)
        g_k = np.zeros((len(keep), 18), dtype=np.float64)
        for k in range(5):
            m = fold_of[keep] == k
            if m.any():
                gk_va = np.hstack([X_base_gauss[keep[m]], pca_models[k].transform(z512_q3[keep[m]])])
                g_k[m] = gauss_ns["scores"](gk_va, np.unique(cl_k[m], return_inverse=True)[1], gauss_prms[k], Tg=2.0)
        zg_k = zscore_rows(g_k)

        mc_vals["BaseBlend"].append(float(balanced_accuracy_score(y[keep], base_blend[keep].argmax(1))))
        mc_vals["SinglePassage_Phase4"].append(float(balanced_accuracy_score(y[keep], p_single_pass[keep].argmax(1))))
        p_mc_sink = np.zeros((len(keep), 18), dtype=np.float64)
        p_mc_swap = np.zeros((len(keep), 18), dtype=np.float64)
        for k in range(5):
            m = fold_of[keep] == k
            if m.any():
                wb, ws, ant = chosen_cfgs[k]["blend"], chosen_cfgs[k]["sinkhorn"], chosen_cfgs[k]["antiswap"]
                idx_m = keep[m]
                lp_m = wb[0] * zg_k[m] + wb[1] * z_m[idx_m] + wb[2] * z_l[idx_m]
                cl_m = np.unique(cl_k[m], return_inverse=True)[1]
                ps = slack_sinkhorn(lp_m, cl_m, tau=ws[0], col_cap=ws[1], iters=25, blend_w=ws[2])
                p_mc_sink[m] = apply_typographic_invariants(ps, [texts[i] for i in idx_m], labels)
                ps2 = apply_antiswap_pass(ps, cl_m, idx_m, anti_models[k], phi_by_pair, margin_gate=ant[0], w_swap=ant[1])
                p_mc_swap[m] = apply_typographic_invariants(ps2, [texts[i] for i in idx_m], labels)
        mc_vals["Grandmaster_Phase4_Sinkhorn"].append(float(balanced_accuracy_score(y[keep], p_mc_sink.argmax(1))))
        mc_vals["Grandmaster_Phase4_PlusAntiSwap"].append(float(balanced_accuracy_score(y[keep], p_mc_swap.argmax(1))))

    mc_summary = {k: {"mean": float(np.mean(v)), "std": float(np.std(v))} for k, v in mc_vals.items()}
    print("\n50-Draw Dirichlet(1.5) + Dynamic Qwen3-Emb Partial-Prompt Simulator:")
    for k, v in mc_summary.items():
        print(f"  {k:34s}: {v['mean']:.5f} +/- {v['std']:.5f}")

    cm_b = confusion_matrix(y, base_blend.argmax(1), labels=range(18))
    cm_4 = confusion_matrix(y, p_phase4_final.argmax(1), labels=range(18))
    per_cls = {}
    print("\nPer-class Recall (BaseBlend -> Phase 4 Final):")
    for i, l in enumerate(labels):
        r0 = float(cm_b[i, i] / cm_b[i].sum())
        r1 = float(cm_4[i, i] / cm_4[i].sum())
        per_cls[l] = {"base_blend": r0, "phase4_gm": r1, "delta": r1 - r0}
        print(f"  {l:24s}: {r0:.3f} -> {r1:.3f} ({r1 - r0:+.3f})")

    np.savez(
        OUT_DIR / "data/phase4_oof_stack.npz",
        ids=tr["id"].to_numpy(dtype=str),
        labels=np.array(labels),
        y=y,
        val_qcl=val_qcl,
        oof_mmd_lp=oof_mmd_lp,
        oof_mmd_4view=oof_mmd_4view,
        atlas_raw=atlas_raw.astype(np.float32),
        oof_atlas_lp=lp_atlas_cen.astype(np.float32),
        oof_gauss_inf=oof_gauss_inf,
        oof_meta=oof_meta,
        p_phase4_pre_swap=p_phase4_pre_swap,
        p_phase4_final=p_phase4_final,
    )
    ledger = load_ledger()
    out = {
        "mmd_4view_ba": ba_mmd,
        "atlas_mean_lp_ba": ba_atlas_lp,
        "atlas_t2_ba": ba_atlas_t2,
        "atlas_calibrated_ba": ba_atlas_cal,
        "atlas_within_clusters": atlas_within,
        "gauss_two_way_inferred_ba": ba_gauss_inf,
        "meta_stacker_ba": ba_meta,
        "phase4_single_passage_ba": ba_single_pass,
        "phase4_inferred_pre_swap_ba": ba_pre_swap,
        "phase4_final_inferred_ba": ba_final,
        "phase4_oracle_ba": ba_ora,
        "chosen_fold_cfgs": chosen_cfgs,
        "mc_50_draws": mc_summary,
        "per_class_recall": per_cls,
        "modal_spend_ledger": ledger,
        "elapsed_s": float(time.time() - t0),
    }
    res_p = OUT_DIR / "results/phase4_atlas_mmd_results.json"
    res_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved Phase 4 results -> {res_p} | Modal est spend: ${ledger['total_estimated_usd']:.4f}")


if __name__ == "__main__":
    main()
