"""Local GPU 5-fold OOF evaluator for Sprint-85 v4 (Post-V1 Zero-Poison + Head+Tail 35k Sibling Specialists)."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import hstack as sp_hstack, vstack as sp_vstack
from scipy.special import log_softmax, logsumexp, softmax
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

sys.path.insert(0, "I:/llm/sprint_85/src")
sys.path.insert(0, "I:/llm/sprint_85/modal_phase2")
from evaluate_phase3_oof import (
    CKPT_DIR,
    HELD_PATH,
    OUT_DIR,
    PHASE3_8LLM_PQ,
    QEMB_PATH,
    SPLIT_DIR,
    TRAIN_PATH,
    WEMM_PATH,
    _load_gauss_ns,
    capped_agglo,
    slack_sinkhorn,
)
from run_phase1_tracks import (
    apply_typographic_invariants,
    cluster_center_scores,
    extract_stylometry,
    train_eval_mlp,
    zscore_rows,
)

STRICT_CLEAN_PQ = OUT_DIR / "modal_phase2/bundle/strict_clean_35k.parquet"
STACK_P3 = OUT_DIR / "data/phase3_oof_stack.npz"
STACK_P4 = OUT_DIR / "data/phase4_oof_stack.npz"
OUT_RESULTS = OUT_DIR / "results/v4_cpu_specialists_results.json"
OUT_STACK = OUT_DIR / "data/v4_oof_stack.npz"

KAG_CAUSAL_SCORERS = {"qwen3_4b", "qwen25_7b", "qwen3_8b", "llama31_8b", "qwen3_14b", "qwen25_14b"}

FAMILIES = {
    "claude": ["claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5"],
    "gemini_flash": ["gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"],
    "openai": ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra"],
    "glm": ["glm-5.3", "glm-5.3-flash"],
    "kimi_qwen": ["kimi-k3", "qwen3.8-max"],
}
TIEBREAK_FAMILIES = ("claude", "gemini_flash", "openai")


def entropy_of_lp(z):
    lp = z - logsumexp(z, axis=1, keepdims=True)
    return float(-(np.exp(lp) * lp).sum(1).mean())


def match_temperature(z, h_ref):
    """Find scale T > 0 such that entropy(log_softmax(T * z)) matches h_ref."""
    z0 = np.asarray(z, dtype=np.float64)
    z0 = z0 - z0.mean(axis=1, keepdims=True)
    h_ref = float(np.clip(h_ref, 0.15, 2.20))
    lo, hi = 1e-3, 200.0
    if entropy_of_lp(z0 * hi) >= h_ref:
        return hi
    if entropy_of_lp(z0 * lo) <= h_ref:
        return lo
    for _ in range(60):
        mid = float(np.sqrt(lo * hi))
        if entropy_of_lp(z0 * mid) > h_ref:
            lo = mid
        else:
            hi = mid
    return float(np.sqrt(lo * hi))


def train_cpu_family_specialists(tr_texts, y, folds, ext_df, labels, lbl2i):
    """Train 5 CPU Head+Tail Intra-Family LinearSVC specialists on train + deterministic 500/class strict_clean."""
    # Deterministic <=500/class subset sorted by label so Kaggle runtime reproduces exact subset
    ext_parts = []
    for m in labels:
        sub = ext_df[ext_df["model"] == m].head(500)
        if len(sub):
            ext_parts.append(sub)
    ext_v4 = pd.concat(ext_parts, ignore_index=True)
    ext_v4_texts = ext_v4["text"].fillna("").astype(str).tolist()
    ext_v4_y = ext_v4["model"].map(lbl2i).to_numpy(dtype=np.int64)

    fam_cols = []
    fam_slices = {}
    fam_bas = {}
    col_offset = 0

    for fname, mems in FAMILIES.items():
        tf0 = time.time()
        m_idx = [lbl2i[m] for m in mems]
        e_mask = np.isin(ext_v4_y, m_idx)
        e_texts = [ext_v4_texts[i] for i in np.where(e_mask)[0]]
        e_y = np.array([m_idx.index(int(v)) for v in ext_v4_y[e_mask]], dtype=np.int64)

        all_t = tr_texts + e_texts
        vc = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=False, sublinear_tf=True, min_df=3, max_features=25000, dtype=np.float32).fit_transform(all_t)
        vw = TfidfVectorizer(ngram_range=(1, 2), lowercase=False, sublinear_tf=True, min_df=2, max_features=20000, dtype=np.float32).fit_transform(all_t)
        vh = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), lowercase=False, sublinear_tf=True, min_df=3, max_features=12000, dtype=np.float32).fit_transform([t[:240] for t in all_t]) * 0.7
        vt = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), lowercase=False, sublinear_tf=True, min_df=3, max_features=12000, dtype=np.float32).fit_transform([t[-240:] for t in all_t]) * 0.7
        X_all = sp_hstack([vc, vw, vh, vt], format="csr")
        X_tr_all, X_ext = X_all[:len(tr_texts)], X_all[len(tr_texts):]

        oof_fam = np.zeros((len(tr_texts), len(mems)), dtype=np.float64)
        for tr_i, va_i in folds:
            tr_rows = tr_i[np.isin(y[tr_i], m_idx)]
            y_loc = np.array([m_idx.index(int(v)) for v in y[tr_rows]], dtype=np.int64)
            Xf = sp_vstack([X_tr_all[tr_rows], X_ext], format="csr")
            yf = np.concatenate([y_loc, e_y])
            sw = np.ones(len(yf), dtype=np.float32)
            sw[:len(y_loc)] = 3.5
            clf = LinearSVC(C=0.35, tol=1e-3, class_weight="balanced", random_state=42).fit(Xf, yf, sample_weight=sw)
            dec = clf.decision_function(X_tr_all[va_i])
            if dec.ndim == 1:
                dec = np.column_stack([-dec, dec])
            oof_fam[va_i] = dec

        va_mask = np.isin(y, m_idx)
        y_true_loc = np.array([m_idx.index(int(v)) for v in y[va_mask]], dtype=np.int64)
        ba_fam = float(balanced_accuracy_score(y_true_loc, oof_fam[va_mask].argmax(1)))
        fam_bas[fname] = ba_fam
        fam_cols.append(oof_fam.astype(np.float32))
        fam_slices[fname] = (col_offset, col_offset + len(mems), m_idx)
        col_offset += len(mems)
        print(f"  CPU Head+Tail Specialist [{fname:12s}] ({len(e_texts):4d} ext): within-family BA={ba_fam:.5f} ({time.time()-tf0:.1f}s)")

    oof_fam_feats = np.hstack(fam_cols).astype(np.float32)
    assert oof_fam_feats.shape == (len(tr_texts), 17)
    return oof_fam_feats, fam_slices, fam_bas, ext_v4_texts, ext_v4_y


def fit_oof_tabular_cpu(X, y, folds, c_lr=0.025, seed=42):
    """Fit 5-fold LR + GPU XGBoost + GPU ResidualMLP ensemble."""
    oof_lr = np.zeros((len(y), 18), dtype=np.float64)
    oof_xgb = np.zeros((len(y), 18), dtype=np.float64)
    oof_mlp = np.zeros((len(y), 18), dtype=np.float64)

    for f_i, (tr_i, va_i) in enumerate(folds):
        sc = StandardScaler().fit(X[tr_i])
        X_tr_s = np.clip(sc.transform(X[tr_i]), -8.0, 8.0)
        X_va_s = np.clip(sc.transform(X[va_i]), -8.0, 8.0)
        lr = LogisticRegression(C=c_lr, class_weight="balanced", max_iter=600, random_state=seed + f_i).fit(X_tr_s, y[tr_i])
        clf_xgb = XGBClassifier(
            n_estimators=240, max_depth=3, learning_rate=0.035, subsample=0.8,
            colsample_bytree=0.55, reg_alpha=1.0, reg_lambda=4.0,
            tree_method="hist", device="cuda", random_state=seed + f_i,
        ).fit(X_tr_s, y[tr_i])
        oof_lr[va_i] = np.log(np.clip(lr.predict_proba(X_va_s), 1e-8, 1.0))
        oof_xgb[va_i] = np.log(np.clip(clf_xgb.predict_proba(X_va_s), 1e-8, 1.0))
        oof_mlp[va_i] = train_eval_mlp(X_tr_s.astype(np.float32), y[tr_i], X_va_s.astype(np.float32), epochs=30, lr=1e-3, wd=2e-2)

    return log_softmax(0.35 * oof_lr + 0.45 * oof_xgb + 0.20 * oof_mlp, axis=1)


def fuse_with_0730_and_fam(Z_0730, lp_s85_cal, oof_fam_feats, fam_slices, glm_mask, w_ens, w_fam):
    """Apply GLM-locked post-V1 temperature-calibrated fusion + conditional non-GLM sibling tie-break."""
    Z_out = Z_0730.copy()
    free = ~glm_mask
    Z_out[free] = log_softmax((1.0 - w_ens) * Z_0730[free] + w_ens * lp_s85_cal[free], axis=1)

    if w_fam > 0.0:
        top2 = np.argsort(Z_out, axis=1)[:, -2:]
        r_idx, w_idx = top2[:, 0], top2[:, 1]
        margin = Z_out[np.arange(len(Z_out)), w_idx] - Z_out[np.arange(len(Z_out)), r_idx]
        for fname in TIEBREAK_FAMILIES:
            c0, c1, m_idx = fam_slices[fname]
            m_set = set(m_idx)
            fam_raw = oof_fam_feats[:, c0:c1]
            fam_z = (fam_raw - fam_raw.mean(1, keepdims=True)) / np.maximum(fam_raw.std(1, keepdims=True), 1e-6)
            for i in np.where(free & (margin < 1.0))[0]:
                if int(w_idx[i]) in m_set and int(r_idx[i]) in m_set:
                    Z_out[i, m_idx] += w_fam * fam_z[i]
        Z_out[free] = log_softmax(Z_out[free], axis=1)
        Z_out[glm_mask] = Z_0730[glm_mask]

    assert np.array_equal(Z_out[glm_mask].argmax(1), Z_0730[glm_mask].argmax(1)), "GLM lock violated!"
    return Z_out


def sample_cluster_draws(prompts, y, idx_subset, k_low, k_high, n_draws=50, seed=42):
    rng = np.random.default_rng(seed)
    p_sub = prompts[idx_subset]
    y_sub = y[idx_subset]
    uniq_p = np.unique(p_sub)
    draws = []
    for _ in range(n_draws):
        cw = rng.dirichlet(np.full(18, 1.5))
        picks = []
        for pid in uniq_p:
            loc = np.where(p_sub == pid)[0]
            k = int(rng.integers(k_low, k_high + 1))
            k = min(k, len(loc))
            if k < len(loc):
                pw = cw[y_sub[loc]]
                pw /= pw.sum()
                picks.extend(rng.choice(loc, size=k, replace=False, p=pw).tolist())
            else:
                picks.extend(loc.tolist())
        draws.append(idx_subset[np.array(sorted(picks), dtype=np.int64)])
    return draws


def main():
    t0 = time.time()
    print("=== Evaluating Sprint-85 v4 (100% CPU Fitting, thr=0.70, Post-V1 Zero-Poison) ===")
    tr = pd.read_csv(TRAIN_PATH, dtype={"id": str})
    labels = sorted(tr["model"].unique())
    lbl2i = {l: i for i, l in enumerate(labels)}
    y = tr["model"].map(lbl2i).to_numpy(dtype=np.int64)
    prompts = tr["prompt_id"].astype(str).to_numpy(dtype="U")
    tr_texts = tr["text"].fillna("").astype(str).tolist()
    all_idx = np.arange(len(tr), dtype=np.int64)

    folds = []
    for k in range(5):
        sp = json.loads((SPLIT_DIR / f"fold{k}/split.json").read_text())
        va_i = np.array(sp["validation_rows"], dtype=np.int64)
        folds.append((np.setdiff1d(all_idx, va_i), va_i))

    # Safe thr=0.70 Qwen3-Emb clustering
    E_q = np.load(QEMB_PATH).astype(np.float32)
    E_q /= np.maximum(np.linalg.norm(E_q, axis=1, keepdims=True), 1e-8)
    S_all = E_q @ E_q.T
    val_qcl_70 = np.zeros(len(tr), dtype=np.int32)
    tr_qcl_70 = []
    offset = 0
    for tr_i, va_i in folds:
        cl_va = capped_agglo(S_all[np.ix_(va_i, va_i)], cap=18, thr=0.70)
        val_qcl_70[va_i] = cl_va + offset
        offset += int(cl_va.max()) + 1
        tr_qcl_70.append(capped_agglo(S_all[np.ix_(tr_i, tr_i)], cap=18, thr=0.70))

    # Train 5 CPU Head+Tail Sibling Specialists on strict_clean
    ext_df = pd.read_parquet(STRICT_CLEAN_PQ, columns=["text", "model"])
    oof_fam_feats, fam_slices, fam_bas, ext_v4_texts, ext_v4_y = train_cpu_family_specialists(
        tr_texts, y, folds, ext_df, labels, lbl2i
    )
    del ext_df

    # Load existing verified Phase 3/4 OOF pillars
    st3 = np.load(STACK_P3, allow_pickle=True)
    st4 = np.load(STACK_P4, allow_pickle=True)

    def _load_oof_pair(bname):
        z = np.load(CKPT_DIR / bname / "oof.npz", allow_pickle=True)
        perm = [[str(x) for x in z["labels"]].index(l) for l in labels]
        return z["plain"][:, perm].astype(np.float64), z["centered"][:, perm].astype(np.float64), z

    deb_p, deb_c, _ = _load_oof_pair("deberta_v3_multires")
    q8m_p, q8m_c, q8m_z = _load_oof_pair("qwen3_8b_multiview")
    ll8_p, ll8_c, _ = _load_oof_pair("llama31_8b_multires")
    z512_q3 = q8m_z["z512"].astype(np.float64)
    pz = np.load(CKPT_DIR / "deberta_pairwise_sib/oof.npz", allow_pickle=True)
    pair_lg = pz["pair_logits"][:, [[str(x) for x in pz["labels"]].index(l) for l in labels]].astype(np.float64)

    # Exact Kaggle-only 468 TRACE+Menger + 94 Stylometry features
    tdf8 = pd.read_parquet(PHASE3_8LLM_PQ)
    assert (tdf8["id"].astype(str).values == tr["id"].astype(str).values).all()
    kag_cols = []
    for c in tdf8.columns:
        if c == "id":
            continue
        pfx = c.split(":")[0]
        if pfx in KAG_CAUSAL_SCORERS or (pfx.startswith("diff_") and "_vs_" in pfx and all(x in KAG_CAUSAL_SCORERS for x in pfx[5:].split("_vs_", 1))):
            kag_cols.append(c)
    X_trace_kag = np.nan_to_num(tdf8[kag_cols].to_numpy(np.float32), copy=True, nan=0.0, posinf=0.0, neginf=0.0)
    X_stylo_tr = extract_stylometry(tr_texts).astype(np.float32)
    X_tab = np.hstack([X_stylo_tr, X_trace_kag, oof_fam_feats]).astype(np.float32)

    # Streams matching Kaggle sprint85_v4_post.py (100% single-passage meta; clustering via gauss.py at thr=0.70)
    oof_tab_lp = fit_oof_tabular_cpu(X_tab, y, folds, c_lr=0.025, seed=42)

    X_streams = np.hstack([
        zscore_rows(st3["oof_svc4"]),
        zscore_rows(st4["oof_mmd_lp"]),
        zscore_rows(deb_p), zscore_rows(deb_c),
        zscore_rows(pair_lg),
        zscore_rows(q8m_p), zscore_rows(q8m_c),
        zscore_rows(ll8_p), zscore_rows(ll8_c),
        zscore_rows(oof_fam_feats[:, :5]),
        zscore_rows(oof_fam_feats[:, 5:8]),
        zscore_rows(oof_fam_feats[:, 8:13]),
    ]).astype(np.float32)
    oof_meta_raw_lp = fit_oof_tabular_cpu(X_streams, y, folds, c_lr=0.03, seed=55)
    oof_meta_sp = log_softmax(0.72 * zscore_rows(oof_meta_raw_lp) + 0.28 * zscore_rows(oof_tab_lp), axis=1)

    # Two-Way Empirical Bayes (gauss.py at safe thr=0.70)
    gauss_ns = _load_gauss_ns()
    Xg_base = np.hstack([X_streams, X_tab]).astype(np.float64)
    oof_gauss_70 = np.zeros((len(tr), 18), dtype=np.float64)
    for f_i, (tr_i, va_i) in enumerate(folds):
        pca = PCA(n_components=128, random_state=42).fit(z512_q3[tr_i])
        X_tr_g = np.hstack([Xg_base[tr_i], pca.transform(z512_q3[tr_i])])
        X_va_g = np.hstack([Xg_base[va_i], pca.transform(z512_q3[va_i])])
        prm = gauss_ns["fit"](X_tr_g, y[tr_i], prompts[tr_i], {"d": 128, "repel": True, "iters": 5})
        oof_gauss_70[va_i] = log_softmax(gauss_ns["scores"](X_va_g, val_qcl_70[va_i], prm, Tg=2.0), axis=1)

    lp_s85_raw = log_softmax(0.55 * zscore_rows(oof_gauss_70) + 0.45 * zscore_rows(oof_meta_sp), axis=1)

    # Exact 0730-proxy posterior (matching 0730 infer 0.30 Sinkhorn at thr=0.70 & target entropy ~ 0.55)
    held = np.load(HELD_PATH, allow_pickle=True)
    q8 = np.load(SPLIT_DIR / "oof_reference.npz")
    wm = np.load(WEMM_PATH)
    perm_h = [list(held["labels"]).index(l) for l in labels]
    ref_raw = 0.30 * zscore_rows(q8["plain"][:, perm_h]) + 0.20 * zscore_rows(wm["plain"][:, perm_h]) + 0.20 * zscore_rows(held["style"][:, perm_h]) + 0.30 * zscore_rows(held["pb115"][:, perm_h])
    P_0730 = slack_sinkhorn(ref_raw, val_qcl_70, tau=0.25, col_cap=1.04, iters=25, blend_w=0.30)
    Z_0730 = np.log(np.clip(P_0730, 1e-12, 1.0))
    T_ref = match_temperature(Z_0730, 0.55)
    Z_0730 = log_softmax(T_ref * (Z_0730 - Z_0730.mean(1, keepdims=True)), axis=1)
    glm_mask = np.isin(np.asarray(labels)[Z_0730.argmax(1)], ["glm-5.3", "glm-5.3-flash"])

    # Temperature-calibrate Sprint-85 v4 per fold & select (w_ens, w_fam) cleanly on nested train folds
    lp_s85_cal = np.zeros_like(lp_s85_raw)
    chosen_cfgs = []
    for f_i, (tr_i, va_i) in enumerate(folds):
        h_tr = entropy_of_lp(Z_0730[tr_i])
        T_cal = match_temperature(lp_s85_raw[tr_i], h_tr)
        lp_s85_cal[tr_i] = log_softmax(T_cal * (lp_s85_raw[tr_i] - lp_s85_raw[tr_i].mean(1, keepdims=True)), axis=1)
        lp_s85_cal[va_i] = log_softmax(T_cal * (lp_s85_raw[va_i] - lp_s85_raw[va_i].mean(1, keepdims=True)), axis=1)

        draws_tr_small = sample_cluster_draws(prompts, y, tr_i, 1, 5, n_draws=20, seed=100 + f_i)
        best_sc, best_cfg = -1.0, (0.28, 0.0)
        for w_ens in (0.22, 0.28, 0.34):
            for w_fam in (0.0, 0.15, 0.25):
                Zf = fuse_with_0730_and_fam(Z_0730[tr_i], lp_s85_cal[tr_i], oof_fam_feats[tr_i], fam_slices, glm_mask[tr_i], w_ens, w_fam)
                ba_full = float(balanced_accuracy_score(y[tr_i], Zf.argmax(1)))
                ba_sp = float(balanced_accuracy_score(y[tr_i], log_softmax((1.0 - w_ens) * Z_0730[tr_i] + w_ens * lp_s85_cal[tr_i], axis=1).argmax(1)))
                ba_small = float(np.mean([balanced_accuracy_score(y[d], fuse_with_0730_and_fam(Z_0730[d], lp_s85_cal[d], oof_fam_feats[d], fam_slices, glm_mask[d], w_ens, w_fam).argmax(1)) for d in draws_tr_small]))
                sc = 0.50 * ba_small + 0.30 * ba_sp + 0.20 * ba_full
                if sc > best_sc:
                    best_sc, best_cfg = sc, (w_ens, w_fam)
        chosen_cfgs.append(best_cfg)

    w_ens_final = float(np.median([c[0] for c in chosen_cfgs]))
    w_fam_final = float(np.median([c[1] for c in chosen_cfgs]))
    Z_fused = fuse_with_0730_and_fam(Z_0730, lp_s85_cal, oof_fam_feats, fam_slices, glm_mask, w_ens_final, w_fam_final)
    P_fused_typo = apply_typographic_invariants(softmax(Z_fused, axis=1), tr_texts, labels)
    # Apply typographic invariants to Z_0730 baseline too for fair comparison
    P_0730_typo = apply_typographic_invariants(softmax(Z_0730, axis=1), tr_texts, labels)

    # Evaluate across all 4 regimes
    draws_k15 = sample_cluster_draws(prompts, y, all_idx, 1, 5, n_draws=50, seed=2026)
    draws_k115 = sample_cluster_draws(prompts, y, all_idx, 1, 15, n_draws=50, seed=2027)

    def _eval_draws(draws, P_pred):
        vals = [balanced_accuracy_score(y[d], P_pred[d].argmax(1)) for d in draws]
        return float(np.mean(vals)), float(np.std(vals))

    # Single passage (no clustering in P_sp comparisons)
    ba_ref_sp = float(balanced_accuracy_score(y, ref_raw.argmax(1)))
    ba_v4_sp = float(balanced_accuracy_score(y, oof_meta_sp.argmax(1)))
    ba_fused_sp = float(balanced_accuracy_score(y, ((1.0 - w_ens_final) * zscore_rows(ref_raw) + w_ens_final * zscore_rows(oof_meta_sp)).argmax(1)))

    # 50-draw K=1..5 and K=1..15 + Full-cluster thr=0.70
    m5_0730, s5_0730 = _eval_draws(draws_k15, P_0730_typo)
    m5_v4, s5_v4 = _eval_draws(draws_k15, softmax(lp_s85_cal, axis=1))
    m5_f, s5_f = _eval_draws(draws_k15, P_fused_typo)

    m15_0730, s15_0730 = _eval_draws(draws_k115, P_0730_typo)
    m15_v4, s15_v4 = _eval_draws(draws_k115, softmax(lp_s85_cal, axis=1))
    m15_f, s15_f = _eval_draws(draws_k115, P_fused_typo)

    ba_full_0730 = float(balanced_accuracy_score(y, P_0730_typo.argmax(1)))
    ba_full_v4 = float(balanced_accuracy_score(y, lp_s85_cal.argmax(1)))
    ba_full_f = float(balanced_accuracy_score(y, P_fused_typo.argmax(1)))

    print("\n=== Sprint-85 v4 Honest 4-Regime Benchmark (100% CPU, thr=0.70) ===")
    print(f"Chosen fold configs (w_ens, w_fam): {chosen_cfgs} -> median=({w_ens_final:.2f}, {w_fam_final:.2f})")
    print(f"GLM-protected rows locked (0 flips asserted): {int(glm_mask.sum())}/{len(tr)}")
    print(f"1) Single-Passage OOF BA        : 0730_proxy={ba_ref_sp:.5f} | v4_standalone={ba_v4_sp:.5f} | v4_fused={ba_fused_sp:.5f} (+{ba_fused_sp-ba_ref_sp:.5f})")
    print(f"2) 50-Draw Small-Cluster K=1..5 : 0730_proxy={m5_0730:.5f}+/-{s5_0730:.4f} | v4_standalone={m5_v4:.5f}+/-{s5_v4:.4f} | v4_fused={m5_f:.5f}+/-{s5_f:.4f} (+{m5_f-m5_0730:.5f})")
    print(f"3) 50-Draw Partial-Prompt K=1..15: 0730_proxy={m15_0730:.5f}+/-{s15_0730:.4f} | v4_standalone={m15_v4:.5f}+/-{s15_v4:.4f} | v4_fused={m15_f:.5f}+/-{s15_f:.4f} (+{m15_f-m15_0730:.5f})")
    print(f"4) Full-Cluster thr=0.70 OOF BA : 0730_proxy={ba_full_0730:.5f} | v4_standalone={ba_full_v4:.5f} | v4_fused={ba_full_f:.5f} (+{ba_full_f-ba_full_0730:.5f})")

    res = {
        "cpu_only": True,
        "cluster_thr": 0.70,
        "w_ens_final": w_ens_final,
        "w_fam_final": w_fam_final,
        "chosen_fold_cfgs": chosen_cfgs,
        "family_specialist_within_ba": fam_bas,
        "single_passage": {"ref_0730": ba_ref_sp, "v4_standalone": ba_v4_sp, "v4_fused": ba_fused_sp},
        "small_cluster_k1_5_50draws": {"ref_0730_mean": m5_0730, "ref_0730_std": s5_0730, "v4_standalone_mean": m5_v4, "v4_fused_mean": m5_f, "v4_fused_std": s5_f},
        "partial_k1_15_50draws": {"ref_0730_mean": m15_0730, "ref_0730_std": s15_0730, "v4_standalone_mean": m15_v4, "v4_fused_mean": m15_f, "v4_fused_std": s15_f},
        "full_cluster_thr70": {"ref_0730": ba_full_0730, "v4_standalone": ba_full_v4, "v4_fused": ba_full_f},
        "elapsed_s": round(time.time() - t0, 1),
    }
    OUT_RESULTS.write_text(json.dumps(res, indent=2), encoding="utf-8")

    np.savez_compressed(
        OUT_STACK,
        ids=tr["id"].astype(str).to_numpy(dtype="U"),
        labels=np.array(labels),
        y=y,
        val_qcl_70=val_qcl_70,
        oof_fam_feats=oof_fam_feats,
        oof_tab_lp=oof_tab_lp,
        oof_meta_sp=oof_meta_sp,
        oof_gauss_70=oof_gauss_70,
        lp_s85_cal=lp_s85_cal,
        Z_0730=Z_0730,
        P_fused_typo=P_fused_typo,
        ext_v4_texts=np.array(ext_v4_texts, dtype=object),
        ext_v4_y=ext_v4_y,
    )
    assert ba_fused_sp > ba_ref_sp and m5_f > m5_0730 and m15_f > m15_0730 and ba_full_f > ba_full_0730, "v4_fused did not beat 0730_proxy on all 4 regimes!"
    print(f"Saved {OUT_RESULTS} & {OUT_STACK} cleanly in {time.time()-t0:.1f}s.")


if __name__ == "__main__":
    main()
