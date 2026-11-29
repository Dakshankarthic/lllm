"""Unified Phase 2 5-Fold CV & 50-Draw Dirichlet Imbalanced Simulator Evaluator.

Evaluates:
  1. Standalone 5-fold OOF of Track A 5-LLM TRACE+Menger Bank (raw AND leak-free inferred-cluster centered:
     Basic-19 vs Full-58+Ratios, Joint 7-LLM Lie-Detector Bank, LR + CUDA XGBoost)
  2. Standalone 5-fold OOF (plain, centered, mix) of fresh Modal backbones:
       - DeBERTa-v3-Large MultiRes
       - Llama-3.1-8B MultiRes LoRA
       - Gemma-2-9B MultiRes LoRA
  3. Phase 2 Track E Sibling Cluster Specialists (strict_clean TF-IDF LR + Dense Cluster-Centered 7-LLM TRACE/Multi-Backbone)
     across all 4 hard confusion clusters (gemini_flash, openai_core, fable_glm, kimi_gpt)
  4. Pure First-Principles Non-Public Stack (ZERO pre-existing public Kaggle checkpoints!)
  5. Full Grandmaster Fusion Stack (fixed + leak-free OOF simplex-calibrated + Level-2 meta +
     Track E sibling refinement + Soft Cluster Repulsion + Typographic Invariants)
"""
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from scipy.special import softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

sys.path.insert(0, "I:/llm/sprint_85/src")
sys.path.insert(0, "I:/llm/sprint_85/modal_phase2")
from run_phase1_tracks import (
    apply_typographic_invariants,
    cluster_center_scores,
    extract_stylometry,
    infer_prompt_clusters,
    run_realistic_mc_simulator,
    soft_cluster_repulsion,
    zscore_rows,
)
from spend_ledger import load_ledger
from trace_features import FEAT_NAMES
from tune_submission_post import build_pb_matrices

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

TRACK_A_PQ = OUT_DIR / "data/modal_track_a_5llm_trace.parquet"
CKPT_DIR = OUT_DIR / "checkpoints"

SIBLING_CLUSTERS = {
    "gemini_flash": ["gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"],
    "openai_core": ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra"],
    "fable_glm": ["claude-fable-5", "glm-5.3", "glm-5.3-flash"],
    "kimi_gpt": ["kimi-k3", "gpt-5.5"],
}


def fit_oof_tabular(X, y, folds, c_lr=0.04, seed=42):
    oof_lr = np.zeros((len(y), 18), dtype=np.float64)
    oof_xgb = np.zeros((len(y), 18), dtype=np.float64)
    for f_i, (tr_i, va_i) in enumerate(folds):
        sc = StandardScaler().fit(X[tr_i])
        X_tr = np.clip(sc.transform(X[tr_i]), -8.0, 8.0)
        X_va = np.clip(sc.transform(X[va_i]), -8.0, 8.0)
        lr = LogisticRegression(C=c_lr, class_weight="balanced", max_iter=600, random_state=seed + f_i).fit(X_tr, y[tr_i])
        xgb = XGBClassifier(
            n_estimators=280, max_depth=3, learning_rate=0.035, subsample=0.8,
            colsample_bytree=0.6, reg_alpha=1.0, reg_lambda=4.0,
            tree_method="hist", device="cuda", random_state=seed + f_i,
        ).fit(X_tr, y[tr_i])
        oof_lr[va_i] = np.log(np.clip(lr.predict_proba(X_va), 1e-8, 1.0))
        oof_xgb[va_i] = np.log(np.clip(xgb.predict_proba(X_va), 1e-8, 1.0))
    lp = 0.45 * oof_lr + 0.55 * oof_xgb
    return lp, float(balanced_accuracy_score(y, lp.argmax(1))), float(balanced_accuracy_score(y, oof_lr.argmax(1))), float(balanced_accuracy_score(y, oof_xgb.argmax(1)))


def fit_oof_tabular_clustered(X, y, folds, tr_clusters_by_fold, val_clusters, c_lr=0.025, seed=42):
    """Fit 5-fold OOF tabular model on [raw, leak-free inferred-cluster centered] features."""
    oof_lr = np.zeros((len(y), 18), dtype=np.float64)
    oof_xgb = np.zeros((len(y), 18), dtype=np.float64)
    for f_i, (tr_i, va_i) in enumerate(folds):
        X_tr_aug = np.hstack([X[tr_i], cluster_center_scores(X[tr_i], tr_clusters_by_fold[f_i])])
        X_va_aug = np.hstack([X[va_i], cluster_center_scores(X[va_i], val_clusters[va_i])])
        sc = StandardScaler().fit(X_tr_aug)
        X_tr_s = np.clip(sc.transform(X_tr_aug), -8.0, 8.0)
        X_va_s = np.clip(sc.transform(X_va_aug), -8.0, 8.0)
        lr = LogisticRegression(C=c_lr, class_weight="balanced", max_iter=600, random_state=seed + f_i).fit(X_tr_s, y[tr_i])
        xgb = XGBClassifier(
            n_estimators=280, max_depth=3, learning_rate=0.035, subsample=0.8,
            colsample_bytree=0.6, reg_alpha=1.0, reg_lambda=4.0,
            tree_method="hist", device="cuda", random_state=seed + f_i,
        ).fit(X_tr_s, y[tr_i])
        oof_lr[va_i] = np.log(np.clip(lr.predict_proba(X_va_s), 1e-8, 1.0))
        oof_xgb[va_i] = np.log(np.clip(xgb.predict_proba(X_va_s), 1e-8, 1.0))
    lp = 0.45 * oof_lr + 0.55 * oof_xgb
    return lp, float(balanced_accuracy_score(y, lp.argmax(1))), float(balanced_accuracy_score(y, oof_lr.argmax(1))), float(balanced_accuracy_score(y, oof_xgb.argmax(1)))


def fit_track_e_specialists(texts, y, ext_texts, ext_y, folds, tr_clusters_by_fold, val_clusters, lbl2i, X_dense_all, stream_mats):
    """Fit leak-free 5-fold Track E specialists (strict_clean TF-IDF LR + Cluster-Centered Dense 7-LLM/Backbone LR+XGB)."""
    res = {}
    probs_by_cluster = {}

    # Precompute cluster-centered X_dense_all strictly per fold across ALL passages in that fold split
    X_dense_tr_c = [cluster_center_scores(X_dense_all[tr_i], tr_clusters_by_fold[f_i]) for f_i, (tr_i, _) in enumerate(folds)]
    X_dense_va_c = [cluster_center_scores(X_dense_all[va_i], val_clusters[va_i]) for _, va_i in folds]

    for cname, members in SIBLING_CLUSTERS.items():
        m_idx = [lbl2i[m] for m in members]
        k = len(m_idx)
        stream_cols = np.hstack([z[:, m_idx] for z in stream_mats]).astype(np.float32)

        oof_tfidf = np.zeros((len(y), k), dtype=np.float64)
        oof_dense = np.zeros((len(y), k), dtype=np.float64)

        ext_mask = np.isin(ext_y, m_idx)
        ext_sub_t = [ext_texts[j] for j in np.where(ext_mask)[0]]
        ext_sub_y = np.array([m_idx.index(int(ext_y[j])) for j in np.where(ext_mask)[0]], dtype=np.int64)

        for f_i, (tr_i, va_i) in enumerate(folds):
            tr_pos_in_c = [pos for pos, i in enumerate(tr_i) if int(y[i]) in m_idx]
            tr_c = [int(tr_i[pos]) for pos in tr_pos_in_c]
            y_tr_loc = np.array([m_idx.index(int(y[i])) for i in tr_c], dtype=np.int64)

            # (a) strict_clean TF-IDF LogisticRegression trained on cluster, evaluated on ALL va_i
            all_t = [texts[i] for i in tr_c] + ext_sub_t
            all_y = np.concatenate([y_tr_loc, ext_sub_y])
            sw = np.ones(len(all_y), dtype=np.float32)
            sw[:len(tr_c)] = 3.0
            wv = TfidfVectorizer(ngram_range=(1, 3), min_df=2, max_features=16000, sublinear_tf=True, dtype=np.float32)
            cv = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=3, max_features=20000, sublinear_tf=True, dtype=np.float32)
            X_e_tr = hstack([wv.fit_transform(all_t), cv.fit_transform(all_t)], format="csr")
            X_e_va = hstack([wv.transform([texts[i] for i in va_i]), cv.transform([texts[i] for i in va_i])], format="csr")
            clf_tf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=150, tol=2e-3, random_state=42 + f_i)
            clf_tf.fit(X_e_tr, all_y, sample_weight=sw)
            oof_tfidf[va_i] = clf_tf.predict_proba(X_e_va)

            # (b) Dense [raw + inferred-cluster-centered 7-LLM] + Multi-Backbone Sibling Specialist trained on tr_c, evaluated on ALL va_i
            X_d_tr_c = np.nan_to_num(
                np.hstack([X_dense_all[tr_c], X_dense_tr_c[f_i][tr_pos_in_c], stream_cols[tr_c]]).astype(np.float32),
                nan=0.0, posinf=0.0, neginf=0.0,
            )
            X_d_va = np.nan_to_num(
                np.hstack([X_dense_all[va_i], X_dense_va_c[f_i], stream_cols[va_i]]).astype(np.float32),
                nan=0.0, posinf=0.0, neginf=0.0,
            )
            sc = StandardScaler().fit(X_d_tr_c)
            Xd_tr_s = np.clip(sc.transform(X_d_tr_c), -8.0, 8.0)
            Xd_va_s = np.clip(sc.transform(X_d_va), -8.0, 8.0)
            lr_d = LogisticRegression(C=0.06, class_weight="balanced", max_iter=600, random_state=42 + f_i).fit(Xd_tr_s, y_tr_loc)
            xgb_d = XGBClassifier(
                n_estimators=180, max_depth=3, learning_rate=0.04, subsample=0.8,
                colsample_bytree=0.6, reg_lambda=4.0,
                tree_method="hist", device="cuda", random_state=42 + f_i,
            ).fit(Xd_tr_s, y_tr_loc)
            oof_dense[va_i] = 0.50 * lr_d.predict_proba(Xd_va_s) + 0.50 * xgb_d.predict_proba(Xd_va_s)

        oof_comb = 0.35 * oof_tfidf + 0.65 * oof_dense
        true_c = np.isin(y, m_idx)
        y_true_loc = np.array([m_idx.index(int(v)) for v in y[true_c]], dtype=np.int64)
        ba_tf = float(balanced_accuracy_score(y_true_loc, oof_tfidf[true_c].argmax(1)))
        ba_dn = float(balanced_accuracy_score(y_true_loc, oof_dense[true_c].argmax(1)))
        ba_cb = float(balanced_accuracy_score(y_true_loc, oof_comb[true_c].argmax(1)))
        res[cname] = {
            "members": members,
            "n_official": int(true_c.sum()),
            "tfidf_ba": ba_tf,
            "dense_ba": ba_dn,
            "combined_ba": ba_cb,
        }
        probs_by_cluster[cname] = (m_idx, oof_comb)
        print(f"Track E [{cname:13s}] within-cluster BA: tfidf={ba_tf:.4f} | dense={ba_dn:.4f} | combined={ba_cb:.4f}")
    return res, probs_by_cluster


def _blend_cluster_probs(p_mat, m_idx, sp_probs, w_e):
    """Apply gated within-cluster specialist refinement preserving total cluster probability mass."""
    if w_e <= 0.0:
        return p_mat
    p = p_mat.copy()
    in_pred = np.isin(p.argmax(1), m_idx)
    c_mass = p[:, m_idx].sum(1)
    top2 = np.sort(p[:, m_idx], axis=1)[:, -2:]
    margin = (top2[:, 1] - top2[:, 0]) / np.maximum(c_mass, 1e-8)
    gate = in_pred & (c_mass >= 0.40) & (margin < 0.85)
    if gate.any():
        p_sub = p[gate][:, m_idx] / np.maximum(c_mass[gate, None], 1e-12)
        q_sub = np.clip(sp_probs[gate], 1e-6, 1.0)
        q_sub /= q_sub.sum(1, keepdims=True)
        mixed = (1.0 - w_e) * p_sub + w_e * q_sub
        for j, col in enumerate(m_idx):
            p[gate, col] = c_mass[gate] * mixed[:, j]
    return p


def apply_track_e_oof_calibrated(p_base, y, folds, probs_by_cluster):
    """Tune gated specialist blend weight strictly on tr_i per outer fold and apply to va_i."""
    p_out = p_base.copy()
    chosen_ws = []
    for f_i, (tr_i, va_i) in enumerate(folds):
        best_ba, best_w = -1.0, 0.0
        for w_e in (0.0, 0.12, 0.22, 0.32, 0.42):
            p_cand = p_base[tr_i].copy()
            for cname in SIBLING_CLUSTERS:
                m_idx, sp_p = probs_by_cluster[cname]
                p_cand = _blend_cluster_probs(p_cand, m_idx, sp_p[tr_i], w_e)
            ba = float(balanced_accuracy_score(y[tr_i], p_cand.argmax(1)))
            if ba > best_ba:
                best_ba, best_w = ba, w_e
        chosen_ws.append(best_w)
        p_va = p_base[va_i].copy()
        for cname in SIBLING_CLUSTERS:
            m_idx, sp_p = probs_by_cluster[cname]
            p_va = _blend_cluster_probs(p_va, m_idx, sp_p[va_i], best_w)
        p_out[va_i] = p_va
    return p_out, chosen_ws


def calibrate_simplex_oof(stream_dict, lp_gm_meta, y, folds, n_draws=600, seed=77):
    """Leak-free per-fold Dirichlet simplex weight calibration over Level-1 logit streams + meta-head blend."""
    names = list(stream_dict.keys())
    S_all = np.stack([zscore_rows(stream_dict[n]) for n in names], axis=0)  # (K, N, 18)
    K, N, _ = S_all.shape
    rng = np.random.default_rng(seed)
    W_cand = np.vstack([
        np.full((1, K), 1.0 / K),
        rng.dirichlet(np.full(K, 1.5), size=n_draws),
    ])  # (M, K)

    lin_oof = np.zeros((N, 18), dtype=np.float64)
    comb_oof = np.zeros((N, 18), dtype=np.float64)
    fold_weights = []
    meta_alphas = []

    z_meta = zscore_rows(lp_gm_meta)
    for f_i, (tr_i, va_i) in enumerate(folds):
        S_tr = S_all[:, tr_i, :]  # (K, n_tr, 18)
        y_tr = y[tr_i]
        logits_all = np.einsum("mk,knc->mnc", W_cand, S_tr)
        preds_all = logits_all.argmax(axis=2)
        scores = np.array([balanced_accuracy_score(y_tr, preds_all[m]) for m in range(len(W_cand))])
        top5_idx = np.argsort(scores)[-5:]
        w_best = W_cand[top5_idx].mean(axis=0)
        w_best /= w_best.sum()
        fold_weights.append({n: float(w) for n, w in zip(names, w_best)})

        lin_tr = np.tensordot(w_best, S_tr, axes=(0, 0))
        lin_va = np.tensordot(w_best, S_all[:, va_i, :], axes=(0, 0))
        lin_oof[va_i] = lin_va

        z_ltr = zscore_rows(lin_tr)
        z_lva = zscore_rows(lin_va)
        best_a_ba, best_alpha = -1.0, 0.50
        for alpha in (0.20, 0.35, 0.50, 0.65, 0.80):
            cand = (1.0 - alpha) * z_ltr + alpha * z_meta[tr_i]
            ba_a = float(balanced_accuracy_score(y_tr, cand.argmax(1)))
            if ba_a > best_a_ba:
                best_a_ba, best_alpha = ba_a, alpha
        meta_alphas.append(best_alpha)
        comb_oof[va_i] = (1.0 - best_alpha) * z_lva + best_alpha * z_meta[va_i]

    return lin_oof, comb_oof, fold_weights, meta_alphas


def main():
    t0 = time.time()
    tr = pd.read_csv(TRAIN_PATH, dtype={"id": str})
    labels = sorted(tr["model"].unique())
    lbl2i = {l: i for i, l in enumerate(labels)}
    y = tr["model"].map(lbl2i).to_numpy(dtype=np.int64)
    texts = tr["text"].fillna("").astype(str).tolist()
    prompts = tr["prompt_id"].values

    folds = []
    for k in range(5):
        sp = json.loads((SPLIT_DIR / f"fold{k}/split.json").read_text())
        folds.append((np.array(sp["training_rows"], dtype=np.int64), np.array(sp["validation_rows"], dtype=np.int64)))

    # Leak-free inferred prompt clusters (training folds inferred strictly within tr_i; validation inferred strictly within va_i)
    tr_clusters_by_fold = [
        infer_prompt_clusters([texts[i] for i in tr_i], sim_threshold=0.40, max_cluster=18)[0]
        for tr_i, _ in folds
    ]
    val_clusters = np.zeros(len(tr), dtype=np.int32)
    off = 0
    for _, va_i in folds:
        cl, _ = infer_prompt_clusters([texts[i] for i in va_i], sim_threshold=0.40, max_cluster=18)
        val_clusters[va_i] = cl + off
        off += int(cl.max()) + 1

    stylo = np.nan_to_num(extract_stylometry(texts), nan=0.0, posinf=0.0, neginf=0.0)
    spec = json.loads(SPEC_PATH.read_text())
    ff = pd.read_csv(FLASH_FEAT_PATH, dtype={"id": str}).set_index("id").loc[tr["id"]]
    gf = pd.read_csv(GLM53_FEAT_PATH, dtype={"id": str}).set_index("id").loc[tr["id"]]
    pf = pd.read_parquet(PAIRED_FEAT_PATH).loc[tr["id"]]
    _, X_pb212 = build_pb_matrices(ff, gf, pf, spec, stylo)
    lp_pb212, ba_pb212, _, _ = fit_oof_tabular(X_pb212, y, folds, c_lr=0.025)
    lp_pb212_c, ba_pb212_c, _, _ = fit_oof_tabular_clustered(X_pb212, y, folds, tr_clusters_by_fold, val_clusters, c_lr=0.025)
    print(f"PB212 (GLM-5.3 + Flash + Stylo) 5-fold BA: raw={ba_pb212:.5f} | +ClusterCentered={ba_pb212_c:.5f}")

    # 1. Track A: 5-LLM TRACE + Menger Bank (raw + leak-free inferred-cluster centered!)
    track_a_res = {}
    lp_trace5 = None
    X_trace5 = None
    if TRACK_A_PQ.is_file():
        tdf = pd.read_parquet(TRACK_A_PQ)
        assert (tdf["id"].values == tr["id"].values).all()
        prefixes = sorted({c.split(":")[0] for c in tdf.columns if ":" in c and not c.startswith("diff_")})
        basic_cols = [f"{p}:{c}" for p in prefixes for c in FEAT_NAMES[:19] if f"{p}:{c}" in tdf.columns]
        all_cols = [c for c in tdf.columns if c != "id"]

        X_b19 = np.nan_to_num(tdf[basic_cols].to_numpy(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        X_trace5 = np.nan_to_num(tdf[all_cols].to_numpy(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        _, ba_b19, lr_b19, xgb_b19 = fit_oof_tabular(X_b19, y, folds, c_lr=0.04)
        _, ba_b19_c, lr_b19_c, xgb_b19_c = fit_oof_tabular_clustered(X_b19, y, folds, tr_clusters_by_fold, val_clusters, c_lr=0.04)

        lp_trace5_raw, ba_tr5, lr_tr5, xgb_tr5 = fit_oof_tabular(X_trace5, y, folds, c_lr=0.03)
        lp_trace5_c, ba_tr5_c, lr_tr5_c, xgb_tr5_c = fit_oof_tabular_clustered(X_trace5, y, folds, tr_clusters_by_fold, val_clusters, c_lr=0.03)
        lp_trace5 = lp_trace5_c if ba_tr5_c >= ba_tr5 else lp_trace5_raw

        # Joint 7-LLM Lie-Detector Bank (5 Modal LLMs + 2 GLM PB212!)
        X_7llm = np.hstack([X_pb212, X_trace5])
        lp_7llm_raw, ba_7llm, lr_7llm, xgb_7llm = fit_oof_tabular(X_7llm, y, folds, c_lr=0.025)
        lp_7llm_c, ba_7llm_c, lr_7llm_c, xgb_7llm_c = fit_oof_tabular_clustered(X_7llm, y, folds, tr_clusters_by_fold, val_clusters, c_lr=0.025)
        lp_7llm = lp_7llm_c if ba_7llm_c >= ba_7llm else lp_7llm_raw

        track_a_res = {
            "scorers": prefixes,
            "n_features": int(X_trace5.shape[1]),
            "basic19_ba": ba_b19,
            "basic19_centered_ba": ba_b19_c,
            "basic19_lr_ba": lr_b19,
            "basic19_xgb_ba": xgb_b19,
            "trace_menger_5llm_ba": ba_tr5,
            "trace_menger_5llm_centered_ba": ba_tr5_c,
            "trace_menger_5llm_lr_ba": lr_tr5,
            "trace_menger_5llm_xgb_ba": xgb_tr5,
            "trace_menger_5llm_centered_lr_ba": lr_tr5_c,
            "trace_menger_5llm_centered_xgb_ba": xgb_tr5_c,
            "trace_over_basic19_delta": ba_tr5 - ba_b19,
            "trace_over_basic19_centered_delta": ba_tr5_c - ba_b19_c,
            "joint_7llm_bank_ba": ba_7llm,
            "joint_7llm_centered_ba": ba_7llm_c,
            "joint_7llm_lr_ba": lr_7llm,
            "joint_7llm_xgb_ba": xgb_7llm,
            "joint_7llm_centered_lr_ba": lr_7llm_c,
            "joint_7llm_centered_xgb_ba": xgb_7llm_c,
        }
        print(f"Track A 5-LLM Basic-19      -> raw={ba_b19:.5f} | centered={ba_b19_c:.5f}")
        print(f"Track A 5-LLM TRACE+Menger  -> raw={ba_tr5:.5f} | centered={ba_tr5_c:.5f} (centered delta over Basic-19: {ba_tr5_c - ba_b19_c:+.5f})")
        print(f"Joint 7-LLM Lie-Detector    -> raw={ba_7llm:.5f} | centered={ba_7llm_c:.5f}")
    else:
        X_7llm = X_pb212
        lp_7llm = lp_pb212_c if ba_pb212_c >= ba_pb212 else lp_pb212

    # 2. Track D: Fresh Modal 5-Fold MultiRes Backbones
    track_d_res = {}
    modal_backbones = {}
    for bname in ("deberta_v3_multires", "llama31_8b_multires", "gemma2_9b_multires"):
        npz_p = CKPT_DIR / bname / "oof.npz"
        if not npz_p.is_file():
            continue
        z = np.load(npz_p, allow_pickle=True)
        z_lbls = [str(x) for x in z["labels"]]
        perm = [z_lbls.index(l) for l in labels]
        p_lg = z["plain"][:, perm].astype(np.float64)
        c_lg = z["centered"][:, perm].astype(np.float64)
        c_inf = np.zeros_like(p_lg)
        for _, va_i in folds:
            c_inf[va_i] = cluster_center_scores(p_lg[va_i], val_clusters[va_i])
        mix_inf = 0.65 * zscore_rows(p_lg) + 0.35 * zscore_rows(c_inf)
        mix_ora = 0.65 * zscore_rows(p_lg) + 0.35 * zscore_rows(c_lg)
        ba_p = float(balanced_accuracy_score(y, p_lg.argmax(1)))
        ba_c_ora = float(balanced_accuracy_score(y, c_lg.argmax(1)))
        ba_mix_inf = float(balanced_accuracy_score(y, mix_inf.argmax(1)))
        ba_mix_ora = float(balanced_accuracy_score(y, mix_ora.argmax(1)))
        track_d_res[bname] = {
            "plain_ba": ba_p,
            "oracle_centered_head_ba": ba_c_ora,
            "inferred_cluster_mix_ba": ba_mix_inf,
            "oracle_cluster_mix_ba": ba_mix_ora,
        }
        modal_backbones[bname] = (p_lg, c_inf, mix_inf)
        print(f"Track D {bname:22s}: plain={ba_p:.5f} | inf_mix={ba_mix_inf:.5f} | ora_mix={ba_mix_ora:.5f}")

    # 3. Fit Track S (14,400 strict_clean host-matched external rows)
    manifest = pd.read_parquet(MANIFEST_PATH)
    pool = pd.read_parquet(POOL_PATH, columns=["id", "text", "model"])
    rng = np.random.default_rng(101)
    ext_idx = []
    for m in labels:
        cand = np.where((pool["model"].values == m) & manifest["strict_clean"].values)[0]
        if len(cand) > 800:
            cand = rng.choice(cand, size=800, replace=False)
        ext_idx.extend(cand.tolist())
    ext_idx = np.array(sorted(ext_idx), dtype=np.int32)
    ext_texts = pool["text"].iloc[ext_idx].tolist()
    ext_y = np.array([lbl2i[m] for m in pool["model"].iloc[ext_idx].values], dtype=np.int64)
    ext_sty = np.nan_to_num(extract_stylometry(ext_texts), nan=0.0, posinf=0.0, neginf=0.0)
    del pool, manifest
    gc.collect()

    oof_s = np.zeros((len(tr), 18), dtype=np.float64)
    for f_i, (tr_i, va_i) in enumerate(folds):
        tr_t = [texts[i] for i in tr_i] + ext_texts
        tr_y_f = np.concatenate([y[tr_i], ext_y])
        sw = np.ones(len(tr_y_f), dtype=np.float32)
        sw[:len(tr_i)] = 4.0
        wv = TfidfVectorizer(ngram_range=(1, 3), min_df=2, max_features=22000, sublinear_tf=True, dtype=np.float32)
        cv = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=3, max_features=28000, sublinear_tf=True, dtype=np.float32)
        Xw_tr, Xc_tr = wv.fit_transform(tr_t), cv.fit_transform(tr_t)
        Xw_va, Xc_va = wv.transform([texts[i] for i in va_i]), cv.transform([texts[i] for i in va_i])
        sc = StandardScaler()
        st_tr = np.clip(sc.fit_transform(np.vstack([stylo[tr_i], ext_sty])), -6, 6)
        st_va = np.clip(sc.transform(stylo[va_i]), -6, 6)
        lr_s = LogisticRegression(C=1.5, class_weight="balanced", max_iter=130, tol=3e-3, random_state=42 + f_i)
        lr_s.fit(hstack([Xw_tr, Xc_tr, csr_matrix(st_tr * 0.25)], format="csr"), tr_y_f, sample_weight=sw)
        oof_s[va_i] = np.log(np.clip(lr_s.predict_proba(hstack([Xw_va, Xc_va, csr_matrix(st_va * 0.25)], format="csr")), 1e-12, 1.0))

    # 4. Build Pure First-Principles Non-Public Stack (ZERO pre-existing public Kaggle checkpoints!)
    pure_terms = []
    weights_map = {"gemma2_9b_multires": 0.38, "llama31_8b_multires": 0.34, "deberta_v3_multires": 0.20}
    for bname, (_, _, mix_inf) in modal_backbones.items():
        pure_terms.append(weights_map.get(bname, 0.25) * zscore_rows(mix_inf))
    if lp_trace5 is not None:
        pure_terms.append(0.22 * zscore_rows(lp_trace5))
    pure_terms.append(0.12 * zscore_rows(oof_s))

    pure_raw_lp = sum(pure_terms)
    p_pure_plain = apply_typographic_invariants(softmax(pure_raw_lp, axis=1), texts, labels)
    p_pure_cluster = apply_typographic_invariants(
        soft_cluster_repulsion(softmax(pure_raw_lp, axis=1), val_clusters, center_w=0.25, repel_w=0.28, steps=3),
        texts, labels,
    )
    ba_pure_plain = float(balanced_accuracy_score(y, p_pure_plain.argmax(1)))
    ba_pure_cluster = float(balanced_accuracy_score(y, p_pure_cluster.argmax(1)))
    print(f"\nPure First-Principles Non-Public Stack -> plain={ba_pure_plain:.5f} | +SoftCluster+Typo={ba_pure_cluster:.5f}")

    # 5. Full Grandmaster Fusion Stack (Fixed + Leak-Free Simplex Calibrated + Track E Specialists + Soft Repulsion)
    held = np.load(HELD_PATH, allow_pickle=True)
    q8 = np.load(SPLIT_DIR / "oof_reference.npz")
    wemm = np.load(WEMM_PATH)
    perm_h = [list(held["labels"]).index(l) for l in labels]
    q8_p = q8["plain"][:, perm_h]
    wm_p = wemm["plain"][:, perm_h]

    q8_c_inf = np.zeros_like(q8_p)
    for _, va_i in folds:
        q8_c_inf[va_i] = cluster_center_scores(q8_p[va_i], val_clusters[va_i])

    # Level-2 Out-of-fold Meta-Stacker over all logit streams + cluster-centered 7-LLM Lie-Detector Bank
    meta_blocks = [
        zscore_rows(q8_p), zscore_rows(q8_c_inf), zscore_rows(wm_p),
        zscore_rows(lp_7llm), zscore_rows(oof_s),
    ]
    all_stream_z = [zscore_rows(q8_p), zscore_rows(q8_c_inf), zscore_rows(wm_p), zscore_rows(lp_7llm), zscore_rows(oof_s)]
    stream_dict = {
        "q8_plain": q8_p,
        "q8_c_inf": q8_c_inf,
        "wemm_plain": wm_p,
        "bank_7llm": lp_7llm,
        "track_s": oof_s,
    }
    for bname in sorted(modal_backbones.keys()):
        p_lg, c_inf, _ = modal_backbones[bname]
        meta_blocks.extend([zscore_rows(p_lg), zscore_rows(c_inf)])
        all_stream_z.extend([zscore_rows(p_lg), zscore_rows(c_inf)])
        stream_dict[f"{bname}_plain"] = p_lg
        stream_dict[f"{bname}_c_inf"] = c_inf

    X_stream_blk = np.hstack(meta_blocks).astype(np.float32)
    # Fit Level-2 meta-stacker adding raw X_7llm + fold-wise inferred-cluster-centered X_7llm without touching already-centered logit streams
    oof_gm_lr = np.zeros((len(y), 18), dtype=np.float64)
    oof_gm_xgb = np.zeros((len(y), 18), dtype=np.float64)
    for f_i, (tr_i, va_i) in enumerate(folds):
        X_tr_gm = np.nan_to_num(
            np.hstack([X_stream_blk[tr_i], X_7llm[tr_i], cluster_center_scores(X_7llm[tr_i], tr_clusters_by_fold[f_i])]).astype(np.float32),
            nan=0.0, posinf=0.0, neginf=0.0,
        )
        X_va_gm = np.nan_to_num(
            np.hstack([X_stream_blk[va_i], X_7llm[va_i], cluster_center_scores(X_7llm[va_i], val_clusters[va_i])]).astype(np.float32),
            nan=0.0, posinf=0.0, neginf=0.0,
        )
        sc = StandardScaler().fit(X_tr_gm)
        X_tr_s = np.clip(sc.transform(X_tr_gm), -8.0, 8.0)
        X_va_s = np.clip(sc.transform(X_va_gm), -8.0, 8.0)
        lr_m = LogisticRegression(C=0.02, class_weight="balanced", max_iter=600, random_state=99 + f_i).fit(X_tr_s, y[tr_i])
        xgb_m = XGBClassifier(
            n_estimators=280, max_depth=3, learning_rate=0.035, subsample=0.8,
            colsample_bytree=0.55, reg_alpha=1.0, reg_lambda=4.0,
            tree_method="hist", device="cuda", random_state=99 + f_i,
        ).fit(X_tr_s, y[tr_i])
        oof_gm_lr[va_i] = np.log(np.clip(lr_m.predict_proba(X_va_s), 1e-8, 1.0))
        oof_gm_xgb[va_i] = np.log(np.clip(xgb_m.predict_proba(X_va_s), 1e-8, 1.0))
    lp_gm_meta = 0.45 * oof_gm_lr + 0.55 * oof_gm_xgb
    ba_gm_meta_raw = float(balanced_accuracy_score(y, lp_gm_meta.argmax(1)))
    print(f"Level-2 Meta-Stacker raw BA: {ba_gm_meta_raw:.5f}")

    # Track E Sibling Cluster Specialists (4 hard clusters)
    track_e_res, probs_by_cluster = fit_track_e_specialists(
        texts, y, ext_texts, ext_y, folds, tr_clusters_by_fold, val_clusters, lbl2i, X_7llm, all_stream_z
    )

    # Fixed-weight Grandmaster blend
    lin_gm = (
        0.24 * zscore_rows(q8_p) + 0.10 * zscore_rows(q8_c_inf) + 0.12 * zscore_rows(wm_p)
        + 0.22 * zscore_rows(lp_7llm) + 0.06 * zscore_rows(oof_s) + 0.26 * zscore_rows(pure_raw_lp)
    )
    gm_comb_lp = 0.50 * zscore_rows(lin_gm) + 0.50 * zscore_rows(lp_gm_meta)

    # Leak-free per-fold Dirichlet simplex calibrated blend
    lin_gm_oof, gm_simplex_lp, fold_weights, meta_alphas = calibrate_simplex_oof(stream_dict, lp_gm_meta, y, folds)
    ba_lin_oof = float(balanced_accuracy_score(y, lin_gm_oof.argmax(1)))

    # Evaluate progression: Single -> +Track E -> +InferredSoftCluster -> +OracleSoftCluster
    p_gm_single = apply_typographic_invariants(softmax(gm_comb_lp, axis=1), texts, labels)
    p_gm_te_raw, chosen_ws = apply_track_e_oof_calibrated(softmax(gm_comb_lp, axis=1), y, folds, probs_by_cluster)
    p_gm_te_single = apply_typographic_invariants(p_gm_te_raw, texts, labels)

    p_simplex_te_raw, chosen_ws_sim = apply_track_e_oof_calibrated(softmax(gm_simplex_lp, axis=1), y, folds, probs_by_cluster)
    p_simplex_single = apply_typographic_invariants(softmax(gm_simplex_lp, axis=1), texts, labels)
    p_simplex_te_single = apply_typographic_invariants(p_simplex_te_raw, texts, labels)

    p_gm_fixed_cluster = apply_typographic_invariants(
        soft_cluster_repulsion(softmax(gm_comb_lp, axis=1), val_clusters, center_w=0.35, repel_w=0.30, steps=3),
        texts, labels,
    )
    p_gm_te_cluster = apply_typographic_invariants(
        soft_cluster_repulsion(p_gm_te_raw, val_clusters, center_w=0.35, repel_w=0.30, steps=3),
        texts, labels,
    )
    p_simplex_te_cluster = apply_typographic_invariants(
        soft_cluster_repulsion(p_simplex_te_raw, val_clusters, center_w=0.35, repel_w=0.30, steps=3),
        texts, labels,
    )

    ba_gm_single = float(balanced_accuracy_score(y, p_gm_single.argmax(1)))
    ba_gm_te_single = float(balanced_accuracy_score(y, p_gm_te_single.argmax(1)))
    ba_simplex_single = float(balanced_accuracy_score(y, p_simplex_single.argmax(1)))
    ba_simplex_te_single = float(balanced_accuracy_score(y, p_simplex_te_single.argmax(1)))
    ba_gm_fixed_cluster = float(balanced_accuracy_score(y, p_gm_fixed_cluster.argmax(1)))
    ba_gm_te_cluster = float(balanced_accuracy_score(y, p_gm_te_cluster.argmax(1)))
    ba_simplex_te_cluster = float(balanced_accuracy_score(y, p_simplex_te_cluster.argmax(1)))

    use_simplex = ba_simplex_te_cluster >= ba_gm_te_cluster
    p_gm_cluster = p_simplex_te_cluster if use_simplex else p_gm_te_cluster
    best_raw_for_oracle = p_simplex_te_raw if use_simplex else p_gm_te_raw

    prompt_int = pd.factorize(prompts)[0]
    p_gm_oracle_soft = apply_typographic_invariants(
        soft_cluster_repulsion(best_raw_for_oracle, prompt_int, center_w=0.40, repel_w=0.32, steps=3),
        texts, labels,
    )
    ba_gm_cluster = float(balanced_accuracy_score(y, p_gm_cluster.argmax(1)))
    ba_gm_oracle_soft = float(balanced_accuracy_score(y, p_gm_oracle_soft.argmax(1)))

    print(f"\nGrandmaster Fixed   -> single={ba_gm_single:.5f} | +TrackE={ba_gm_te_single:.5f} | +FixedCluster={ba_gm_fixed_cluster:.5f} | +TrackE+Cluster={ba_gm_te_cluster:.5f}")
    print(f"Grandmaster Simplex -> lin_oof={ba_lin_oof:.5f} | single={ba_simplex_single:.5f} | +TrackE={ba_simplex_te_single:.5f} | +TrackE+Cluster={ba_simplex_te_cluster:.5f}")
    print(f"Final Selected Stack -> +InferredSoftCluster={ba_gm_cluster:.5f} | +OracleSoftCluster={ba_gm_oracle_soft:.5f}")

    # 6. 50-Draw Dirichlet Imbalanced + Partial-Prompt Simulator
    base_blend = softmax(0.50 * zscore_rows(held["pb115"][:, perm_h]) + 0.30 * zscore_rows(wm_p) + 0.20 * zscore_rows(q8_p), axis=1)
    mc = run_realistic_mc_simulator(
        y, prompts,
        {
            "BaseBlend": base_blend,
            "TrackF_MetaTypo": p_gm_single,
            "PureNonPublic_Cluster": p_pure_cluster,
            "Grandmaster_Fixed_Cluster": p_gm_fixed_cluster,
            "Grandmaster_Cluster": p_gm_cluster,
        },
        texts, labels, n_draws=50,
    )

    cm_b = confusion_matrix(y, base_blend.argmax(1), labels=range(18))
    cm_g = confusion_matrix(y, p_gm_cluster.argmax(1), labels=range(18))
    per_cls = {}
    print("\nPer-class Recall (Phase 1 BaseBlend -> Phase 2 Grandmaster_Cluster):")
    for i, l in enumerate(labels):
        r0 = float(cm_b[i, i] / cm_b[i].sum())
        r1 = float(cm_g[i, i] / cm_g[i].sum())
        per_cls[l] = {"phase1_base": r0, "phase2_gm": r1, "delta": r1 - r0}
        print(f"  {l:24s}: {r0:.3f} -> {r1:.3f} ({r1 - r0:+.3f})")

    ledger = load_ledger()
    out = {
        "pb212_ba": ba_pb212,
        "pb212_centered_ba": ba_pb212_c,
        "track_a": track_a_res,
        "track_d": track_d_res,
        "track_e_specialists": track_e_res,
        "track_e_oof_weights": chosen_ws_sim if use_simplex else chosen_ws,
        "pure_nonpublic_plain_ba": ba_pure_plain,
        "pure_nonpublic_cluster_ba": ba_pure_cluster,
        "gm_meta_raw_ba": ba_gm_meta_raw,
        "gm_single_passage_ba": ba_gm_single,
        "gm_track_e_single_ba": ba_gm_te_single,
        "gm_fixed_cluster_ba": ba_gm_fixed_cluster,
        "gm_fixed_track_e_cluster_ba": ba_gm_te_cluster,
        "gm_simplex_lin_oof_ba": ba_lin_oof,
        "gm_simplex_single_ba": ba_simplex_single,
        "gm_simplex_track_e_single_ba": ba_simplex_te_single,
        "gm_simplex_track_e_cluster_ba": ba_simplex_te_cluster,
        "gm_simplex_meta_alphas": meta_alphas,
        "gm_simplex_fold_weights": fold_weights,
        "gm_inferred_cluster_ba": ba_gm_cluster,
        "gm_oracle_soft_cluster_ba": ba_gm_oracle_soft,
        "mc_imbalanced_simulator": mc,
        "per_class_recall": per_cls,
        "modal_spend_ledger": ledger,
        "elapsed_s": float(time.time() - t0),
    }
    res_p = OUT_DIR / "results/phase2_modal_results.json"
    res_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved Phase 2 unified results -> {res_p} | Total Modal est spend: ${ledger['total_estimated_usd']:.4f}")


if __name__ == "__main__":
    main()
