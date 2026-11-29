"""Unified Phase 3 5-Fold CV & 50-Draw Qwen3-Emb Imbalanced/Partial-Prompt Simulator Evaluator.

Evaluates all 6 Phase 3 Pillars on canonical 5 prompt-disjoint folds:
  1. Exact Kaggle-parity clustering: Qwen3-Embedding-8B capped_agglo(cap=18, thr=0.70)
  2. 10-LLM Causal Lie-Detector Bank (8 Modal LLMs + GLM PB212, raw & cluster-centered)
  3. 4 Fresh Modal Backbones (DeBERTa-v3, Llama-3.1-8B, Gemma-2-9B, Qwen3-8B MultiView + z512)
  4. Cross-Passage Pairwise Sibling Comparator (deberta_pairwise_sib)
  5. Track S v2: 4-View strict_clean LinearSVC (char + word + word-shape + function-word)
  6. Two-Way Empirical Bayes (gauss.py) + Level-2 Meta + Leak-Free Calibrated Slack-Sinkhorn
"""
import gc
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.sparse import hstack as sp_hstack
from scipy.special import logsumexp, softmax
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, balanced_accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

sys.path.insert(0, "I:/llm/sprint_85/src")
sys.path.insert(0, "I:/llm/sprint_85/modal_phase2")
from run_phase1_tracks import (
    ResidualMLP,
    apply_typographic_invariants,
    cluster_center_scores,
    extract_stylometry,
    seed_all,
    train_eval_mlp,
    zscore_rows,
)
from spend_ledger import load_ledger
from trace_features import FEAT_NAMES
from tune_submission_post import build_pb_matrices

OUT_DIR = Path("I:/llm/sprint_85")
BASE_NB = OUT_DIR / "baselines/name-that-llm-glm-queue-ramp-sibling-residuals-0730.ipynb"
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

PHASE3_8LLM_PQ = OUT_DIR / "data/modal_phase3_8llm_trace.parquet"
QEMB_PATH = OUT_DIR / "data/qwen3_emb8b_train.npy"
CKPT_DIR = OUT_DIR / "checkpoints"

SIBLING_CLUSTERS = {
    "gemini_flash": ["gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"],
    "openai_core": ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra"],
    "fable_glm": ["claude-fable-5", "glm-5.3", "glm-5.3-flash"],
    "kimi_gpt": ["kimi-k3", "gpt-5.5"],
}

FW_SET = set(
    "a an the and or but if while although because as so than that which who whom whose this these those "
    "it its they them their theirs he him his she her hers we us our ours you your yours i me my mine "
    "in on at to from with without for of by over under between through into about is are was were be been "
    "being have has had do does did can could will would shall should may might must not no nor all any some "
    "each every both either neither other another such only also just very too more most less least here there "
    "when where why how what whether then now still yet even much many few little".split()
)
WORD_SHAPE_RX = re.compile(r"[^\W\d_]+")
TOKEN_ALL_RX = re.compile(r"\w+|[^\w\s]")


def _load_gauss_ns():
    nb = json.loads(BASE_NB.read_text(encoding="utf-8"))
    ns = {}
    exec("".join(nb["cells"][8]["source"]).split("\n", 1)[1], ns)
    return ns


def capped_agglo(S, cap=18, thr=0.64):
    """Exact O(N^2) capped agglomerative clustering matching infer.py (ARI=1.0 vs naive loop)."""
    n = len(S)
    if n < 2 or cap < 2:
        return np.arange(n, dtype=np.int32)
    A = S.astype(np.float32).copy()
    np.fill_diagonal(A, -np.inf)
    size = np.ones(n, np.int32)
    alive = np.ones(n, bool)
    lab = np.arange(n)
    row_arg = np.argmax(A, axis=1)
    row_max = A[np.arange(n), row_arg]
    while True:
        i = int(np.argmax(row_max))
        best = float(row_max[i])
        if not np.isfinite(best) or best < thr:
            break
        j = int(row_arg[i])
        if i > j:
            i, j = j, i
        new_sz = size[i] + size[j]
        new = (size[i] * A[i] + size[j] * A[j]) / new_sz
        new[~alive] = -np.inf
        new[i] = -np.inf
        new[j] = -np.inf
        size[i] = new_sz
        alive[j] = False
        new[alive & ((size + new_sz) > cap)] = -np.inf
        A[i] = new
        A[:, i] = new
        A[j] = -np.inf
        A[:, j] = -np.inf
        lab[lab == j] = i
        row_max[j] = -np.inf
        row_arg[i] = int(np.argmax(A[i]))
        row_max[i] = A[i, row_arg[i]]
        need = alive & ((row_arg == i) | (row_arg == j))
        need[i] = False
        if need.any():
            idx_n = np.where(need)[0]
            ra = np.argmax(A[idx_n], axis=1)
            row_arg[idx_n] = ra
            row_max[idx_n] = A[idx_n, ra]
        better = alive & (A[:, i] > row_max)
        better[i] = False
        if better.any():
            row_arg[better] = i
            row_max[better] = A[better, i]
    return np.unique(lab, return_inverse=True)[1].astype(np.int32)


def slack_sinkhorn(logp, clusters, tau=0.25, col_cap=1.05, iters=30, blend_w=0.75):
    """Bounded column-slack Sinkhorn assignment per cluster (safe under class imbalance & partial prompts)."""
    out = logp - logsumexp(logp, axis=1, keepdims=True)
    if blend_w <= 0.0:
        return softmax(out, axis=1)
    counts = np.bincount(clusters)
    for cid in np.where(counts >= 2)[0]:
        sub = np.where(clusters == cid)[0]
        k = len(sub)
        L = out[sub] / tau
        L -= L.max(axis=1, keepdims=True)
        Q = np.exp(np.clip(L, -40.0, 0.0))
        Q /= np.maximum(Q.sum(axis=1, keepdims=True), 1e-12)
        for _ in range(iters):
            cs = Q.sum(axis=0, keepdims=True)
            Q *= np.minimum(1.0, col_cap / np.maximum(cs, 1e-12))
            Q /= np.maximum(Q.sum(axis=1, keepdims=True), 1e-12)
        lp_q = np.log(np.clip(Q, 1e-12, 1.0))
        lp_q -= logsumexp(lp_q, axis=1, keepdims=True)
        w = blend_w * min(1.0, (k - 1) / 4.0)
        out[sub] = (1.0 - w) * out[sub] + w * lp_q
    return softmax(out, axis=1)


def fit_oof_tabular_clustered(X, y, folds, tr_cl, va_cl, c_lr=0.025, with_mlp=False, seed=42):
    """Fit 5-fold LR + CUDA XGBoost (+ optional ResidualMLP) on raw and raw+cluster-centered features."""
    oof_lr_r = np.zeros((len(y), 18), dtype=np.float64)
    oof_xgb_r = np.zeros((len(y), 18), dtype=np.float64)
    oof_lr_c = np.zeros((len(y), 18), dtype=np.float64)
    oof_xgb_c = np.zeros((len(y), 18), dtype=np.float64)
    oof_mlp_c = np.zeros((len(y), 18), dtype=np.float64)

    for f_i, (tr_i, va_i) in enumerate(folds):
        # Raw
        sc_r = StandardScaler().fit(X[tr_i])
        X_tr_r = np.clip(sc_r.transform(X[tr_i]), -8.0, 8.0)
        X_va_r = np.clip(sc_r.transform(X[va_i]), -8.0, 8.0)
        lr_r = LogisticRegression(C=c_lr, class_weight="balanced", max_iter=600, random_state=seed + f_i).fit(X_tr_r, y[tr_i])
        xgb_r = XGBClassifier(
            n_estimators=260, max_depth=3, learning_rate=0.035, subsample=0.8,
            colsample_bytree=0.55, reg_alpha=1.0, reg_lambda=4.0,
            tree_method="hist", device="cuda", random_state=seed + f_i,
        ).fit(X_tr_r, y[tr_i])
        oof_lr_r[va_i] = np.log(np.clip(lr_r.predict_proba(X_va_r), 1e-8, 1.0))
        oof_xgb_r[va_i] = np.log(np.clip(xgb_r.predict_proba(X_va_r), 1e-8, 1.0))

        # Raw + leak-free inferred-cluster centered
        X_tr_aug = np.hstack([X[tr_i], cluster_center_scores(X[tr_i], tr_cl[f_i])])
        X_va_aug = np.hstack([X[va_i], cluster_center_scores(X[va_i], va_cl[va_i])])
        sc_c = StandardScaler().fit(X_tr_aug)
        X_tr_c = np.clip(sc_c.transform(X_tr_aug), -8.0, 8.0)
        X_va_c = np.clip(sc_c.transform(X_va_aug), -8.0, 8.0)
        lr_c = LogisticRegression(C=c_lr, class_weight="balanced", max_iter=600, random_state=seed + f_i).fit(X_tr_c, y[tr_i])
        xgb_c = XGBClassifier(
            n_estimators=280, max_depth=3, learning_rate=0.035, subsample=0.8,
            colsample_bytree=0.50, reg_alpha=1.0, reg_lambda=4.0,
            tree_method="hist", device="cuda", random_state=seed + f_i,
        ).fit(X_tr_c, y[tr_i])
        oof_lr_c[va_i] = np.log(np.clip(lr_c.predict_proba(X_va_c), 1e-8, 1.0))
        oof_xgb_c[va_i] = np.log(np.clip(xgb_c.predict_proba(X_va_c), 1e-8, 1.0))
        if with_mlp:
            oof_mlp_c[va_i] = train_eval_mlp(X_tr_c.astype(np.float32), y[tr_i], X_va_c.astype(np.float32), epochs=30, lr=1e-3, wd=2e-2)

    lp_raw = 0.45 * oof_lr_r + 0.55 * oof_xgb_r
    lp_cen = (0.35 * oof_lr_c + 0.45 * oof_xgb_c + 0.20 * oof_mlp_c) if with_mlp else (0.45 * oof_lr_c + 0.55 * oof_xgb_c)
    return lp_raw, lp_cen, oof_mlp_c


def fit_track_s_v2(texts, y, ext_texts, ext_y, folds):
    """4-View LinearSVC (char + word + word-shape + function-word) on official + 14.4k strict_clean."""
    def _shape(t):
        return WORD_SHAPE_RX.sub(lambda m: "X" if m[0].isupper() else "x", t)

    def _func(t):
        return " ".join(w.lower() if (w.lower() in FW_SET or not w.isalnum()) else "CONTENT" for w in TOKEN_ALL_RX.findall(t))

    all_texts = texts + ext_texts
    t_shape = [_shape(t) for t in all_texts]
    t_func = [_func(t) for t in all_texts]
    n_off = len(texts)

    v_char = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), lowercase=False, sublinear_tf=True, min_df=3, max_features=80000, dtype=np.float32).fit_transform(all_texts)
    v_word = TfidfVectorizer(analyzer="word", token_pattern=r"(?u)\b\w+\b|[^\w\s]", ngram_range=(1, 3), lowercase=False, sublinear_tf=True, min_df=2, max_features=70000, dtype=np.float32).fit_transform(all_texts) * 0.7
    v_shp = TfidfVectorizer(analyzer="char", ngram_range=(2, 6), lowercase=False, sublinear_tf=True, min_df=2, max_features=35000, dtype=np.float32).fit_transform(t_shape) * 0.5
    v_fnc = TfidfVectorizer(analyzer="word", token_pattern=r"(?u)\b\w+\b|[^\w\s]", ngram_range=(1, 3), lowercase=False, sublinear_tf=True, min_df=2, max_features=30000, dtype=np.float32).fit_transform(t_func) * 0.5
    X_all = sp_hstack([v_char, v_word, v_shp, v_fnc], format="csr")
    X_off = X_all[:n_off]
    X_ext = X_all[n_off:]

    oof_svc = np.zeros((n_off, 18), dtype=np.float64)
    for f_i, (tr_i, va_i) in enumerate(folds):
        X_tr = sp_hstack([X_off[tr_i].T, X_ext.T], format="csr").T if False else None
        from scipy.sparse import vstack as sp_vstack
        X_tr = sp_vstack([X_off[tr_i], X_ext], format="csr")
        y_tr = np.concatenate([y[tr_i], ext_y])
        sw = np.ones(len(y_tr), dtype=np.float32)
        sw[:len(tr_i)] = 3.0
        clf = LinearSVC(C=0.5, class_weight="balanced", max_iter=4000, random_state=42 + f_i)
        clf.fit(X_tr, y_tr, sample_weight=sw)
        dec = clf.decision_function(X_off[va_i])
        oof_svc[va_i] = dec - logsumexp(dec, axis=1, keepdims=True)
    return oof_svc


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

    # Pillar 1: Exact Kaggle-parity clustering via Qwen3-Embedding-8B
    emb = np.load(QEMB_PATH).astype(np.float32)
    assert emb.shape == (len(tr), 4096) and np.isfinite(emb).all()
    tr_qcl = [capped_agglo(emb[tr_i] @ emb[tr_i].T, cap=18, thr=0.64) for tr_i, _ in folds]
    val_qcl = np.zeros(len(tr), dtype=np.int32)
    off = 0
    for _, va_i in folds:
        cl = capped_agglo(emb[va_i] @ emb[va_i].T, cap=18, thr=0.64)
        val_qcl[va_i] = cl + off
        off += int(cl.max()) + 1
    ari_q = float(adjusted_rand_score(p_int, val_qcl))
    print(f"Qwen3-Emb-8B capped_agglo(thr=0.64, cap=18) -> {int(val_qcl.max())+1} clusters, ARI={ari_q:.4f}")

    # Stylometry + PB212 + 8-LLM Modal TRACE+Menger = 10-LLM Lie-Detector Bank
    stylo = np.nan_to_num(extract_stylometry(texts), copy=True, nan=0.0, posinf=0.0, neginf=0.0)
    spec = json.loads(SPEC_PATH.read_text())
    ff = pd.read_csv(FLASH_FEAT_PATH, dtype={"id": str}).set_index("id").loc[tr["id"]]
    gf = pd.read_csv(GLM53_FEAT_PATH, dtype={"id": str}).set_index("id").loc[tr["id"]]
    pf = pd.read_parquet(PAIRED_FEAT_PATH).loc[tr["id"]]
    _, X_pb212 = build_pb_matrices(ff, gf, pf, spec, stylo)

    tdf8 = pd.read_parquet(PHASE3_8LLM_PQ)
    assert (tdf8["id"].values == tr["id"].values).all()
    cols8 = [c for c in tdf8.columns if c != "id"]
    X_8llm = np.nan_to_num(tdf8[cols8].to_numpy(np.float32), copy=True, nan=0.0, posinf=0.0, neginf=0.0)
    X_10llm = np.hstack([X_pb212, X_8llm])

    lp8_raw, lp8_cen, _ = fit_oof_tabular_clustered(X_8llm, y, folds, tr_qcl, val_qcl, c_lr=0.03, with_mlp=False, seed=42)
    lp10_raw, lp10_cen, lp10_mlp = fit_oof_tabular_clustered(X_10llm, y, folds, tr_qcl, val_qcl, c_lr=0.025, with_mlp=True, seed=55)
    ba8_r, ba8_c = float(balanced_accuracy_score(y, lp8_raw.argmax(1))), float(balanced_accuracy_score(y, lp8_cen.argmax(1)))
    ba10_r, ba10_c, ba10_m = (
        float(balanced_accuracy_score(y, lp10_raw.argmax(1))),
        float(balanced_accuracy_score(y, lp10_cen.argmax(1))),
        float(balanced_accuracy_score(y, lp10_mlp.argmax(1))),
    )
    print(f"8-LLM  TRACE+Menger BA -> raw={ba8_r:.5f} | +QwenClusterCentered={ba8_c:.5f}")
    print(f"10-LLM Lie-Detector BA -> raw={ba10_r:.5f} | +QwenClusterCentered={ba10_c:.5f} (MLP={ba10_m:.5f})")

    # Pillar 2: Fresh Modal MultiRes/MultiView Backbones
    backbone_streams = {}
    backbone_res = {}
    z512_q3 = None
    for bname in ("deberta_v3_multires", "llama31_8b_multires", "gemma2_9b_multires", "qwen3_8b_multiview"):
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
            c_inf[va_i] = cluster_center_scores(p_lg[va_i], val_qcl[va_i])
        mix_inf = 0.65 * zscore_rows(p_lg) + 0.35 * zscore_rows(c_inf)
        backbone_streams[bname] = (p_lg, c_inf, mix_inf)
        backbone_res[bname] = {
            "plain_ba": float(balanced_accuracy_score(y, p_lg.argmax(1))),
            "oracle_cent_head_ba": float(balanced_accuracy_score(y, c_lg.argmax(1))),
            "qcluster_mix_ba": float(balanced_accuracy_score(y, mix_inf.argmax(1))),
        }
        if bname == "qwen3_8b_multiview" and "z512" in z:
            z512_q3 = z["z512"].astype(np.float64)
        print(f"Backbone {bname:20s} -> plain={backbone_res[bname]['plain_ba']:.5f} | qmix={backbone_res[bname]['qcluster_mix_ba']:.5f} | cent_head={backbone_res[bname]['oracle_cent_head_ba']:.5f}")

    # Pillar 3: Cross-Passage Pairwise Sibling Cross-Encoder
    pair_npz = CKPT_DIR / "deberta_pairwise_sib/oof.npz"
    oof_pair = None
    pair_res = {}
    if pair_npz.is_file():
        pz = np.load(pair_npz, allow_pickle=True)
        p_lbls = [str(x) for x in pz["labels"]]
        perm_p = [p_lbls.index(l) for l in labels]
        oof_pair = pz["pair_logits"][:, perm_p].astype(np.float64)
        ba_pair = float(balanced_accuracy_score(y, oof_pair.argmax(1)))
        pair_res["overall_ba"] = ba_pair
        for cname, members in SIBLING_CLUSTERS.items():
            m_idx = [lbl2i[m] for m in members]
            mask = np.isin(y, m_idx)
            y_loc = np.array([m_idx.index(int(v)) for v in y[mask]])
            pred_loc = oof_pair[mask][:, m_idx].argmax(1)
            pair_res[f"{cname}_within_ba"] = float(balanced_accuracy_score(y_loc, pred_loc))
        print(f"Pairwise Sibling DeBERTa -> overall BA={ba_pair:.5f} | clusters={ {k: round(v, 4) for k, v in pair_res.items() if 'within' in k} }")

    # Pillar 4: Track S v2 (4-View LinearSVC on official + 14.4k strict_clean)
    manifest = pd.read_parquet(MANIFEST_PATH)
    pool = pd.read_parquet(POOL_PATH, columns=["id", "text", "model"])
    rng_ext = np.random.default_rng(101)
    ext_idx = []
    for m in labels:
        cand = np.where((pool["model"].values == m) & manifest["strict_clean"].values)[0]
        if len(cand) > 800:
            cand = rng_ext.choice(cand, size=800, replace=False)
        ext_idx.extend(cand.tolist())
    ext_idx = np.array(sorted(ext_idx), dtype=np.int32)
    ext_texts = pool["text"].iloc[ext_idx].fillna("").astype(str).tolist()
    ext_y = np.array([lbl2i[m] for m in pool["model"].iloc[ext_idx].values], dtype=np.int64)
    del pool, manifest
    gc.collect()

    oof_svc4 = fit_track_s_v2(texts, y, ext_texts, ext_y, folds)
    ba_svc4 = float(balanced_accuracy_score(y, oof_svc4.argmax(1)))
    print(f"Track S v2 (4-View strict_clean LinearSVC) BA: {ba_svc4:.5f}")

    # Pillar 5: Cached Reference Backbones
    held = np.load(HELD_PATH, allow_pickle=True)
    q8 = np.load(SPLIT_DIR / "oof_reference.npz")
    wm = np.load(WEMM_PATH)
    perm_h = [list(held["labels"]).index(l) for l in labels]
    q8_p = q8["plain"][:, perm_h].astype(np.float64)
    wm_p = wm["plain"][:, perm_h].astype(np.float64)
    h_style = held["style"][:, perm_h].astype(np.float64)
    h_pb115 = held["pb115"][:, perm_h].astype(np.float64)
    q8_c_inf = np.zeros_like(q8_p)
    for _, va_i in folds:
        q8_c_inf[va_i] = cluster_center_scores(q8_p[va_i], val_qcl[va_i])

    # Pillar 6A: Pure First-Principles Non-Public Stack (ZERO pre-existing public Kaggle checkpoints!)
    pure_terms = [0.22 * zscore_rows(lp8_cen), 0.14 * zscore_rows(oof_svc4)]
    w_pure = {"qwen3_8b_multiview": 0.30, "llama31_8b_multires": 0.25, "gemma2_9b_multires": 0.25, "deberta_v3_multires": 0.14}
    for bname, (_, _, mix_inf) in backbone_streams.items():
        pure_terms.append(w_pure.get(bname, 0.20) * zscore_rows(mix_inf))
    if oof_pair is not None:
        pure_terms.append(0.18 * zscore_rows(oof_pair))
    pure_lin = sum(pure_terms)
    p_pure_single = apply_typographic_invariants(softmax(pure_lin, axis=1), texts, labels)
    p_pure_sink = apply_typographic_invariants(slack_sinkhorn(pure_lin, val_qcl, tau=0.30, col_cap=1.05, iters=30, blend_w=0.75), texts, labels)
    ba_pure_single = float(balanced_accuracy_score(y, p_pure_single.argmax(1)))
    ba_pure_sink = float(balanced_accuracy_score(y, p_pure_sink.argmax(1)))
    print(f"\nPure First-Principles Non-Public Stack -> single={ba_pure_single:.5f} | +SlackSinkhorn={ba_pure_sink:.5f}")

    # Pillar 6B: Two-Way Empirical Bayes (gauss.py) over ALL Phase 3 streams + z512 + 10-LLM features
    gauss_blocks = [
        zscore_rows(q8_p), zscore_rows(wm_p), zscore_rows(h_style), zscore_rows(h_pb115),
        zscore_rows(oof_svc4), zscore_rows(lp10_cen),
    ]
    for bname in sorted(backbone_streams.keys()):
        gauss_blocks.append(zscore_rows(backbone_streams[bname][0]))
    if oof_pair is not None:
        gauss_blocks.append(zscore_rows(oof_pair))

    X_base_gauss = np.hstack(gauss_blocks + [X_10llm]).astype(np.float64)
    oof_gauss_inf = np.zeros((len(tr), 18), dtype=np.float64)
    oof_gauss_ora = np.zeros((len(tr), 18), dtype=np.float64)
    gauss_prms = []
    pca_models = []
    for f_i, (tr_i, va_i) in enumerate(folds):
        if z512_q3 is not None:
            pca = PCA(n_components=128, random_state=42).fit(z512_q3[tr_i])
            X_tr_g = np.hstack([X_base_gauss[tr_i], pca.transform(z512_q3[tr_i])])
            X_va_g = np.hstack([X_base_gauss[va_i], pca.transform(z512_q3[va_i])])
            pca_models.append(pca)
        else:
            X_tr_g, X_va_g = X_base_gauss[tr_i], X_base_gauss[va_i]
        prm = gauss_ns["fit"](X_tr_g, y[tr_i], prompts[tr_i], {"d": 128, "repel": True, "iters": 5})
        gauss_prms.append(prm)
        oof_gauss_inf[va_i] = gauss_ns["scores"](X_va_g, val_qcl[va_i], prm, Tg=2.0)
        oof_gauss_ora[va_i] = gauss_ns["scores"](X_va_g, p_int[va_i], prm, Tg=2.0)

    ba_gauss_inf = float(balanced_accuracy_score(y, oof_gauss_inf.argmax(1)))
    ba_gauss_ora = float(balanced_accuracy_score(y, oof_gauss_ora.argmax(1)))
    print(f"Two-Way Empirical Bayes (Phase 3 Full) -> InferredQClusters={ba_gauss_inf:.5f} | OracleClusters={ba_gauss_ora:.5f}")

    # Level-2 Meta-Stacker (LR + CUDA XGB + MLP) over all streams
    meta_blocks = [
        zscore_rows(q8_p), zscore_rows(q8_c_inf), zscore_rows(wm_p),
        zscore_rows(h_style), zscore_rows(h_pb115), zscore_rows(oof_svc4),
        zscore_rows(lp10_cen), zscore_rows(oof_gauss_inf),
    ]
    for bname in sorted(backbone_streams.keys()):
        p_lg, c_inf, _ = backbone_streams[bname]
        meta_blocks.extend([zscore_rows(p_lg), zscore_rows(c_inf)])
    if oof_pair is not None:
        meta_blocks.append(zscore_rows(oof_pair))
    X_meta_streams = np.hstack(meta_blocks).astype(np.float32)

    oof_meta_lr = np.zeros((len(tr), 18), dtype=np.float64)
    oof_meta_xgb = np.zeros((len(tr), 18), dtype=np.float64)
    oof_meta_mlp = np.zeros((len(tr), 18), dtype=np.float64)
    for f_i, (tr_i, va_i) in enumerate(folds):
        X_tr_m = np.nan_to_num(
            np.hstack([X_meta_streams[tr_i], X_10llm[tr_i], cluster_center_scores(X_10llm[tr_i], tr_qcl[f_i])]).astype(np.float32),
            copy=True, nan=0.0, posinf=0.0, neginf=0.0,
        )
        X_va_m = np.nan_to_num(
            np.hstack([X_meta_streams[va_i], X_10llm[va_i], cluster_center_scores(X_10llm[va_i], val_qcl[va_i])]).astype(np.float32),
            copy=True, nan=0.0, posinf=0.0, neginf=0.0,
        )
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
    print(f"Level-2 Meta-Stacker (LR+XGB+MLP) BA: {ba_meta:.5f}")

    # Linear single-passage anchor + leak-free outer-fold tuning of blend weights & Slack-Sinkhorn
    lin_base = (
        0.20 * zscore_rows(q8_p) + 0.11 * zscore_rows(wm_p) + 0.11 * zscore_rows(h_style)
        + 0.15 * zscore_rows(h_pb115) + 0.09 * zscore_rows(lp10_cen) + 0.05 * zscore_rows(oof_svc4)
        + (0.11 * zscore_rows(backbone_streams["qwen3_8b_multiview"][2]) if "qwen3_8b_multiview" in backbone_streams else 0.0)
        + (0.08 * zscore_rows(backbone_streams["llama31_8b_multires"][2]) if "llama31_8b_multires" in backbone_streams else 0.0)
        + (0.06 * zscore_rows(backbone_streams["gemma2_9b_multires"][2]) if "gemma2_9b_multires" in backbone_streams else 0.0)
        + (0.04 * zscore_rows(backbone_streams["deberta_v3_multires"][2]) if "deberta_v3_multires" in backbone_streams else 0.0)
    )
    if oof_pair is not None:
        lin_base = lin_base + 0.10 * zscore_rows(oof_pair)

    p_single_pass = apply_typographic_invariants(softmax(0.50 * zscore_rows(lin_base) + 0.50 * zscore_rows(oof_meta), axis=1), texts, labels)
    ba_single_pass = float(balanced_accuracy_score(y, p_single_pass.argmax(1)))

    # Leak-free out-of-fold tuning of (w_gauss, w_meta, tau, col_cap, blend_w) on tr_i (composite full + imbalanced draw objective)
    z_g = zscore_rows(oof_gauss_inf)
    z_m = zscore_rows(oof_meta)
    z_l = zscore_rows(lin_base)
    z_pr = zscore_rows(oof_pair) if oof_pair is not None else np.zeros_like(z_l)

    cand_blends = [
        (0.55, 0.25, 0.20, 0.00),
        (0.60, 0.25, 0.10, 0.05),
        (0.65, 0.20, 0.10, 0.05),
        (0.50, 0.30, 0.15, 0.05),
    ]
    cand_sink = [
        (0.28, 1.06, 0.70),
        (0.25, 1.04, 0.80),
        (0.20, 1.02, 0.85),
        (0.32, 1.08, 0.65),
    ]

    rng_tune = np.random.default_rng(777)
    p_gm_phase3 = np.zeros((len(tr), 18), dtype=np.float64)
    p_gm_raw_lp = np.zeros((len(tr), 18), dtype=np.float64)
    chosen_cfgs = []

    for f_i, (tr_i, va_i) in enumerate(folds):
        # 10 fixed imbalanced partial draws strictly inside tr_i
        tr_p_uniq = np.unique(prompts[tr_i])
        draws_tr = []
        for _ in range(10):
            cw = rng_tune.dirichlet(np.full(18, 1.5))
            sub_pos = []
            for pid in tr_p_uniq:
                pos_l = np.where(prompts[tr_i] == pid)[0]
                kd = int(rng_tune.integers(1, len(pos_l) + 1))
                if kd < len(pos_l):
                    pw = cw[y[tr_i][pos_l]]
                    pw /= pw.sum()
                    sub_pos.extend(rng_tune.choice(pos_l, size=kd, replace=False, p=pw).tolist())
                else:
                    sub_pos.extend(pos_l.tolist())
            draws_tr.append(np.array(sorted(sub_pos), dtype=np.int64))

        best_score, best_cfg = -1.0, (cand_blends[0], cand_sink[0])
        tr_texts_f = [texts[i] for i in tr_i]
        # Cluster tr_i globally by tr_qcl[f_i]
        for wb in cand_blends:
            lp_tr = wb[0] * z_g[tr_i] + wb[1] * z_m[tr_i] + wb[2] * z_l[tr_i] + wb[3] * z_pr[tr_i]
            for ws in cand_sink:
                p_tr = apply_typographic_invariants(slack_sinkhorn(lp_tr, tr_qcl[f_i], tau=ws[0], col_cap=ws[1], iters=25, blend_w=ws[2]), tr_texts_f, labels)
                ba_full = float(balanced_accuracy_score(y[tr_i], p_tr.argmax(1)))
                imb_scores = [float(balanced_accuracy_score(y[tr_i][d_pos], p_tr[d_pos].argmax(1))) for d_pos in draws_tr]
                score = 0.65 * ba_full + 0.35 * float(np.mean(imb_scores))
                if score > best_score:
                    best_score = score
                    best_cfg = (wb, ws)
        chosen_cfgs.append({"blend": best_cfg[0], "sinkhorn": best_cfg[1], "tr_score": best_score})

        wb, ws = best_cfg
        lp_va = wb[0] * z_g[va_i] + wb[1] * z_m[va_i] + wb[2] * z_l[va_i] + wb[3] * z_pr[va_i]
        p_gm_raw_lp[va_i] = lp_va
        cl_va_loc = np.unique(val_qcl[va_i], return_inverse=True)[1]
        p_gm_phase3[va_i] = apply_typographic_invariants(
            slack_sinkhorn(lp_va, cl_va_loc, tau=ws[0], col_cap=ws[1], iters=30, blend_w=ws[2]),
            [texts[i] for i in va_i], labels,
        )

    ba_phase3_final = float(balanced_accuracy_score(y, p_gm_phase3.argmax(1)))

    # Oracle Qwen-cluster ceiling reference (same blend with true prompt_id groups)
    lp_ora_full = 0.60 * zscore_rows(oof_gauss_ora) + 0.25 * z_m + 0.10 * z_l + 0.05 * z_pr
    p_ora_final = apply_typographic_invariants(slack_sinkhorn(lp_ora_full, p_int, tau=0.22, col_cap=1.03, iters=30, blend_w=0.80), texts, labels)
    ba_phase3_ora = float(balanced_accuracy_score(y, p_ora_final.argmax(1)))

    print(f"\nPhase 3 Single-Passage (no cluster) BA : {ba_single_pass:.5f}")
    print(f"Phase 3 Final Inferred-Cluster BA      : {ba_phase3_final:.5f}  (Oracle Clusters: {ba_phase3_ora:.5f})")

    # 50-Draw Dirichlet(1.5) Imbalanced + Partial-Prompt (k in 1..18) Simulator with dynamic Qwen3-Emb clustering
    base_blend = softmax(0.50 * zscore_rows(h_pb115) + 0.30 * zscore_rows(wm_p) + 0.20 * zscore_rows(q8_p), axis=1)
    rng_mc = np.random.default_rng(2026)
    uniq_p = np.unique(prompts)
    mc_vals = {"BaseBlend": [], "SinglePassage_Phase3": [], "PureNonPublic_Phase3": [], "Grandmaster_Phase3_InferredQ": []}

    for d in range(50):
        cw = rng_mc.dirichlet(np.full(18, 1.5))
        keep = []
        for pid in uniq_p:
            rows = np.where(prompts == pid)[0]
            kd = int(rng_mc.integers(1, len(rows) + 1))
            if kd < len(rows):
                pw = cw[y[rows]]
                pw /= pw.sum()
                sub = rng_mc.choice(rows, size=kd, replace=False, p=pw)
            else:
                sub = rows
            keep.extend(sub.tolist())
        keep = np.array(sorted(keep), dtype=np.int64)
        E_k = emb[keep]
        cl_k = capped_agglo(E_k @ E_k.T, cap=18, thr=0.64)
        # Re-score Two-Way Empirical Bayes strictly on the dynamic clusters cl_k of this draw!
        g_k = np.zeros((len(keep), 18), dtype=np.float64)
        for k in range(5):
            m = fold_of[keep] == k
            if m.any():
                gk_va = X_base_gauss[keep[m]]
                if z512_q3 is not None:
                    gk_va = np.hstack([gk_va, pca_models[k].transform(z512_q3[keep[m]])])
                g_k[m] = gauss_ns["scores"](gk_va, np.unique(cl_k[m], return_inverse=True)[1], gauss_prms[k], Tg=2.0)

        # Evaluate dynamic Slack-Sinkhorn using each fold's selected config
        sub_t = [texts[i] for i in keep]
        mc_vals["BaseBlend"].append(float(balanced_accuracy_score(y[keep], base_blend[keep].argmax(1))))
        mc_vals["SinglePassage_Phase3"].append(float(balanced_accuracy_score(y[keep], p_single_pass[keep].argmax(1))))
        p_pure_mc = apply_typographic_invariants(slack_sinkhorn(pure_lin[keep], cl_k, tau=0.30, col_cap=1.05, iters=30, blend_w=0.75), sub_t, labels)
        mc_vals["PureNonPublic_Phase3"].append(float(balanced_accuracy_score(y[keep], p_pure_mc.argmax(1))))

        p_gm_mc = np.zeros((len(keep), 18), dtype=np.float64)
        zg_k = zscore_rows(g_k)
        for k in range(5):
            m = fold_of[keep] == k
            if m.any():
                wb = chosen_cfgs[k]["blend"]
                ws = chosen_cfgs[k]["sinkhorn"]
                idx_m = keep[m]
                lp_m = wb[0] * zg_k[m] + wb[1] * z_m[idx_m] + wb[2] * z_l[idx_m] + wb[3] * z_pr[idx_m]
                cl_m = np.unique(cl_k[m], return_inverse=True)[1]
                p_gm_mc[m] = apply_typographic_invariants(
                    slack_sinkhorn(lp_m, cl_m, tau=ws[0], col_cap=ws[1], iters=25, blend_w=ws[2]),
                    [texts[i] for i in idx_m], labels,
                )
        mc_vals["Grandmaster_Phase3_InferredQ"].append(float(balanced_accuracy_score(y[keep], p_gm_mc.argmax(1))))

    mc_summary = {k: {"mean": float(np.mean(v)), "std": float(np.std(v))} for k, v in mc_vals.items()}
    print("\n50-Draw Dirichlet(1.5) + Dynamic Qwen3-Emb Partial-Prompt Simulator:")
    for k, v in mc_summary.items():
        print(f"  {k:30s}: {v['mean']:.5f} +/- {v['std']:.5f}")

    cm_b = confusion_matrix(y, base_blend.argmax(1), labels=range(18))
    cm_3 = confusion_matrix(y, p_gm_phase3.argmax(1), labels=range(18))
    per_cls = {}
    print("\nPer-class Recall (BaseBlend -> Phase 3 Grandmaster_InferredQ):")
    for i, l in enumerate(labels):
        r0 = float(cm_b[i, i] / cm_b[i].sum())
        r1 = float(cm_3[i, i] / cm_3[i].sum())
        per_cls[l] = {"base_blend": r0, "phase3_gm": r1, "delta": r1 - r0}
        print(f"  {l:24s}: {r0:.3f} -> {r1:.3f} ({r1 - r0:+.3f})")

    # Also save Phase 3 combined OOF npz for build_submission_v2.py
    save_kwargs = dict(
        ids=tr["id"].to_numpy(dtype=str),
        labels=np.array(labels),
        y=y,
        val_qcl=val_qcl,
        oof_gauss_inf=oof_gauss_inf,
        oof_meta=oof_meta,
        oof_svc4=oof_svc4,
        lp8_cen=lp8_cen,
        lp10_cen=lp10_cen,
        lin_base=lin_base,
        p_gm_raw_lp=p_gm_raw_lp,
        p_gm_phase3=p_gm_phase3,
        ext_idx=ext_idx.astype(np.uint32),
        X_pb212=X_pb212.astype(np.float32),
    )
    if oof_pair is not None:
        save_kwargs["oof_pair"] = oof_pair
    np.savez(OUT_DIR / "data/phase3_oof_stack.npz", **save_kwargs)

    ledger = load_ledger()
    out = {
        "qwen3_emb_cluster_ari": ari_q,
        "track_a_8llm_raw_ba": ba8_r,
        "track_a_8llm_centered_ba": ba8_c,
        "track_a_10llm_raw_ba": ba10_r,
        "track_a_10llm_centered_ba": ba10_c,
        "track_a_10llm_mlp_ba": ba10_m,
        "backbones": backbone_res,
        "pairwise_deberta": pair_res,
        "track_s_v2_svc4_ba": ba_svc4,
        "pure_nonpublic_single_ba": ba_pure_single,
        "pure_nonpublic_sinkhorn_ba": ba_pure_sink,
        "gauss_two_way_inferred_ba": ba_gauss_inf,
        "gauss_two_way_oracle_ba": ba_gauss_ora,
        "meta_stacker_ba": ba_meta,
        "phase3_single_passage_ba": ba_single_pass,
        "phase3_final_inferred_ba": ba_phase3_final,
        "phase3_final_oracle_ba": ba_phase3_ora,
        "chosen_fold_cfgs": chosen_cfgs,
        "mc_50_draws": mc_summary,
        "per_class_recall": per_cls,
        "modal_spend_ledger": ledger,
        "elapsed_s": float(time.time() - t0),
    }
    res_p = OUT_DIR / "results/phase3_grandmaster_results.json"
    res_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved Phase 3 results -> {res_p} | Modal est total spend: ${ledger['total_estimated_usd']:.4f}")


if __name__ == "__main__":
    main()
