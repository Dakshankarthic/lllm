"""Build & verify Sprint-85 v5 (fixes v4 0.685 V1=OFF skip bug + gauss scaling bug, reuses ntl-sprint85-v4-assets)."""
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "I:/llm/sprint_85/src")
sys.path.insert(0, "I:/llm/sprint_85/modal_phase2")
import build_submission_v4 as v4
from evaluate_phase3_oof import (
    CKPT_DIR,
    HELD_PATH,
    OUT_DIR,
    QEMB_PATH,
    SPLIT_DIR,
    TRAIN_PATH,
    WEMM_PATH,
    _load_gauss_ns,
    capped_agglo,
    slack_sinkhorn,
)
from evaluate_v4_cpu_oof import sample_cluster_draws
from run_phase1_tracks import apply_typographic_invariants, cluster_center_scores, zscore_rows

BASE_NB = v4.BASE_NB
DS_DIR = v4.DS_DIR
PRISTINE_DEBERTA_BYTES = v4.PRISTINE_DEBERTA_BYTES
DEST_NB = OUT_DIR / "submissions/ntl_sprint85_v5_grandmaster_fixed.ipynb"
OUT_RESULTS = OUT_DIR / "results/v5_grandmaster_results.json"


SPRINT85_V5_POST_CODE = r'''%%writefile /kaggle/working/sprint85_v5_post.py
"""Sprint-85 v5 Post-V1 Fusion: V1=ON/OFF Safe Reconstruction + Scaled Gauss + Pristine DeBERTa + CPU Specialists."""
import gc
import glob
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.sparse import hstack as sp_hstack, vstack as sp_vstack
from scipy.special import log_softmax, logsumexp, softmax
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

LABELS = [
    "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
    "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
    "glm-5.3", "glm-5.3-flash", "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol",
    "gpt-5.6-terra", "gpt-6-astra", "kimi-k3", "qwen3.8-max",
]

PRISTINE_DEBERTA_BYTES = 873673253

FAMILIES = {
    "claude": ["claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5"],
    "gemini_flash": ["gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"],
    "openai": ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra"],
    "glm": ["glm-5.3", "glm-5.3-flash"],
    "kimi_qwen": ["kimi-k3", "qwen3.8-max"],
}

FEAT_NAMES = [
    "n_tok", "lp_mean", "lp_std", "lp_q10", "lp_q50", "lp_q90", "lp_min",
    "ent_mean", "ent_std", "z_mean", "z_std", "fdg_doc",
    "logrank_mean", "logrank_std", "top1_rate", "top5_rate", "top20_rate", "rank100_rate", "bpc",
    "lp_head24", "lp_tail24", "z_head24", "z_tail24",
    "lp_hi_ent", "z_hi_ent", "top1_hi_ent", "logrk_hi_ent", "lp_lo_ent", "z_lo_ent",
    "tr_r0_0", "tr_r0_1", "tr_r0_2", "tr_r0_3",
    "tr_r1_0", "tr_r1_1", "tr_r1_2", "tr_r1_3",
    "tr_r2_0", "tr_r2_1", "tr_r2_2", "tr_r2_3",
    "tr_r3_0", "tr_r3_1", "tr_r3_2", "tr_r3_3",
    "tr_e0_0", "tr_e0_1", "tr_e1_0", "tr_e1_1",
    "dlp_abs_mean", "dlp_std", "dent_abs_mean", "lp_autocorr_lag1",
    "menger_mean", "menger_std", "menger_q90", "z_menger_mean", "fft_hi_ratio",
]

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
PUNCT_ONLY_RX = re.compile(r"[A-Za-z0-9]+")
WORDS_RX = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?")
SENT_RX = re.compile(r"[.!?]+")
CONTR_RX = re.compile(r"\b\w+(?:'|’)(?:s|t|re|ve|ll|d|m)\b", re.I)
PUNCT_MARKERS = (
    ",", ".", ";", ":", "!", "?", "—", "–", "’", "‘", "“", "”",
    "'", '"', "(", ")", "[", "]", "%", "**", " — ", "  ", "...", "…", "--",
)
FUNC_WORDS_STY = (
    "the", "and", "but", "which", "however", "therefore", "moreover", "because",
    "perhaps", "might", "would", "could", "should", "also", "although", "overall",
    "finally", "indeed", "rather", "yet", "while", "whilst", "thus", "hence",
    "nonetheless", "nevertheless", "we", "you", "i", "it",
)


def log_softmax_np(z):
    z = np.asarray(z, dtype=np.float64)
    return z - logsumexp(z, axis=1, keepdims=True)


def safe_zscore_rows(a, floor_gap=20.0):
    """Sanitize -inf/NaN/extreme negative values, optional floor relative to row max, and standardize."""
    arr = np.asarray(a, dtype=np.float64).copy()
    for i in range(arr.shape[0]):
        row = arr[i]
        fin = np.isfinite(row)
        if not fin.all():
            fill = float(row[fin].min()) - 5.0 if fin.any() else 0.0
            row[~fin] = fill
        if floor_gap is not None:
            rmax = float(row.max())
            arr[i] = np.maximum(row, rmax - float(floor_gap))
        else:
            arr[i] = row
    return (arr - arr.mean(axis=1, keepdims=True)) / np.maximum(arr.std(axis=1, keepdims=True), 1e-6)


def zscore_rows(a):
    return safe_zscore_rows(a, floor_gap=None)


def entropy_of_lp(z):
    lp = log_softmax_np(z)
    return float(-(np.exp(lp) * lp).sum(1).mean())


def match_temperature(z, h_ref):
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


def reconstruct_exact_post_v1_lp(
    refined_lp, base_lp, _post, report, glm_protect_mask, base_glm_mask, sibling_adjusted, sibling_keep, labels, current_preds
):
    """Exact post-V1 log-prob matrix for BOTH V1=ON and V1=OFF, preserving base_lp margins on V1=OFF GLM rows."""
    Z = np.asarray(refined_lp, dtype=np.float64).copy()
    if isinstance(report, dict) and report.get("status") == "applied" and _post is not None:
        if sibling_adjusted is not None and sibling_keep is not None and np.any(sibling_keep):
            Z[sibling_keep] = sibling_adjusted[sibling_keep]
        prot = np.asarray(glm_protect_mask, dtype=bool)
        if prot.any():
            Z[prot] = _post[prot]
    else:
        b_glm = np.asarray(base_glm_mask, dtype=bool)
        if b_glm.any() and base_lp is not None:
            Z[b_glm] = np.asarray(base_lp, dtype=np.float64)[b_glm]

    Z -= logsumexp(Z, axis=1, keepdims=True)
    lbl2i = {str(l): i for i, l in enumerate(labels)}
    cur_idx = np.array([lbl2i[str(p)] for p in current_preds], dtype=np.int64)
    mism = np.where(Z.argmax(1) != cur_idx)[0]
    if len(mism):
        print(f"[sprint85_v5_post] tie-break adjusted {len(mism)} rows", flush=True)
        for r in mism:
            Z[r, cur_idx[r]] = float(Z[r].max()) + 1e-3
        Z -= logsumexp(Z, axis=1, keepdims=True)
    assert np.array_equal(np.asarray(labels)[Z.argmax(1)], np.asarray(current_preds))
    return Z


def capped_agglo_fast(S, cap=18, thr=0.70):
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


def infer_clusters(emb_path="/kaggle/temp/qgroups/group_emb.npy", n_rows=0, thr=0.70):
    if emb_path and os.path.isfile(emb_path):
        E = np.load(emb_path).astype(np.float32)
        if E.shape[0] == n_rows and np.isfinite(E).all():
            E /= np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-9)
            return capped_agglo_fast(E @ E.T, cap=18, thr=thr)
    return np.arange(n_rows, dtype=np.int32)


def extract_stylometry(texts):
    rows = []
    for raw in texts:
        s = raw if isinstance(raw, str) else str(raw)
        tokens = WORDS_RX.findall(s)
        nw = max(1, len(tokens))
        nc = max(1, len(s))
        lower = [w.lower() for w in tokens]
        w_lens = np.array([len(w) for w in tokens] or [0], dtype=np.float64)
        sents = [seg.strip() for seg in SENT_RX.split(s) if seg.strip()]
        s_lens = np.array([len(WORDS_RX.findall(seg)) for seg in sents] or [nw], dtype=np.float64)
        head5, tail5 = " ".join(tokens[:5]), " ".join(tokens[-5:])
        head_s, tail_s = s[:40], s[-40:]
        shape = [
            np.log1p(len(tokens)), np.log1p(len(s)), nc / nw, len(set(lower)) / nw,
            w_lens.mean(), w_lens.std(), float(np.percentile(w_lens, 90)),
            len(sents), s_lens.mean(), s_lens.std(), s_lens.min(), s_lens.max(),
            sum(c.isupper() for c in s) / nc, sum(c.isdigit() for c in s) / nc,
            sum(ord(c) > 127 for c in s) / nc, sum(c.isspace() for c in s) / nc,
            len(CONTR_RX.findall(s)) / nw,
            sum(1 for w in tokens if len(w) >= 10) / nw,
            sum(1 for w in tokens if len(w) <= 3) / nw,
            float("," in head_s), float(":" in head_s or "—" in head_s),
            float(any(c in tail_s for c in ("—", ";", "”", "’"))),
            float(head5.lower().startswith(("in ", "the ", "a ", "to ", "when ", "at "))),
            float(len(tail5) > 0 and tail5[-1].isalpha()),
        ]
        punct_rates = [s.count(m) / nw for m in PUNCT_MARKERS]
        func_rates = [lower.count(w) / nw for w in FUNC_WORDS_STY]
        rows.append(np.r_[shape, punct_rates, func_rates])
    return np.nan_to_num(np.asarray(rows, dtype=np.float32), copy=True, nan=0.0, posinf=0.0, neginf=0.0)


def fit_track_s_v2(tr_texts, tr_y, ext_texts, ext_y, te_texts):
    def _shape(t):
        return WORD_SHAPE_RX.sub(lambda m: "X" if m[0].isupper() else "x", t)

    def _func(t):
        return " ".join(w.lower() if (w.lower() in FW_SET or not w.isalnum()) else "CONTENT" for w in TOKEN_ALL_RX.findall(t))

    fit_t = tr_texts + ext_texts
    vc = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), lowercase=False, sublinear_tf=True, min_df=3, max_features=80000, dtype=np.float32).fit(fit_t)
    vw = TfidfVectorizer(analyzer="word", token_pattern=r"(?u)\b\w+\b|[^\w\s]", ngram_range=(1, 3), lowercase=False, sublinear_tf=True, min_df=2, max_features=70000, dtype=np.float32).fit(fit_t)
    vs = TfidfVectorizer(analyzer="char", ngram_range=(2, 6), lowercase=False, sublinear_tf=True, min_df=2, max_features=35000, dtype=np.float32).fit([_shape(t) for t in fit_t])
    vf = TfidfVectorizer(analyzer="word", token_pattern=r"(?u)\b\w+\b|[^\w\s]", ngram_range=(1, 3), lowercase=False, sublinear_tf=True, min_df=2, max_features=30000, dtype=np.float32).fit([_func(t) for t in fit_t])
    X_fit = sp_hstack([vc.transform(fit_t), vw.transform(fit_t) * 0.7, vs.transform([_shape(t) for t in fit_t]) * 0.5, vf.transform([_func(t) for t in fit_t]) * 0.5], format="csr")
    X_te = sp_hstack([vc.transform(te_texts), vw.transform(te_texts) * 0.7, vs.transform([_shape(t) for t in te_texts]) * 0.5, vf.transform([_func(t) for t in te_texts]) * 0.5], format="csr")
    y_fit = np.concatenate([tr_y, ext_y]) if len(ext_y) else tr_y
    sw = np.ones(len(y_fit), dtype=np.float32)
    sw[:len(tr_y)] = 3.0
    clf = LinearSVC(C=0.5, class_weight="balanced", max_iter=4000, random_state=42).fit(X_fit, y_fit, sample_weight=sw)
    return log_softmax_np(clf.decision_function(X_te))


def mmd_views_test(tr_texts, tr_y, ext_texts, ext_y, te_texts, n_classes=18):
    ref_t = tr_texts + ext_texts
    n_off = len(tr_texts)
    tr_shape = [WORD_SHAPE_RX.sub(lambda m: "X" if m[0].isupper() else "x", t) for t in ref_t]
    te_shape = [WORD_SHAPE_RX.sub(lambda m: "X" if m[0].isupper() else "x", t) for t in te_texts]
    tr_punct = [PUNCT_ONLY_RX.sub("W", t) for t in ref_t]
    te_punct = [PUNCT_ONLY_RX.sub("W", t) for t in te_texts]
    specs = [
        (TfidfVectorizer(analyzer="char", ngram_range=(2, 6), lowercase=False, sublinear_tf=True, min_df=3, max_features=90000, norm="l2", dtype=np.float32), ref_t, te_texts),
        (TfidfVectorizer(analyzer="word", token_pattern=r"(?u)\b\w+\b|[^\w\s]", ngram_range=(1, 3), lowercase=False, sublinear_tf=True, min_df=2, max_features=70000, norm="l2", dtype=np.float32), ref_t, te_texts),
        (TfidfVectorizer(analyzer="char", ngram_range=(2, 6), lowercase=False, sublinear_tf=True, min_df=3, max_features=45000, norm="l2", dtype=np.float32), tr_shape, te_shape),
        (TfidfVectorizer(analyzer="char", ngram_range=(1, 5), lowercase=False, sublinear_tf=True, min_df=3, max_features=35000, norm="l2", dtype=np.float32), tr_punct, te_punct),
    ]
    mmd_4 = np.zeros((len(te_texts), n_classes, 4), dtype=np.float64)
    for v_i, (vec, f_t, t_t) in enumerate(specs):
        X_ref_v = vec.fit_transform(f_t)
        X_tr_v, X_ex_v = X_ref_v[:n_off], X_ref_v[n_off:]
        X_te_v = vec.transform(t_t)
        for c in range(n_classes):
            idx_tr = np.where(tr_y == c)[0]
            idx_ex = np.where(ext_y == c)[0]
            w_tot = 3.0 * len(idx_tr) + 1.0 * len(idx_ex)
            mu = (3.0 * np.asarray(X_tr_v[idx_tr].sum(0)).ravel() + (np.asarray(X_ex_v[idx_ex].sum(0)).ravel() if len(idx_ex) else 0.0)) / max(w_tot, 1.0)
            sim = X_te_v.dot(mu)
            mmd_4[:, c, v_i] = 2.0 * np.asarray(sim).ravel() - float(np.dot(mu, mu))
    mmd_lp = np.zeros((len(te_texts), n_classes), dtype=np.float64)
    for v_i in range(4):
        mmd_lp += 0.25 * safe_zscore_rows(mmd_4[:, :, v_i], floor_gap=None)
    return mmd_lp


def run_cpu_family_specialists(tr_texts, tr_y, ext_texts, ext_y, te_texts, labels):
    lbl2i = {l: i for i, l in enumerate(labels)}
    fit_all = tr_texts + ext_texts
    vc = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=False, sublinear_tf=True, min_df=3, max_features=25000, dtype=np.float32).fit(fit_all)
    vw = TfidfVectorizer(ngram_range=(1, 2), lowercase=False, sublinear_tf=True, min_df=2, max_features=20000, dtype=np.float32).fit(fit_all)
    vh = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), lowercase=False, sublinear_tf=True, min_df=3, max_features=12000, dtype=np.float32).fit([t[:240] for t in fit_all])
    vt = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), lowercase=False, sublinear_tf=True, min_df=3, max_features=12000, dtype=np.float32).fit([t[-240:] for t in fit_all])
    X_fit_all = sp_hstack([vc.transform(fit_all), vw.transform(fit_all), vh.transform([t[:240] for t in fit_all]) * 0.7, vt.transform([t[-240:] for t in fit_all]) * 0.7], format="csr")
    X_te = sp_hstack([vc.transform(te_texts), vw.transform(te_texts), vh.transform([t[:240] for t in te_texts]) * 0.7, vt.transform([t[-240:] for t in te_texts]) * 0.7], format="csr")
    X_tr_all, X_ex_all = X_fit_all[:len(tr_texts)], X_fit_all[len(tr_texts):]

    cols = []
    for fname, mems in FAMILIES.items():
        m_idx = [lbl2i[m] for m in mems]
        tr_rows = np.where(np.isin(tr_y, m_idx))[0]
        ex_rows = np.where(np.isin(ext_y, m_idx))[0]
        y_loc_tr = np.array([m_idx.index(int(v)) for v in tr_y[tr_rows]], dtype=np.int64)
        y_loc_ex = np.array([m_idx.index(int(v)) for v in ext_y[ex_rows]], dtype=np.int64)
        X_fit = sp_vstack([X_tr_all[tr_rows], X_ex_all[ex_rows]], format="csr")
        yf = np.concatenate([y_loc_tr, y_loc_ex])
        sw = np.ones(len(yf), dtype=np.float32)
        sw[:len(y_loc_tr)] = 3.5
        clf = LinearSVC(C=0.35, tol=1e-3, class_weight="balanced", random_state=42).fit(X_fit, yf, sample_weight=sw)
        dec = clf.decision_function(X_te)
        if dec.ndim == 1:
            dec = np.column_stack([-dec, dec])
        cols.append(dec.astype(np.float32))
    return np.hstack(cols).astype(np.float32)


def verify_pristine_deberta_dir(deb_dir):
    if not deb_dir:
        raise AssertionError("Pristine DeBERTa directory missing")
    wpath = Path(deb_dir) / "pytorch_model.bin"
    if not wpath.is_file():
        raise AssertionError(f"Missing pristine pytorch_model.bin in {deb_dir}")
    sz = wpath.stat().st_size
    if sz != PRISTINE_DEBERTA_BYTES:
        raise AssertionError(f"DeBERTa base weight mismatch: got {sz} bytes, expected {PRISTINE_DEBERTA_BYTES}")
    return str(deb_dir)


def _apply_lora(mods_dict, sd, scale):
    deltas = []
    n_lora = 0
    for k, A in sd.items():
        if ".lora_A." not in k:
            continue
        n_lora += 1
        raw = k.replace("base_model.model.", "", 1).split(".lora_A.")[0]
        cands = [raw, raw[6:] if raw.startswith("model.") else "model." + raw]
        mname = next((c for c in cands if c in mods_dict), None)
        assert mname is not None, f"Could not resolve LoRA module {raw}"
        B = sd[k.replace(".lora_A.", ".lora_B.")]
        W = mods_dict[mname].weight
        W.data += ((B.to(W.device, torch.float32) @ A.to(W.device, torch.float32)) * scale).to(W.dtype)
        deltas.append((W, B, A))
    assert len(deltas) == n_lora and n_lora > 0
    return deltas


@torch.no_grad()
def _remove_lora(deltas, scale):
    for W, B, A in deltas:
        W.data -= ((B.to(W.device, torch.float32) @ A.to(W.device, torch.float32)) * scale).to(W.dtype)


def _load_linear(sd, prefix, device="cpu"):
    w, b = sd[f"{prefix}.weight"].float().to(device), sd[f"{prefix}.bias"].float().to(device)
    lin = nn.Linear(w.shape[1], w.shape[0]).to(device)
    with torch.no_grad():
        lin.weight.copy_(w); lin.bias.copy_(b)
    return lin.eval().requires_grad_(False)


def _load_norm(sd, prefix, device="cpu"):
    w, b = sd[f"{prefix}.weight"].float().to(device), sd[f"{prefix}.bias"].float().to(device)
    nm = nn.LayerNorm(w.shape[0]).to(device)
    with torch.no_grad():
        nm.weight.copy_(w); nm.bias.copy_(b)
    return nm.eval().requires_grad_(False)


def _load_proj(sd, device="cpu"):
    w0, b0 = sd["proj.0.weight"].float(), sd["proj.0.bias"].float()
    w1, b1 = sd["proj.1.weight"].float(), sd["proj.1.bias"].float()
    l0 = nn.Linear(w0.shape[1], w0.shape[0])
    n1 = nn.LayerNorm(w1.shape[0])
    with torch.no_grad():
        l0.weight.copy_(w0); l0.bias.copy_(b0)
        n1.weight.copy_(w1); n1.bias.copy_(b1)
    return nn.Sequential(l0, n1, nn.GELU()).to(device).eval().requires_grad_(False)


def _load_pristine_deberta_cpu_state(base_dir):
    from transformers import AutoConfig

    verify_pristine_deberta_dir(base_dir)
    cfg = AutoConfig.from_pretrained(base_dir, local_files_only=True)
    wpath = Path(base_dir) / "pytorch_model.bin"
    try:
        sd = torch.load(wpath, map_location="cpu", weights_only=True)
    except TypeError:
        sd = torch.load(wpath, map_location="cpu")
    return cfg, sd


def _instantiate_deberta_replicas(base_dir, max_gpus=2):
    from transformers import AutoModel

    cfg, sd = _load_pristine_deberta_cpu_state(base_dir)
    clean_sd = {k[len("deberta."):]: v for k, v in sd.items() if k.startswith("deberta.")}
    if not clean_sd:
        clean_sd = dict(sd)
    if torch.cuda.is_available():
        n_gpus = min(int(max_gpus), int(torch.cuda.device_count()))
        devs = [torch.device(f"cuda:{i}") for i in range(max(1, n_gpus))]
    else:
        devs = [torch.device("cpu")]
    replicas = []
    for dev in devs:
        dtype = torch.float16 if dev.type == "cuda" else torch.float32
        try:
            m = AutoModel.from_config(cfg)
            missing, _ = m.load_state_dict(clean_sd, strict=False)
            assert len(missing) == 0, f"Missing DeBERTa weights: {missing[:5]}"
            m = m.to(device=dev, dtype=dtype).eval().requires_grad_(False)
            replicas.append((m, dict(m.named_modules()), dev, dtype))
        except Exception as e:
            if not replicas:
                raise
            print(f"[sprint85_v5_post] DeBERTa replica on {dev} skipped ({e!r:.80}); using {len(replicas)} GPU(s)", flush=True)
            break
    del sd, clean_sd
    gc.collect()
    return replicas


def _cleanup_deberta_replicas(replicas):
    for m, mods, dev, _ in replicas:
        del mods, m
    replicas.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _run_chunks_on_replicas(chunks, worker_fn, replicas, deadline=None, allow_stop=False):
    if not chunks:
        return [], False
    if len(replicas) == 1:
        out = []
        with torch.no_grad():
            for idx, ch in enumerate(chunks):
                if allow_stop and deadline is not None and time.time() > deadline - 120:
                    return out, True
                out.append((idx, worker_fn(0, ch)))
        return out, False

    lock = threading.Lock()
    stop_ev = threading.Event()
    cursor = [0]
    results = []

    def _worker(rep_idx):
        local_res = []
        with torch.no_grad():
            while not stop_ev.is_set():
                if allow_stop and deadline is not None and time.time() > deadline - 120:
                    stop_ev.set()
                    break
                with lock:
                    if cursor[0] >= len(chunks):
                        break
                    idx = cursor[0]
                    cursor[0] += 1
                local_res.append((idx, worker_fn(rep_idx, chunks[idx])))
        with lock:
            results.extend(local_res)

    with ThreadPoolExecutor(max_workers=len(replicas)) as ex:
        futs = [ex.submit(_worker, r_i) for r_i in range(len(replicas))]
        for fut in futs:
            fut.result()
    return results, stop_ev.is_set()


def score_deberta_multires(base_dir, ckpt_dir, texts, labels, clusters=None, fold_list=None, batch_size=32, deadline=None):
    from safetensors.torch import load_file
    from transformers import AutoTokenizer

    fold_list = list(range(5)) if fold_list is None else list(fold_list)
    tok = AutoTokenizer.from_pretrained(base_dir, local_files_only=True)
    enc = tok(list(texts), truncation=True, max_length=384)["input_ids"]
    order = np.argsort([len(x) for x in enc], kind="stable")
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    chunks = [order[s:s + batch_size] for s in range(0, len(order), batch_size)]
    cl_map = {}
    if clusters is not None:
        for idx, cid in enumerate(clusters):
            cl_map.setdefault(int(cid), []).append(idx)

    replicas = _instantiate_deberta_replicas(base_dir, max_gpus=2)
    hid_dim = replicas[0][0].config.hidden_size * 2
    p_sum = np.zeros((len(texts), len(labels)), dtype=np.float64)
    c_sum = np.zeros((len(texts), len(labels)), dtype=np.float64)
    done_folds = 0
    last_fold_s = 0.0
    try:
        with torch.no_grad():
            for f_pos, f in enumerate(fold_list):
                if f_pos > 0 and deadline is not None and (time.time() + last_fold_s * 1.2) > (deadline - 150):
                    print(f"[sprint85_v5_post] deb_multires deadline guard stopped before fold {f} (done={done_folds})", flush=True)
                    break
                ft0 = time.time()
                fdir = Path(ckpt_dir) / f"fold{f}"
                perm = [json.loads((fdir / "meta.json").read_text())["labels"].index(l) for l in labels]
                sd = load_file(str(fdir / "adapter_and_heads.safetensors"))
                rep_state = []
                for base, mods, dev, dtype in replicas:
                    deltas = _apply_lora(mods, sd, scale=2.0)
                    norm = _load_norm(sd, "norm", dev)
                    rep_state.append((base, dev, dtype, deltas, norm))
                h_p = _load_linear(sd, "head_plain", replicas[0][2])
                h_c = _load_linear(sd, "head_cent", replicas[0][2])

                def _eval_batch(rep_idx, b):
                    base, dev, dtype, _, norm = rep_state[rep_idx]
                    def _run_sub(sub_b):
                        w = max(len(enc[j]) for j in sub_b)
                        ii = torch.full((len(sub_b), w), pad_id, dtype=torch.long, device=dev)
                        am = torch.zeros((len(sub_b), w), dtype=torch.long, device=dev)
                        for r, j in enumerate(sub_b):
                            ii[r, :len(enc[j])] = torch.tensor(enc[j], dtype=torch.long, device=dev)
                            am[r, :len(enc[j])] = 1
                        out = base(input_ids=ii, attention_mask=am).last_hidden_state.float()
                        if not torch.isfinite(out).all():
                            base.to(torch.bfloat16)
                            out = base(input_ids=ii, attention_mask=am).last_hidden_state.float()
                            base.to(dtype)
                        m = am.unsqueeze(-1).float()
                        return norm(torch.cat([(out * m).sum(1) / m.sum(1).clamp(min=1.0), out.masked_fill(m == 0, -1e4).max(1).values], dim=-1)).detach().cpu().numpy()
                    try:
                        return b, _run_sub(b)
                    except torch.cuda.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        if len(b) <= 1:
                            raise
                        h = len(b) // 2
                        _, f1 = _eval_batch(rep_idx, b[:h])
                        _, f2 = _eval_batch(rep_idx, b[h:])
                        return b, np.vstack([f1, f2])

                try:
                    res, aborted = _run_chunks_on_replicas(chunks, _eval_batch, replicas, deadline=deadline, allow_stop=(f_pos > 0))
                    if aborted:
                        print(f"[sprint85_v5_post] deb_multires aborted cleanly mid-fold {f} at deadline (done={done_folds})", flush=True)
                        break
                    feats = np.zeros((len(texts), hid_dim), dtype=np.float32)
                    for _, (b, arr) in res:
                        feats[b] = arr
                    d0 = replicas[0][2]
                    p_sum += log_softmax_np(h_p(torch.tensor(feats, device=d0)).detach().cpu().numpy()[:, perm])
                    if clusters is not None:
                        feats_c = feats.copy()
                        for pos in cl_map.values():
                            if len(pos) >= 2:
                                feats_c[pos] -= feats_c[pos].mean(0, keepdims=True)
                        c_sum += log_softmax_np(h_c(torch.tensor(feats_c, device=d0)).detach().cpu().numpy()[:, perm])
                    done_folds += 1
                    last_fold_s = time.time() - ft0
                finally:
                    for _, _, _, deltas, _ in rep_state:
                        _remove_lora(deltas, scale=2.0)
    finally:
        _cleanup_deberta_replicas(replicas)
    if done_folds == 0:
        return None, None
    nf = float(done_folds)
    return p_sum / nf, (c_sum / nf if clusters is not None else None)


def score_deberta_pairwise(base_dir, ckpt_dir, texts, labels, clusters, fold_list=None, max_partners=6, batch_size=16, deadline=None):
    from safetensors.torch import load_file
    from transformers import AutoTokenizer

    fold_list = list(range(5)) if fold_list is None else list(fold_list)
    tok = AutoTokenizer.from_pretrained(base_dir, local_files_only=True)
    cls_id = tok.cls_token_id if tok.cls_token_id is not None else 1
    sep_id = tok.sep_token_id if tok.sep_token_id is not None else 2
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    raw_ids = tok(list(texts), truncation=True, max_length=1536, add_special_tokens=False)["input_ids"]
    ids_clip = [(s if len(s) <= 192 else s[:128] + s[-64:]) for s in raw_ids]

    cl_map = {}
    for idx, cid in enumerate(clusters):
        cl_map.setdefault(int(cid), []).append(idx)
    pairs, singletons = [], []
    for items in cl_map.values():
        k = len(items)
        if k < 2:
            singletons.append(items[0])
        elif k <= max_partners + 1:
            for a_i in range(k):
                for b_i in range(a_i + 1, k):
                    pairs.append((items[a_i], items[b_i]))
        else:
            seen_cl = set()
            for pos_a in range(k):
                u = items[pos_a]
                for st in [1, 2, 3, 5, 7, 9, 11][:max_partners]:
                    v = items[(pos_a + st) % k]
                    if u != v:
                        key = (u, v) if u < v else (v, u)
                        if key not in seen_cl:
                            seen_cl.add(key); pairs.append(key)

    pair_chunks = [(False, pairs[s:s + batch_size]) for s in range(0, len(pairs), batch_size)]
    sing_chunks = [(True, singletons[s:s + batch_size]) for s in range(0, len(singletons), batch_size)]
    all_chunks = pair_chunks + sing_chunks

    replicas = _instantiate_deberta_replicas(base_dir, max_gpus=2)
    p_sum = np.zeros((len(texts), len(labels)), dtype=np.float64)
    done_folds = 0
    last_fold_s = 0.0
    try:
        with torch.no_grad():
            for f_pos, f in enumerate(fold_list):
                if f_pos > 0 and deadline is not None and (time.time() + last_fold_s * 1.2) > (deadline - 150):
                    print(f"[sprint85_v5_post] pair_sib deadline guard stopped before fold {f} (done={done_folds})", flush=True)
                    break
                ft0 = time.time()
                fdir = Path(ckpt_dir) / f"fold{f}"
                perm = [json.loads((fdir / "meta.json").read_text())["labels"].index(l) for l in labels]
                sd = load_file(str(fdir / "adapter_and_heads.safetensors"))
                rep_state = []
                for base, mods, dev, dtype in replicas:
                    deltas = _apply_lora(mods, sd, scale=2.0)
                    norm = _load_norm(sd, "norm", dev)
                    h_self, h_diff = _load_linear(sd, "head_self", dev), _load_linear(sd, "head_diff", dev)
                    rep_state.append((base, dev, dtype, deltas, norm, h_self, h_diff))

                def _run_pair_batch(base, dev, dtype, uv_list):
                    seqs, tts = [], []
                    for u, v in uv_list:
                        a, b = ids_clip[u], ids_clip[v]
                        seqs.append([cls_id] + a + [sep_id] + b + [sep_id])
                        tts.append([0] * (len(a) + 2) + [1] * (len(b) + 1))
                    for u, v in uv_list:
                        a, b = ids_clip[v], ids_clip[u]
                        seqs.append([cls_id] + a + [sep_id] + b + [sep_id])
                        tts.append([0] * (len(a) + 2) + [1] * (len(b) + 1))
                    mw = max(len(s) for s in seqs)
                    ii = torch.full((len(seqs), mw), pad_id, dtype=torch.long, device=dev)
                    am = torch.zeros((len(seqs), mw), dtype=torch.long, device=dev)
                    tt = torch.zeros((len(seqs), mw), dtype=torch.long, device=dev)
                    for r, (s, t) in enumerate(zip(seqs, tts)):
                        ii[r, :len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
                        am[r, :len(s)] = 1
                        tt[r, :len(t)] = torch.tensor(t, dtype=torch.long, device=dev)
                    out = base(input_ids=ii, attention_mask=am, token_type_ids=tt).last_hidden_state.float()
                    if not torch.isfinite(out).all():
                        base.to(torch.bfloat16)
                        out = base(input_ids=ii, attention_mask=am, token_type_ids=tt).last_hidden_state.float()
                        base.to(dtype)
                    m = am.unsqueeze(-1).float()
                    return torch.cat([(out * m).sum(1) / m.sum(1).clamp(min=1.0), out.masked_fill(m == 0, -1e4).max(1).values], dim=-1)

                def _eval_chunk(rep_idx, item):
                    is_sing, batch_items = item
                    base, dev, dtype, _, norm, h_self, h_diff = rep_state[rep_idx]
                    def _run_sub(sub_it):
                        if is_sing:
                            feats = norm(_run_pair_batch(base, dev, dtype, [(u, u) for u in sub_it]))[:len(sub_it)]
                            lu = h_self(feats).detach().cpu().numpy()
                            return [(u, lu[k_i]) for k_i, u in enumerate(sub_it)]
                        feats = norm(_run_pair_batch(base, dev, dtype, sub_it))
                        bl = len(sub_it)
                        f_ij, f_ji = feats[:bl], feats[bl:]
                        d_ij = h_diff(f_ij - f_ji)
                        lu = (h_self(f_ij) + 0.5 * d_ij).detach().cpu().numpy()
                        lv = (h_self(f_ji) - 0.5 * d_ij).detach().cpu().numpy()
                        out_rows = []
                        for k_i, (u, v) in enumerate(sub_it):
                            out_rows.append((u, lu[k_i]))
                            out_rows.append((v, lv[k_i]))
                        return out_rows
                    try:
                        return _run_sub(batch_items)
                    except torch.cuda.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        if len(batch_items) <= 1:
                            raise
                        h = len(batch_items) // 2
                        return _eval_chunk(rep_idx, (is_sing, batch_items[:h])) + _eval_chunk(rep_idx, (is_sing, batch_items[h:]))

                try:
                    res, aborted = _run_chunks_on_replicas(all_chunks, _eval_chunk, replicas, deadline=deadline, allow_stop=(f_pos > 0))
                    if aborted:
                        print(f"[sprint85_v5_post] pair_sib aborted cleanly mid-fold {f} at deadline (done={done_folds})", flush=True)
                        break
                    f_acc = np.zeros((len(texts), len(labels)), dtype=np.float64)
                    f_cnt = np.zeros(len(texts), dtype=np.int32)
                    for _, rows in res:
                        for row_idx, vec in rows:
                            f_acc[row_idx] += vec
                            f_cnt[row_idx] += 1
                    p_sum += log_softmax_np((f_acc / np.maximum(f_cnt[:, None], 1))[:, perm])
                    done_folds += 1
                    last_fold_s = time.time() - ft0
                finally:
                    for _, _, _, deltas, _, _, _ in rep_state:
                        _remove_lora(deltas, scale=2.0)
    finally:
        _cleanup_deberta_replicas(replicas)
    if done_folds == 0:
        return None
    return p_sum / float(done_folds)


@torch.no_grad()
def extract_model_trace_features(model, tokenizer, texts, prefix_name, batch_size=6, max_length=384, chunk_tokens=64):
    first_dev = next(model.parameters()).device
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    bos = tokenizer.bos_token_id
    enc_ids, n_chars_list = [], []
    for raw in texts:
        s = raw if isinstance(raw, str) else str(raw)
        n_chars_list.append(len(s))
        ids = tokenizer(s, truncation=True, max_length=max_length - (1 if bos is not None else 0), add_special_tokens=False)["input_ids"]
        if bos is not None:
            ids = [bos] + ids
        elif len(ids) < 4 and tokenizer.eos_token_id is not None:
            ids = [tokenizer.eos_token_id] + ids
        enc_ids.append(ids)
    order = np.argsort([len(x) for x in enc_ids], kind="stable")
    out = np.zeros((len(texts), len(FEAT_NAMES)), dtype=np.float32)

    for s_idx in range(0, len(order), batch_size):
        b_idx = order[s_idx:s_idx + batch_size]
        max_w = max(len(enc_ids[j]) for j in b_idx)
        bs = len(b_idx)
        input_ids = torch.full((bs, max_w), tokenizer.pad_token_id, dtype=torch.long, device=first_dev)
        att_mask = torch.zeros((bs, max_w), dtype=torch.long, device=first_dev)
        for r, j in enumerate(b_idx):
            seq = enc_ids[j]
            input_ids[r, :len(seq)] = torch.tensor(seq, dtype=torch.long, device=first_dev)
            att_mask[r, :len(seq)] = 1
        logits = model(input_ids=input_ids, attention_mask=att_mask, use_cache=False).logits
        out_dev = logits.device
        shift_logits, targets, valid_mask = logits[:, :-1, :], input_ids[:, 1:].to(out_dev), att_mask[:, 1:].to(out_dev)
        T = shift_logits.shape[1]
        lp_b = torch.zeros((bs, T), dtype=torch.float32, device=out_dev)
        ent_b = torch.zeros((bs, T), dtype=torch.float32, device=out_dev)
        mu_b = torch.zeros((bs, T), dtype=torch.float32, device=out_dev)
        var_b = torch.zeros((bs, T), dtype=torch.float32, device=out_dev)
        rk_b = torch.zeros((bs, T), dtype=torch.int32, device=out_dev)
        for t0 in range(0, T, chunk_tokens):
            t1 = min(T, t0 + chunk_tokens)
            lg = shift_logits[:, t0:t1, :].float()
            logp = torch.log_softmax(lg, dim=-1)
            probs = torch.exp(logp)
            tgt = targets[:, t0:t1].unsqueeze(-1)
            tgt_lp = logp.gather(-1, tgt).squeeze(-1)
            mu_tok = (probs * logp).sum(dim=-1)
            e_lp2 = (probs * (logp * logp)).sum(dim=-1)
            lp_b[:, t0:t1], ent_b[:, t0:t1], mu_b[:, t0:t1] = tgt_lp, -mu_tok, mu_tok
            var_b[:, t0:t1] = torch.clamp(e_lp2 - mu_tok * mu_tok, min=1e-6)
            rk_b[:, t0:t1] = (logp > tgt_lp.unsqueeze(-1)).sum(dim=-1, dtype=torch.int32)
        lp_np = np.nan_to_num(lp_b.cpu().numpy(), copy=True, nan=-10.0, posinf=0.0, neginf=-20.0)
        ent_np = np.nan_to_num(ent_b.cpu().numpy(), copy=True, nan=2.0, posinf=10.0, neginf=0.0)
        mu_np = np.nan_to_num(mu_b.cpu().numpy(), copy=True, nan=-3.0, posinf=0.0, neginf=-20.0)
        var_np = np.nan_to_num(var_b.cpu().numpy(), copy=True, nan=1.0, posinf=10.0, neginf=1e-6)
        rk_np, vm_np = rk_b.cpu().numpy(), valid_mask.cpu().numpy().astype(bool)
        for r, j in enumerate(b_idx):
            m = vm_np[r]
            lp, ent, mu, var, rk = lp_np[r, m], ent_np[r, m], mu_np[r, m], var_np[r, m], rk_np[r, m]
            n = len(lp)
            if n < 3:
                continue
            z_tok = (lp - mu) / np.sqrt(np.maximum(var, 1e-6))
            logrk = np.log1p(rk.astype(np.float64))
            hi = ent >= float(np.quantile(ent, 0.70))
            lo = ent <= float(np.quantile(ent, 0.30))
            if not hi.any(): hi = np.ones(n, dtype=bool)
            if not lo.any(): lo = np.ones(n, dtype=bool)
            rb = np.where(rk == 0, 0, np.where(rk < 5, 1, np.where(rk < 25, 2, 3)))
            tr_r = np.full((4, 4), 0.5, dtype=np.float64); np.add.at(tr_r, (rb[:-1], rb[1:]), 1.0); tr_r /= tr_r.sum(1, keepdims=True)
            eb = (ent >= np.median(ent)).astype(np.int64)
            tr_e = np.full((2, 2), 0.5, dtype=np.float64); np.add.at(tr_e, (eb[:-1], eb[1:]), 1.0); tr_e /= tr_e.sum(1, keepdims=True)
            dlp, dent = np.diff(lp), np.diff(ent)
            lp0, lp1 = lp[:-1] - lp[:-1].mean(), lp[1:] - lp[1:].mean()
            den = float(np.sqrt((lp0 * lp0).sum() * (lp1 * lp1).sum()))
            ac = float((lp0 * lp1).sum() / den) if den > 1e-12 else 0.0
            d1, d2, d12 = lp[1:-1] - lp[:-2], lp[2:] - lp[1:-1], lp[2:] - lp[:-2]
            mk = 2.0 * np.abs(d2 - d1) / (np.sqrt((1 + d1*d1) * (1 + d2*d2) * (4 + d12*d12)) + 1e-12)
            z1, z2, z12 = z_tok[1:-1] - z_tok[:-2], z_tok[2:] - z_tok[1:-1], z_tok[2:] - z_tok[:-2]
            zmk = 2.0 * np.abs(z2 - z1) / (np.sqrt((1 + z1*z1) * (1 + z2*z2) * (4 + z12*z12)) + 1e-12)
            fft_p = np.abs(np.fft.rfft(lp - lp.mean())) ** 2
            tot_p = float(fft_p.sum())
            fft_hi = float(fft_p[np.fft.rfftfreq(n, d=1.0) > 0.25].sum() / tot_p) if tot_p > 1e-12 and len(fft_p) > 2 else 0.0
            k_s = min(24, n)
            out[j] = np.nan_to_num(np.asarray([
                float(n), float(lp.mean()), float(lp.std()), float(np.quantile(lp, 0.10)), float(np.quantile(lp, 0.50)), float(np.quantile(lp, 0.90)), float(lp.min()),
                float(ent.mean()), float(ent.std()), float(z_tok.mean()), float(z_tok.std()), float((lp.sum() - mu.sum()) / np.sqrt(max(float(var.sum()), 1e-6))),
                float(logrk.mean()), float(logrk.std()), float((rk == 0).mean()), float((rk < 5).mean()), float((rk < 20).mean()), float((rk >= 100).mean()),
                float(-lp.sum() / (max(1, n_chars_list[j]) * np.log(2.0))),
                float(lp[:k_s].mean()), float(lp[-k_s:].mean()), float(z_tok[:k_s].mean()), float(z_tok[-k_s:].mean()),
                float(lp[hi].mean()), float(z_tok[hi].mean()), float((rk[hi] == 0).mean()), float(logrk[hi].mean()), float(lp[lo].mean()), float(z_tok[lo].mean()),
            ] + tr_r.ravel().tolist() + tr_e.ravel().tolist() + [
                float(np.abs(dlp).mean()), float(dlp.std()), float(np.abs(dent).mean()), ac,
                float(mk.mean()), float(mk.std()), float(np.quantile(mk, 0.90)), float(zmk.mean()), fft_hi,
            ], dtype=np.float32), copy=True, nan=0.0, posinf=0.0, neginf=0.0)
    return pd.DataFrame(out, columns=[f"{prefix_name}:{c}" for c in FEAT_NAMES])


def build_cross_model_ratios(dfs_by_prefix):
    prefixes = sorted(dfs_by_prefix.keys())
    ratio_cols = {}
    diff_metrics = ["lp_mean", "fdg_doc", "z_hi_ent", "logrank_mean", "menger_mean", "top1_rate", "ent_mean", "lp_tail24"]
    for i in range(len(prefixes)):
        for j in range(i + 1, len(prefixes)):
            p1, p2 = prefixes[i], prefixes[j]
            df1, df2 = dfs_by_prefix[p1], dfs_by_prefix[p2]
            for m in diff_metrics:
                ratio_cols[f"diff_{p1}_vs_{p2}:{m}"] = (df1[f"{p1}:{m}"].values - df2[f"{p2}:{m}"].values).astype(np.float32)
    return pd.DataFrame(ratio_cols)


def score_llm_and_optional_lora(base_dir, prefix_name, texts, labels, clusters=None, ckpt_dir=None, arch_mode=None, do_trace=True, deadline=None):
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    gpus = torch.cuda.device_count()
    max_mem = {i: f"{max(4, int(torch.cuda.get_device_properties(i).total_memory * 0.86 / 2 ** 30))}GiB" for i in range(gpus)}
    tok = AutoTokenizer.from_pretrained(base_dir, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    try:
        causal = AutoModelForCausalLM.from_pretrained(base_dir, dtype=torch.float16, device_map="auto", max_memory=max_mem, local_files_only=True).eval()
    except TypeError:
        causal = AutoModelForCausalLM.from_pretrained(base_dir, torch_dtype=torch.float16, device_map="auto", max_memory=max_mem, local_files_only=True).eval()
    trace_df = extract_model_trace_features(causal, tok, texts, prefix_name, batch_size=6, max_length=384, chunk_tokens=64) if do_trace else None
    gc.collect(); torch.cuda.empty_cache()

    lora_res = None
    if ckpt_dir is not None and (deadline is None or time.time() < deadline - 240):
        backbone = causal.model if hasattr(causal, "model") else causal
        first_dev, head_dev = next(backbone.parameters()).device, torch.device("cuda:0")
        mods = dict(backbone.named_modules())
        enc = tok(list(texts), truncation=True, max_length=320)["input_ids"]
        order = np.argsort([len(x) for x in enc], kind="stable")
        pad_id = tok.pad_token_id
        cl_map = {}
        if clusters is not None:
            for idx, cid in enumerate(clusters):
                cl_map.setdefault(int(cid), []).append(idx)
        taps = [4, 9, 14, 18, 23, 27, 32, 36] if arch_mode == "qwen3_multiview" else [4, 8, 12, 16, 20, 24, 28, 32]
        p_sum = np.zeros((len(texts), len(labels)), dtype=np.float64)
        c_sum = np.zeros((len(texts), len(labels)), dtype=np.float64)
        z512_sum = np.zeros((len(texts), 512), dtype=np.float64) if arch_mode == "qwen3_multiview" else None
        hid = backbone.config.hidden_size
        done_folds = 0
        with torch.no_grad():
            for f in range(5):
                if deadline is not None and f > 0 and time.time() > deadline - 60:
                    break
                fdir = Path(ckpt_dir) / f"fold{f}"
                perm = [json.loads((fdir / "meta.json").read_text())["labels"].index(l) for l in labels]
                sd = load_file(str(fdir / "adapter_and_heads.safetensors"))
                deltas = _apply_lora(mods, sd, scale=2.0)
                norms = [_load_norm(sd, f"norms.{i}", head_dev) for i in range(10 if arch_mode == "qwen3_multiview" else len(taps))]
                proj = _load_proj(sd, head_dev) if arch_mode == "qwen3_multiview" else None
                h_p, h_c = _load_linear(sd, "head_plain", head_dev), _load_linear(sd, "head_cent", head_dev)
                feats = np.zeros((len(texts), 512 if arch_mode == "qwen3_multiview" else hid * len(taps)), dtype=np.float32)
                for s in range(0, len(order), 12):
                    b = order[s:s + 12]; w = max(len(enc[j]) for j in b)
                    ii = torch.full((len(b), w), pad_id, dtype=torch.long, device=first_dev)
                    am = torch.zeros((len(b), w), dtype=torch.long, device=first_dev)
                    for r, j in enumerate(b):
                        ii[r, :len(enc[j])] = torch.tensor(enc[j], dtype=torch.long, device=first_dev); am[r, :len(enc[j])] = 1
                    hs = backbone(input_ids=ii, attention_mask=am, output_hidden_states=True, use_cache=False).hidden_states
                    T_w = ii.shape[1]
                    if arch_mode == "qwen3_multiview":
                        valid = am > 0
                        if T_w > 2: valid[:, 0] = False
                        m = valid.unsqueeze(-1).float(); denom = m.sum(1).clamp(min=1.0)
                        views = [norms[idx_t](((hs[l].float() * m.to(hs[l].device)).sum(1) / denom.to(hs[l].device)).to(head_dev)) for idx_t, l in enumerate(taps)]
                        pos = torch.arange(T_w, device=first_dev).unsqueeze(0); lengths = am.sum(1, keepdim=True); h_top = hs[taps[-1]].float()
                        m_head = (valid & (pos <= 32)).unsqueeze(-1).float().to(h_top.device)
                        m_tail = (valid & (pos >= (lengths - 32).clamp(min=1 if T_w > 2 else 0))).unsqueeze(-1).float().to(h_top.device)
                        views.append(norms[len(taps)](((h_top * m_head).sum(1) / m_head.sum(1).clamp(min=1.0)).to(head_dev)))
                        views.append(norms[len(taps) + 1](((h_top * m_tail).sum(1) / m_tail.sum(1).clamp(min=1.0)).to(head_dev)))
                        feats[b] = proj(torch.cat(views, dim=-1)).cpu().numpy()
                    else:
                        m = am.unsqueeze(-1).float(); m[:, 0] = 0; denom = m.sum(1).clamp(min=1.0)
                        views = [norms[idx_t](((hs[l].float() * m.to(hs[l].device)).sum(1) / denom.to(hs[l].device)).to(head_dev)) for idx_t, l in enumerate(taps)]
                        feats[b] = torch.cat(views, dim=-1).cpu().numpy()
                p_sum += log_softmax_np(h_p(torch.tensor(feats, device=head_dev)).cpu().numpy()[:, perm])
                if z512_sum is not None: z512_sum += feats
                if clusters is not None:
                    feats_c = feats.copy()
                    for pos in cl_map.values():
                        if len(pos) >= 2: feats_c[pos] -= feats_c[pos].mean(0, keepdims=True)
                    c_sum += log_softmax_np(h_c(torch.tensor(feats_c, device=head_dev)).cpu().numpy()[:, perm])
                _remove_lora(deltas, scale=2.0)
                done_folds += 1
        if done_folds > 0:
            lora_res = (p_sum / done_folds, (c_sum / done_folds if clusters is not None else None), (z512_sum / done_folds if z512_sum is not None else None))
    del causal
    gc.collect(); torch.cuda.empty_cache()
    return trace_df, lora_res


def fit_oof_tab_lp(X_tr, y_tr, tr_prompts, c_list=(0.015, 0.03, 0.06), seed=42):
    """5-fold prompt-disjoint multi-C LogisticRegression OOF log-probs (100% symmetric with test predictor)."""
    p_codes = pd.factorize(tr_prompts)[0]
    uniq = np.unique(p_codes)
    oof_p = np.zeros((len(y_tr), len(LABELS)), dtype=np.float64)
    for k in range(5):
        va_p = uniq[k::5]
        va_m = np.isin(p_codes, va_p)
        tr_m = ~va_m
        sc = StandardScaler().fit(X_tr[tr_m])
        X_tr_s = np.clip(sc.transform(X_tr[tr_m]), -8.0, 8.0)
        X_va_s = np.clip(sc.transform(X_tr[va_m]), -8.0, 8.0)
        p_fold = np.zeros((int(va_m.sum()), len(LABELS)), dtype=np.float64)
        for j, c_val in enumerate(c_list):
            lr = LogisticRegression(C=c_val, class_weight="balanced", max_iter=600, random_state=seed + k + 17 * j).fit(X_tr_s, y_tr[tr_m])
            p_fold += lr.predict_proba(X_va_s) / float(len(c_list))
        oof_p[va_m] = p_fold
    return log_softmax_np(np.log(np.clip(oof_p, 1e-8, 1.0)))


def predict_tab_lp(X_tr, y_tr, X_te, c_list=(0.015, 0.03, 0.06), seed=42):
    """Fast scaled multi-C LogisticRegression matching fit_oof_tab_lp covariance cleanly."""
    sc = StandardScaler().fit(X_tr)
    X_tr_s = np.clip(sc.transform(X_tr), -8.0, 8.0)
    X_te_s = np.clip(sc.transform(X_te), -8.0, 8.0)
    p_avg = np.zeros((len(X_te), len(LABELS)), dtype=np.float64)
    for j, c_val in enumerate(c_list):
        lr = LogisticRegression(C=c_val, class_weight="balanced", max_iter=600, random_state=seed + 17 * j).fit(X_tr_s, y_tr)
        p_avg += lr.predict_proba(X_te_s) / float(len(c_list))
    return log_softmax_np(np.log(np.clip(p_avg, 1e-8, 1.0)))


def _find_manifest():
    hits = sorted(glob.glob("/kaggle/input/**/sprint85_v4_manifest.json", recursive=True))
    return hits[0] if hits else None


def _find_base_dir(configs, *must_parts):
    weight_files = ("model.safetensors", "model.safetensors.index.json", "pytorch_model.bin", "pytorch_model.bin.index.json")
    for c in configs:
        cl = c.lower().replace("\\", "/")
        if all(p in cl for p in must_parts):
            d = os.path.dirname(c)
            if any(os.path.isfile(os.path.join(d, fn)) for fn in weight_files):
                return d
    return None


def safe_fuse_post_v1(Z_base, lp_s85, eff_glm_lock, w_ens=0.26, max_flip_rate=0.25):
    """Entropy-matched, regime-aware Post-V1 fusion preserving locked GLM rows."""
    Z0 = log_softmax_np(Z_base)
    glm_m = np.asarray(eff_glm_lock, dtype=bool)
    free = ~glm_m
    h_ref = entropy_of_lp(Z0)
    T_cal = match_temperature(lp_s85, h_ref)
    lp_s85_cal = log_softmax_np(T_cal * (lp_s85 - lp_s85.mean(axis=1, keepdims=True)))

    Z_out = Z0.copy()
    if free.any():
        Z_out[free] = log_softmax_np((1.0 - w_ens) * Z0[free] + w_ens * lp_s85_cal[free])

    assert np.array_equal(Z_out[glm_m].argmax(1), Z0[glm_m].argmax(1)), "GLM lock violated!"
    flip_free = float((Z_out[free].argmax(1) != Z0[free].argmax(1)).mean()) if free.any() else 0.0
    if flip_free > max_flip_rate and free.any():
        lo, hi = 0.0, 1.0
        for _ in range(25):
            mid = 0.5 * (lo + hi)
            Z_try = log_softmax_np((1.0 - mid) * Z0 + mid * Z_out)
            if float((Z_try[free].argmax(1) != Z0[free].argmax(1)).mean()) <= max_flip_rate:
                lo = mid
            else:
                hi = mid
        Z_out = log_softmax_np((1.0 - lo) * Z0 + lo * Z_out)
        Z_out[glm_m] = Z0[glm_m]
        print(f"[sprint85_v5_post] Non-GLM flips {flip_free:.2%} > {max_flip_rate:.0%} capped cleanly via alpha={lo:.3f}", flush=True)
    assert np.array_equal(Z_out[glm_m].argmax(1), Z0[glm_m].argmax(1)), "GLM lock violated after flip cap!"
    return softmax(Z_out, axis=1)


def _compute_scaled_gauss_matrices(X_meta_tr, X_meta_te, z512_tr=None, z512_te=None):
    """Build strictly StandardScaler-scaled feature matrices for gauss.fit (std.max < 2.5)."""
    sc_m = StandardScaler().fit(X_meta_tr)
    Xg_tr = np.clip(sc_m.transform(X_meta_tr), -8.0, 8.0).astype(np.float64)
    Xg_te = np.clip(sc_m.transform(X_meta_te), -8.0, 8.0).astype(np.float64)
    if z512_tr is not None and z512_te is not None:
        pca = PCA(n_components=96, random_state=42).fit(z512_tr.astype(np.float64))
        zt_tr = pca.transform(z512_tr.astype(np.float64))
        zt_te = pca.transform(z512_te.astype(np.float64))
        sc_z = StandardScaler().fit(zt_tr)
        Xg_tr = np.hstack([Xg_tr, np.clip(sc_z.transform(zt_tr), -8.0, 8.0)])
        Xg_te = np.hstack([Xg_te, np.clip(sc_z.transform(zt_te), -8.0, 8.0)])
    assert float(Xg_tr.std(axis=0).max()) < 2.5, f"Unscaled Gauss matrix! max_std={Xg_tr.std(axis=0).max():.2f}"
    return Xg_tr, Xg_te


def run_post_v1_fusion(Z_0730, labels, eff_glm_lock, train_csv, query_df, nb_t0, deadline_h=8.80, v1_applied=True, manifest_override=None, deb_fold_list=None, run_llms=True):
    t0 = time.time()
    deadline = float(nb_t0) + float(deadline_h) * 3600.0
    mpath = manifest_override if manifest_override else _find_manifest()
    if not mpath:
        print("[sprint85_v5_post] sprint85_v4_manifest.json not attached; keeping exact prior decisions", flush=True)
        return softmax(Z_0730, axis=1)
    ds_root = Path(mpath).parent
    ref = np.load(ds_root / "train_v4_ref.npz", allow_pickle=True)
    tr_df = pd.read_csv(train_csv, dtype={"id": str})
    assert tr_df["id"].astype(str).tolist() == ref["ids"].astype(str).tolist()
    assert ref["labels"].astype(str).tolist() == list(labels)

    tr_y = ref["y"].astype(np.int64)
    tr_prompts = ref["prompts"].astype(str)
    tr_texts = tr_df["text"].fillna("").astype(str).tolist()
    te_texts = query_df["text"].fillna("").astype(str).tolist()
    ext_texts = [str(x) for x in ref["ext_v4_texts"]]
    ext_y = ref["ext_v4_y"].astype(np.int64)
    clusters = infer_clusters("/kaggle/temp/qgroups/group_emb.npy", n_rows=len(te_texts), thr=0.70)

    # 1. Fast Non-Transductive CPU Pillars
    te_svc4 = fit_track_s_v2(tr_texts, tr_y, ext_texts, ext_y, te_texts)
    te_mmd = mmd_views_test(tr_texts, tr_y, ext_texts, ext_y, te_texts, n_classes=len(labels))
    te_fam_feats = run_cpu_family_specialists(tr_texts, tr_y, ext_texts, ext_y, te_texts, labels)
    streams_tr = [
        safe_zscore_rows(ref["oof_svc4"], floor_gap=20.0), safe_zscore_rows(ref["oof_mmd_lp"], floor_gap=None),
        safe_zscore_rows(ref["oof_fam_feats"][:, :5], floor_gap=None),
        safe_zscore_rows(ref["oof_fam_feats"][:, 5:8], floor_gap=None),
        safe_zscore_rows(ref["oof_fam_feats"][:, 8:13], floor_gap=None),
    ]
    streams_te = [
        safe_zscore_rows(te_svc4, floor_gap=20.0), safe_zscore_rows(te_mmd, floor_gap=None),
        safe_zscore_rows(te_fam_feats[:, :5], floor_gap=None),
        safe_zscore_rows(te_fam_feats[:, 5:8], floor_gap=None),
        safe_zscore_rows(te_fam_feats[:, 8:13], floor_gap=None),
    ]
    names = ["svc4", "mmd", "fam_c", "fam_g", "fam_o"]

    # 2. Pristine DeBERTa-v3-Large MultiRes + Pairwise Sibling Comparator (2x GPU + strict deadline guards)
    deb_dir = verify_pristine_deberta_dir(ds_root / "pristine_deberta_v3_large")
    ckpt_root = ds_root / "adapters"
    if time.time() < deadline - 240:
        try:
            deb_p, deb_c = score_deberta_multires(deb_dir, ckpt_root / "deberta_v3_multires", te_texts, labels, clusters=clusters, fold_list=deb_fold_list, deadline=deadline)
            if deb_p is not None and deb_c is not None:
                streams_tr.extend([safe_zscore_rows(ref["deb_p"], floor_gap=20.0), safe_zscore_rows(ref["deb_c"], floor_gap=20.0)])
                streams_te.extend([safe_zscore_rows(deb_p, floor_gap=20.0), safe_zscore_rows(deb_c, floor_gap=20.0)])
                names.extend(["deb_p", "deb_c"])
        except Exception as e:
            print(f"[sprint85_v5_post] deb_multires skipped: {e!r}", flush=True)
    if time.time() < deadline - 240:
        try:
            pair_te = score_deberta_pairwise(deb_dir, ckpt_root / "deberta_pairwise_sib", te_texts, labels, clusters=clusters, fold_list=deb_fold_list, deadline=deadline)
            if pair_te is not None:
                streams_tr.append(safe_zscore_rows(ref["pair_lg"], floor_gap=20.0))
                streams_te.append(safe_zscore_rows(pair_te, floor_gap=20.0))
                names.append("pair_sib")
        except Exception as e:
            print(f"[sprint85_v5_post] pair_sib skipped: {e!r}", flush=True)

    # 3. Time-guarded LLMs (Qwen3-8B, Llama-3.1-8B + optional Qwen3-4B / Qwen2.5-7B TRACE)
    configs = sorted(glob.glob("/kaggle/input/**/config.json", recursive=True)) if run_llms else []
    q3_8_base = _find_base_dir(configs, "/qwen-3/", "/8b-base/")
    ll_8_base = _find_base_dir(configs, "/llama-3-1-8b-base/")
    q3_4_base = _find_base_dir(configs, "/qwen-3/", "/4b-base/")
    q25_7_base = _find_base_dir(configs, "/qwen2.5/", "/7b/")
    trace_dfs = {}
    z512_te = None
    if q3_8_base and (deadline - time.time()) >= 480:
        try:
            tdf, qres = score_llm_and_optional_lora(q3_8_base, "qwen3_8b", te_texts, labels, clusters=clusters, ckpt_dir=ckpt_root / "qwen3_8b_multiview", arch_mode="qwen3_multiview", do_trace=True, deadline=deadline - 120)
            if tdf is not None: trace_dfs["qwen3_8b"] = tdf
            if qres is not None:
                q_p, q_c, z512_te = qres
                streams_tr.extend([safe_zscore_rows(ref["q8m_p"], floor_gap=20.0), safe_zscore_rows(ref["q8m_c"], floor_gap=20.0)])
                streams_te.extend([safe_zscore_rows(q_p, floor_gap=20.0), safe_zscore_rows(q_c, floor_gap=20.0)])
                names.extend(["q8m_p", "q8m_c"])
        except Exception as e:
            print(f"[sprint85_v5_post] qwen3_8b skipped: {e!r}", flush=True)
    if ll_8_base and (deadline - time.time()) >= 480:
        try:
            tdf, lres = score_llm_and_optional_lora(ll_8_base, "llama31_8b", te_texts, labels, clusters=clusters, ckpt_dir=ckpt_root / "llama31_8b_multires", arch_mode="llama31_multires", do_trace=True, deadline=deadline - 120)
            if tdf is not None: trace_dfs["llama31_8b"] = tdf
            if lres is not None:
                l_p, l_c, _ = lres
                streams_tr.extend([safe_zscore_rows(ref["ll8_p"], floor_gap=20.0), safe_zscore_rows(ref["ll8_c"], floor_gap=20.0)])
                streams_te.extend([safe_zscore_rows(l_p, floor_gap=20.0), safe_zscore_rows(l_c, floor_gap=20.0)])
                names.extend(["ll8_p", "ll8_c"])
        except Exception as e:
            print(f"[sprint85_v5_post] llama31_8b skipped: {e!r}", flush=True)
    for pfx, bdir in [("qwen3_4b", q3_4_base), ("qwen25_7b", q25_7_base)]:
        if bdir and (deadline - time.time()) >= 420:
            try:
                tdf, _ = score_llm_and_optional_lora(bdir, pfx, te_texts, labels, do_trace=True)
                if tdf is not None: trace_dfs[pfx] = tdf
            except Exception as e:
                print(f"[sprint85_v5_post] {pfx} TRACE skipped: {e!r}", flush=True)

    # 4. Symmetric Multi-C Tabular TRACE+CrossRatios+Stylo+Fam -> Meta + Scaled Gauss
    sty_te = extract_stylometry(te_texts)
    X_tab_tr_parts = [ref["X_stylo_tr"].astype(np.float32), ref["oof_fam_feats"].astype(np.float32)]
    X_tab_te_parts = [sty_te.astype(np.float32), te_fam_feats.astype(np.float32)]
    if trace_dfs:
        kag_cols = ref["trace_kag_cols"].astype(str).tolist()
        X_trace_ref = ref["X_trace_kag"]
        completed_pfxs = sorted(trace_dfs.keys())
        te_trace_df = pd.concat([trace_dfs[p] for p in completed_pfxs] + ([build_cross_model_ratios(trace_dfs)] if len(completed_pfxs) >= 2 else []), axis=1)
        common_cols = [c for c in kag_cols if c in te_trace_df.columns]
        if common_cols:
            col_idx = [kag_cols.index(c) for c in common_cols]
            X_tab_tr_parts.append(np.nan_to_num(X_trace_ref[:, col_idx].astype(np.float32), copy=True, nan=0.0, posinf=0.0, neginf=0.0))
            X_tab_te_parts.append(np.nan_to_num(te_trace_df[common_cols].to_numpy(np.float32), copy=True, nan=0.0, posinf=0.0, neginf=0.0))

    X_tab_tr, X_tab_te = np.hstack(X_tab_tr_parts), np.hstack(X_tab_te_parts)
    oof_tab_lp = fit_oof_tab_lp(X_tab_tr, tr_y, tr_prompts, c_list=(0.015, 0.03, 0.06), seed=42)
    te_tab_lp = predict_tab_lp(X_tab_tr, tr_y, X_tab_te, c_list=(0.015, 0.03, 0.06), seed=42)
    streams_tr.append(safe_zscore_rows(oof_tab_lp, floor_gap=20.0))
    streams_te.append(safe_zscore_rows(te_tab_lp, floor_gap=20.0))
    names.append("tab_lp")

    X_meta_tr, X_meta_te = np.hstack(streams_tr), np.hstack(streams_te)
    meta_lp = predict_tab_lp(X_meta_tr, tr_y, X_meta_te, c_list=(0.02, 0.04, 0.08), seed=55)

    import gauss as _ga
    Xg_tr, Xg_te = _compute_scaled_gauss_matrices(X_meta_tr, X_meta_te, z512_tr=ref["z512_q3"] if z512_te is not None else None, z512_te=z512_te)
    prm = _ga.fit(Xg_tr, tr_y, tr_prompts, {"d": 128, "repel": True, "iters": 5})
    gauss_lp = log_softmax_np(_ga.scores(Xg_te, clusters, prm, Tg=2.0))
    lp_s85 = log_softmax_np(0.55 * safe_zscore_rows(gauss_lp, floor_gap=20.0) + 0.45 * safe_zscore_rows(meta_lp, floor_gap=20.0))

    w_ens = 0.26 if v1_applied else 0.42
    max_flip = 0.25 if v1_applied else 0.40
    P_final = safe_fuse_post_v1(Z_0730, lp_s85, eff_glm_lock, w_ens=w_ens, max_flip_rate=max_flip)
    print(f"[sprint85_v5_post] Fused {len(names)} streams ({names}) v1_applied={v1_applied} w_ens={w_ens:.2f} max_flip={max_flip:.2f} in {time.time()-t0:.1f}s", flush=True)
    return P_final


def run_smoke_check(train_df, sample_df, manifest_override=None):
    mpath = manifest_override if manifest_override else _find_manifest()
    labels = sorted(train_df["model"].unique())
    deb_fwd = "skipped"
    pair_fwd = "skipped"
    if mpath:
        ds_root = Path(mpath).parent
        deb_dir = verify_pristine_deberta_dir(ds_root / "pristine_deberta_v3_large")
        ref = np.load(ds_root / "train_v4_ref.npz", allow_pickle=True)
        assert ref["ids"].shape[0] == len(train_df)
        smoke_texts = sample_df["text"].fillna("").astype(str).head(2).tolist()
        if smoke_texts:
            sp, _ = score_deberta_multires(
                deb_dir, ds_root / "adapters/deberta_v3_multires", smoke_texts, labels,
                clusters=np.zeros(len(smoke_texts), dtype=np.int32), fold_list=[0], batch_size=2,
            )
            assert sp is not None and sp.shape == (len(smoke_texts), len(labels)) and np.isfinite(sp).all()
            deb_fwd = "ok"
            pp = score_deberta_pairwise(
                deb_dir, ds_root / "adapters/deberta_pairwise_sib", smoke_texts, labels,
                clusters=np.zeros(len(smoke_texts), dtype=np.int32), fold_list=[0], max_partners=2, batch_size=2,
            )
            assert pp is not None and pp.shape == (len(smoke_texts), len(labels)) and np.isfinite(pp).all()
            pair_fwd = "ok"

    bad = np.array([[-np.inf, -9999.0, np.nan, -1.0] + [-2.0] * 14, [-5.0] * 18], dtype=np.float64)
    zs_b = safe_zscore_rows(bad, floor_gap=20.0)
    assert np.isfinite(zs_b).all()

    rng = np.random.default_rng(7)
    Z0 = rng.normal(size=(36, 18)) * 2.0; Z0 -= logsumexp(Z0, axis=1, keepdims=True)
    Z1 = rng.normal(size=(36, 18))
    prot = np.zeros(36, dtype=bool); prot[:6] = True
    cur = np.asarray(labels)[Z0.argmax(1)]
    Zx_on = reconstruct_exact_post_v1_lp(Z0, Z0, Z0, {"status": "applied"}, prot, prot, None, None, labels, cur)
    Zx_off = reconstruct_exact_post_v1_lp(Z1, Z0, None, {}, np.zeros(36, dtype=bool), prot, None, None, labels, cur)
    h_tgt = float(np.clip(entropy_of_lp(Zx_on), 0.15, 2.20))
    assert abs(entropy_of_lp(match_temperature(Z1, h_tgt) * (Z1 - Z1.mean(1, keepdims=True))) - h_tgt) < 1e-2
    P_on = safe_fuse_post_v1(Zx_on, Z1, prot, w_ens=0.26, max_flip_rate=0.25)
    P_off = safe_fuse_post_v1(Zx_off, Z1, np.zeros(36, dtype=bool), w_ens=0.42, max_flip_rate=0.40)
    assert np.isfinite(P_on).all() and np.isfinite(P_off).all() and np.array_equal(P_on[prot].argmax(1), Zx_on[prot].argmax(1))
    assert extract_stylometry(sample_df["text"].fillna("").astype(str).tolist()).shape[1] >= 79
    print(f"[sprint85_v5_post] smoke ok (manifest={'yes' if mpath else 'no'}, deb_forward={deb_fwd}, pair_forward={pair_fwd})", flush=True)
'''


def build_v5_notebook():
    assert BASE_NB.is_file()
    assert (DS_DIR / "sprint85_v4_manifest.json").is_file()
    assert (DS_DIR / "pristine_deberta_v3_large/pytorch_model.bin").stat().st_size == PRISTINE_DEBERTA_BYTES

    nb = json.loads(BASE_NB.read_text(encoding="utf-8"))
    assert len(nb["cells"]) == 33 and len(nb["metadata"]["kaggle"]["dataSources"]) == 47
    _wiped_ids = {21639905, 21641030, 21641805}
    nb["metadata"]["kaggle"]["dataSources"] = [
        d for d in nb["metadata"]["kaggle"]["dataSources"] if d.get("sourceId") not in _wiped_ids
    ]
    assert len(nb["metadata"]["kaggle"]["dataSources"]) == 44

    # Cell 0: Overview
    nb["cells"][0]["source"] = [
        "# Name That LLM | Sprint-85 v5 Hardened Grandmaster (V1=ON/OFF Safe + Scaled Gauss + 2xGPU Deadline-Guarded DeBERTa)\n\n"
        "Fixes all `v2` (`0.679`), `v4` (`0.685`), and `v5.0` audit issues cleanly while reusing `ntl-sprint85-v4-assets` unchanged:\n"
        "1. **Clean 44 `dataSources` + `>1 MB` `.gguf` size guard:** Never blocked by wiped `232 B` `jamesliebel` pins/stubs.\n"
        "2. **Cell 22 & Cell 24:** Keeps `Cell 22` (`0730.ipynb`, `--group_sim '0.70'`, no `--atlas_mode` dilution/timeout) intact and reserves `36 min` before `8.80h` via `V1_DEADLINE_H = 8.20`.\n"
        "3. **Cell 29 (`sprint85_v5_post.py`):** Fixes `V1=OFF` `reconstruct_exact_post_v1_lp` + GLM margin preservation, fixes `gauss.fit` feature scaling (`StandardScaler` + `safe_zscore_rows`), enforces non-transductive TF-IDF + symmetric multi-C LogisticRegression, uses `weights_only=True` state-dict `2x GPU` DeBERTa with hard fold/batch deadline guards, and applies regime-aware fusion (`V1=ON`: `w_ens=0.26`, GLM locked; `V1=OFF`: `w_ens=0.42`, full 18-class upgrade).\n"
    ]

    # Cells 2, 3, 4: top-level _glob/_os, >1MB real GGUF check, decouple jamesliebel slugs
    _glm_slugs = ("glm53-iq3xxs-segs-a-mirror", "glm53-iq3xxs-segs-b-mirror", "glm53-flash-iq3xxs-segs-mirror")
    c2 = "".join(nb["cells"][2]["source"])
    for _gs in _glm_slugs:
        c2 = c2.replace(f"'jamesliebel/{_gs}', ", "")
    c2 = c2.replace("import json\n", "import glob as _glob, json, os as _os\n", 1)
    _old_c2_print = "        print(f'47 Kaggle sources mounted | PB115 files present at {pb115}', flush=True)"
    assert _old_c2_print in c2
    _new_c2_print = (
        "        _f_segs = {_os.path.basename(p) for p in _glob.glob(str(root / '**' / 'flash_iq3xxs-seg*-of-06-*.gguf'), recursive=True) if _os.path.getsize(p) > 1_000_000}\n"
        "        _g_segs = {_os.path.basename(p) for p in _glob.glob(str(root / '**' / 'glm53_iq3xxs-seg*-of-19-*.gguf'), recursive=True) if _os.path.getsize(p) > 1_000_000}\n"
        "        print(f'Sources mounted | GGUF segs (flash={len(_f_segs)}/6, glm53={len(_g_segs)}/19) | PB115 files present at {pb115}', flush=True)"
    )
    nb["cells"][2]["source"] = c2.replace(_old_c2_print, _new_c2_print, 1).splitlines(keepends=True)

    c3 = "".join(nb["cells"][3]["source"])
    for _gs in _glm_slugs:
        c3 = c3.replace(f'     "{_gs}",\n', "")
    nb["cells"][3]["source"] = c3.splitlines(keepends=True)

    c4 = "".join(nb["cells"][4]["source"])
    for _gs in _glm_slugs:
        c4 = c4.replace(f'"{_gs}", ', "")
    nb["cells"][4]["source"] = c4.splitlines(keepends=True)

    # Cell 22: keep BASE_NB untouched (--group_sim '0.70', NO --atlas_mode lite dilution or timeout risk)
    c22 = "".join(nb["cells"][22]["source"])
    assert "'--group_sim', '0.70'" in c22 and "'--atlas_mode'" not in c22

    # Cell 24: reserve 36 min up to 8.80h + 12 min hard margin before 9.00h
    c24 = "".join(nb["cells"][24]["source"])
    assert "V1_DEADLINE_H = 8.8" in c24
    nb["cells"][24]["source"] = c24.replace("V1_DEADLINE_H = 8.8", "V1_DEADLINE_H = 8.20", 1).splitlines(keepends=True)

    # Cell 26: ignore <1MB GGUF stubs & gracefully disable V1 if segments incomplete
    c26 = "".join(nb["cells"][26]["source"])
    _old_seen = "            seen.setdefault(os.path.basename(p), p)"
    assert _old_seen in c26
    c26 = c26.replace(_old_seen, "            if os.path.getsize(p) > 1_000_000:\n                seen.setdefault(os.path.basename(p), p)", 1)
    _old_v1_segs = "    V1_FLASH = _segs('flash_iq3xxs-seg*-of-06-*.gguf', 6, 'flash')\n    V1_GLM53 = _segs('glm53_iq3xxs-seg*-of-19-*.gguf', 19, 'glm53')"
    assert _old_v1_segs in c26
    _new_v1_segs = (
        "    try:\n"
        "        V1_FLASH = _segs('flash_iq3xxs-seg*-of-06-*.gguf', 6, 'flash')\n"
        "        V1_GLM53 = _segs('glm53_iq3xxs-seg*-of-19-*.gguf', 19, 'glm53')\n"
        "    except AssertionError as _e_segs:\n"
        "        print(f'V1 disabled gracefully (GGUF mirrors incomplete: {_e_segs})', flush=True)\n"
        "        V1_ENABLED = False"
    )
    nb["cells"][26]["source"] = c26.replace(_old_v1_segs, _new_v1_segs, 1).splitlines(keepends=True)

    # Cell 29: regime-aware hook with traceback logging BEFORE typographic invariants
    c29 = "".join(nb["cells"][29]["source"])
    c29 = c29.replace("_protect = np.zeros(len(query_df),dtype=bool)", "_protect = np.zeros(len(query_df),dtype=bool)\n            _sib_adj = None\n            _sib_keep = None", 1)
    c29 = c29.replace("refined_preds[keep] = np.asarray(labels)[other[keep]]", "_sib_adj = adjusted.copy(); _sib_keep = keep.copy()\n                    refined_preds[keep] = np.asarray(labels)[other[keep]]", 1)
    c29 = c29.replace("refined_preds = _before_sib", "refined_preds = _before_sib; _sib_adj = None; _sib_keep = None", 1)

    anchor_typo = "            _typo_fixed = 0"
    assert anchor_typo in c29
    post_hook = """            try:
                import traceback as _tb
                import sprint85_v5_post as _s85p
                _v1_app = bool(isinstance(_report, dict) and _report.get('status') == 'applied')
                _eff_lock = (_v1_glm_mask if _v1_app else np.zeros(len(query_df), dtype=bool))
                _Z_exact = _s85p.reconstruct_exact_post_v1_lp(
                    refined_lp,
                    base_lp,
                    _post if _v1_app else None,
                    _report,
                    _eff_lock,
                    _v1_glm_mask,
                    _sib_adj,
                    _sib_keep,
                    labels,
                    current_preds,
                )
                P_final = _s85p.run_post_v1_fusion(
                    _Z_exact, labels, _eff_lock, os.path.join(DATA, 'train.csv'), query_df, NB_T0, deadline_h=8.80, v1_applied=_v1_app
                )
                current_preds = np.asarray(labels)[P_final.argmax(1)]
            except Exception as _e_s85p:
                print(f'[sprint85_v5_post] skipped: {_e_s85p!r}', flush=True)
                _tb.print_exc()

"""
    c29 = c29.replace(anchor_typo, post_hook + anchor_typo, 1)
    nb["cells"][29]["source"] = c29.splitlines(keepends=True)

    # Cell 30 (FAST_COMMIT preview): smoke test BEFORE insert
    c30 = "".join(nb["cells"][30]["source"])
    c30 += "\n    import sprint85_v5_post as _s85_post\n    _s85_post.run_smoke_check(_official, _sample)\n"
    nb["cells"][30]["source"] = c30.splitlines(keepends=True)

    post_write_cell = {
        "cell_type": "code", "execution_count": None, "metadata": {"trusted": True}, "outputs": [],
        "source": SPRINT85_V5_POST_CODE.splitlines(keepends=True),
    }
    nb["cells"].insert(29, post_write_cell)

    for c in nb["cells"]:
        if c["cell_type"] == "code":
            c["outputs"] = []
            c["execution_count"] = None

    DEST_NB.parent.mkdir(parents=True, exist_ok=True)
    DEST_NB.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {DEST_NB} ({DEST_NB.stat().st_size} bytes, {len(nb['cells'])} cells, {len(nb['metadata']['kaggle']['dataSources'])} dataSources)")
    return DEST_NB


def benchmark_v5_oof():
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.preprocessing import StandardScaler

    print("\n=== Verification 5: Full 5-Fold OOF Benchmark (V1=OFF & V1=ON) ===")
    tr = pd.read_csv(TRAIN_PATH, dtype={"id": str})
    ref = np.load(DS_DIR / "train_v4_ref.npz", allow_pickle=True)
    labels = [str(x) for x in ref["labels"]]
    y = ref["y"].astype(np.int64)
    prompts = ref["prompts"].astype(str)
    tr_texts = tr["text"].fillna("").astype(str).tolist()
    all_idx = np.arange(len(tr), dtype=np.int64)
    folds = [
        (np.setdiff1d(all_idx, np.array(json.loads((SPLIT_DIR / f"fold{k}/split.json").read_text())["validation_rows"], np.int64)),
         np.array(json.loads((SPLIT_DIR / f"fold{k}/split.json").read_text())["validation_rows"], np.int64))
        for k in range(5)
    ]

    E_q = np.load(QEMB_PATH).astype(np.float32)
    E_q /= np.maximum(np.linalg.norm(E_q, axis=1, keepdims=True), 1e-8)
    S_all = E_q @ E_q.T
    val_qcl_70 = np.zeros(len(tr), dtype=np.int32)
    off = 0
    for _, va_i in folds:
        c_va = capped_agglo(S_all[np.ix_(va_i, va_i)], cap=18, thr=0.70)
        val_qcl_70[va_i] = c_va + off
        off += int(c_va.max()) + 1

    import importlib
    with tempfile.TemporaryDirectory() as td:
        (Path(td) / "sp5.py").write_text("".join(json.loads(DEST_NB.read_text(encoding="utf-8"))["cells"][29]["source"]).split("\n", 1)[1], encoding="utf-8")
        sys.path.insert(0, td)
        sp5 = importlib.import_module("sp5")

        X_tab_raw = np.hstack([ref["X_stylo_tr"], ref["oof_fam_feats"], ref["X_trace_kag"]]).astype(np.float32)
        c_tab = (0.015, 0.03, 0.06)
        oof_tab_p = np.zeros((len(tr), 18), dtype=np.float64)
        for f_i, (tr_i, va_i) in enumerate(folds):
            sc = StandardScaler().fit(X_tab_raw[tr_i])
            xtr_s, xva_s = np.clip(sc.transform(X_tab_raw[tr_i]), -8, 8), np.clip(sc.transform(X_tab_raw[va_i]), -8, 8)
            for j, c_val in enumerate(c_tab):
                lr = LogisticRegression(C=c_val, class_weight="balanced", max_iter=600, random_state=42 + f_i + 17 * j).fit(xtr_s, y[tr_i])
                oof_tab_p[va_i] += lr.predict_proba(xva_s) / float(len(c_tab))
        oof_tab = sp5.log_softmax_np(np.log(np.clip(oof_tab_p, 1e-8, 1.0)))

        X_meta = np.hstack([
            sp5.safe_zscore_rows(ref["oof_svc4"], floor_gap=20.0), sp5.safe_zscore_rows(ref["oof_mmd_lp"], floor_gap=None),
            sp5.safe_zscore_rows(ref["oof_fam_feats"][:, :5], floor_gap=None),
            sp5.safe_zscore_rows(ref["oof_fam_feats"][:, 5:8], floor_gap=None),
            sp5.safe_zscore_rows(ref["oof_fam_feats"][:, 8:13], floor_gap=None),
            sp5.safe_zscore_rows(ref["deb_p"], floor_gap=20.0), sp5.safe_zscore_rows(ref["deb_c"], floor_gap=20.0),
            sp5.safe_zscore_rows(ref["pair_lg"], floor_gap=20.0),
            sp5.safe_zscore_rows(ref["q8m_p"], floor_gap=20.0), sp5.safe_zscore_rows(ref["q8m_c"], floor_gap=20.0),
            sp5.safe_zscore_rows(ref["ll8_p"], floor_gap=20.0), sp5.safe_zscore_rows(ref["ll8_c"], floor_gap=20.0),
            sp5.safe_zscore_rows(oof_tab, floor_gap=20.0),
        ]).astype(np.float64)

        gauss_ns = _load_gauss_ns()
        z512 = ref["z512_q3"].astype(np.float64)
        from sklearn.decomposition import PCA
        from scipy.special import log_softmax, softmax

        c_meta = (0.02, 0.04, 0.08)
        oof_lr_p = np.zeros((len(tr), 18), dtype=np.float64)
        oof_g = np.zeros((len(tr), 18), dtype=np.float64)
        for f_i, (tr_i, va_i) in enumerate(folds):
            sc_m = StandardScaler().fit(X_meta[tr_i])
            m_tr, m_va = np.clip(sc_m.transform(X_meta[tr_i]), -8, 8), np.clip(sc_m.transform(X_meta[va_i]), -8, 8)
            for j, c_val in enumerate(c_meta):
                lr = LogisticRegression(C=c_val, class_weight="balanced", max_iter=600, random_state=55 + f_i + 17 * j).fit(m_tr, y[tr_i])
                oof_lr_p[va_i] += lr.predict_proba(m_va) / float(len(c_meta))
            pca = PCA(n_components=96, random_state=42).fit(z512[tr_i])
            zt_tr, zt_va = pca.transform(z512[tr_i]), pca.transform(z512[va_i])
            sc_z = StandardScaler().fit(zt_tr)
            Xg_tr = np.hstack([m_tr, np.clip(sc_z.transform(zt_tr), -8, 8)])
            Xg_va = np.hstack([m_va, np.clip(sc_z.transform(zt_va), -8, 8)])
            assert float(Xg_tr.std(axis=0).max()) < 2.5
            prm = gauss_ns["fit"](Xg_tr, y[tr_i], prompts[tr_i], {"d": 128, "repel": True, "iters": 5})
            oof_g[va_i] = log_softmax(gauss_ns["scores"](Xg_va, val_qcl_70[va_i], prm, Tg=2.0), axis=1)

        oof_lr = log_softmax(np.log(np.clip(oof_lr_p, 1e-8, 1.0)), axis=1)
        lp_v5 = log_softmax(0.55 * sp5.safe_zscore_rows(oof_g, floor_gap=20.0) + 0.45 * sp5.safe_zscore_rows(oof_lr, floor_gap=20.0), axis=1)
        held = np.load(HELD_PATH, allow_pickle=True)
        q8 = np.load(SPLIT_DIR / "oof_reference.npz")
        wm = np.load(WEMM_PATH)
        perm_h = [list(held["labels"]).index(l) for l in labels]
        s10_sp = 0.40 * zscore_rows(q8["plain"][:, perm_h]) + 0.30 * zscore_rows(wm["plain"][:, perm_h]) + 0.30 * zscore_rows(held["style"][:, perm_h])
        v1_sp = 0.30 * zscore_rows(q8["plain"][:, perm_h]) + 0.20 * zscore_rows(wm["plain"][:, perm_h]) + 0.20 * zscore_rows(held["style"][:, perm_h]) + 0.30 * zscore_rows(held["pb115"][:, perm_h])
        draws_k15 = sample_cluster_draws(prompts, y, all_idx, 1, 5, n_draws=50, seed=2026)

        res_out = {"v5_standalone_thr70": float(balanced_accuracy_score(y, lp_v5.argmax(1))), "v5_gauss_thr70": float(balanced_accuracy_score(y, oof_g.argmax(1)))}
        for tag, base_sp, w_ens, max_flip, v1_on in [("v1_off", s10_sp, 0.42, 0.40, False), ("v1_on", v1_sp, 0.26, 0.25, True)]:
            P_b = slack_sinkhorn(base_sp, val_qcl_70, tau=0.25, col_cap=1.04, iters=25, blend_w=0.30)
            Z_b = np.log(np.clip(P_b, 1e-12, 1.0))
            T_r = sp5.match_temperature(Z_b, 0.55)
            Z_b = sp5.log_softmax_np(T_r * (Z_b - Z_b.mean(1, keepdims=True)))
            lock = np.isin(np.asarray(labels)[Z_b.argmax(1)], ["glm-5.3", "glm-5.3-flash"]) if v1_on else np.zeros(len(tr), dtype=bool)
            P_f = sp5.safe_fuse_post_v1(Z_b, lp_v5, lock, w_ens=w_ens, max_flip_rate=max_flip)
            P_b_t = apply_typographic_invariants(softmax(Z_b, axis=1), tr_texts, labels)
            P_f_t = apply_typographic_invariants(P_f, tr_texts, labels)
            sp_fuse = ((1.0 - w_ens) * zscore_rows(base_sp) + w_ens * sp5.safe_zscore_rows(oof_lr, floor_gap=20.0))
            ba_sp_b = float(balanced_accuracy_score(y, base_sp.argmax(1)))
            ba_sp_f = float(balanced_accuracy_score(y, sp_fuse.argmax(1)))
            k15_b = float(np.mean([balanced_accuracy_score(y[d], P_b_t[d].argmax(1)) for d in draws_k15]))
            k15_f = float(np.mean([balanced_accuracy_score(y[d], P_f_t[d].argmax(1)) for d in draws_k15]))
            full_b = float(balanced_accuracy_score(y, P_b_t.argmax(1)))
            full_f = float(balanced_accuracy_score(y, P_f_t.argmax(1)))
            print(f"  [{tag:6s}] SP: {ba_sp_b:.5f}->{ba_sp_f:.5f} (+{ba_sp_f-ba_sp_b:.5f}) | K1..5: {k15_b:.5f}->{k15_f:.5f} (+{k15_f-k15_b:.5f}) | Full70: {full_b:.5f}->{full_f:.5f} (+{full_f-full_b:.5f})")
            assert ba_sp_f > ba_sp_b and k15_f > k15_b and full_f > full_b
            res_out[tag] = {"sp_base": ba_sp_b, "sp_v5": ba_sp_f, "k15_base": k15_b, "k15_v5": k15_f, "full70_base": full_b, "full70_v5": full_f}

    OUT_RESULTS.write_text(json.dumps(res_out, indent=2), encoding="utf-8")
    print(f"Saved OOF benchmark -> {OUT_RESULTS}")


def verify_v5():
    import io as _io
    from contextlib import redirect_stdout as _redir
    from scipy.special import logsumexp as _lse
    import torch
    from transformers import AutoConfig, AutoModel

    print("\n=== Verification 1: Notebook Structure, Zero Cell 5 Glob Collisions & Compile Check ===")
    loaded = json.loads(DEST_NB.read_text(encoding="utf-8"))
    assert len(loaded["cells"]) == 34 and len(loaded["metadata"]["kaggle"]["dataSources"]) == 44
    assert not any(d.get("sourceId") in {21639905, 21641030, 21641805} for d in loaded["metadata"]["kaggle"]["dataSources"])
    assert "'--group_sim', '0.70'" in "".join(loaded["cells"][22]["source"])
    assert "'--atlas_mode'" not in "".join(loaded["cells"][22]["source"])
    assert "V1_DEADLINE_H = 8.20" in "".join(loaded["cells"][24]["source"])
    for c_i in (2, 3, 4):
        assert "glm53-flash-iq3xxs-segs-mirror" not in "".join(loaded["cells"][c_i]["source"])
    assert "except AssertionError as _e_segs:" in "".join(loaded["cells"][26]["source"])

    # Verify zero Cell 5 glob collisions with DS_DIR (ntl-sprint85-v4-assets)
    ds_files = [str(p.relative_to(DS_DIR)).replace("\\", "/") for p in DS_DIR.rglob("*") if p.is_file()]
    c5_forbidden_names = {"heads.pt", "heads.safetensors", "paired_token_features.parquet", "ntl666-cache-parts.json", "manifest.json"}
    assert not any(Path(f).name in c5_forbidden_names for f in ds_files)
    assert not any(f.endswith(("deberta_v3_large/meta.json", "lora_qwen3_14b/meta.json", "lora_qwen25_14b/meta.json", "q8v5/meta.json", "q14v5/meta.json", "ll8v5/meta.json")) for f in ds_files)
    assert not any("/qwen-3/" in f or "/llama-3-1-8b-base/" in f or "/qwen2.5/" in f for f in ds_files)

    for idx, cell in enumerate(loaded["cells"], 1):
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        body = src.split("\n", 1)[1] if src.startswith("%%writefile ") else src
        compile(body, f"cell_{idx}", "exec")
    print("All 34 cells compiled cleanly (44 dataSources, Cell 22 intact with group_sim=0.70, V1_DEADLINE_H=8.20, 0 Cell 5 glob collisions).")

    with tempfile.TemporaryDirectory() as tmpd:
        tmp = Path(tmpd)
        post_src = "".join(loaded["cells"][29]["source"]).split("\n", 1)[1]
        gauss_src = "".join(loaded["cells"][8]["source"]).split("\n", 1)[1]
        (tmp / "sprint85_v5_post.py").write_text(post_src, encoding="utf-8")
        (tmp / "gauss.py").write_text(gauss_src, encoding="utf-8")
        sys.path.insert(0, str(tmp))
        import sprint85_v5_post as post_mod

        print("\n=== Verification 2: Cell 2 Mock Execution + 232B Stub Rejection ===")
        c2_mod = "".join(loaded["cells"][2]["source"]).replace("adapted_pb115_dir = KaggleInputs.check()", "")
        ns_c2 = {}
        exec(c2_mod, ns_c2)
        mk = tmp / "mock_kag_in"
        KI = ns_c2["KaggleInputs"]
        for k, lay in (("dataset_sources", "datasets"), ("kernel_sources", "notebooks")):
            for ref in KI.SOURCES[k]:
                (mk / lay / ref).mkdir(parents=True, exist_ok=True)
        for ref in KI.SOURCES["model_sources"]:
            o, nm, fw, var, ver = ref.split("/")
            (mk / "models" / o / nm / fw.lower() / var / ver).mkdir(parents=True, exist_ok=True)
        for nm in KI.SOURCES["competition_sources"]:
            (mk / "competitions" / nm).mkdir(parents=True, exist_ok=True)
            (mk / "competitions" / nm / "train.csv").write_text("id,text,model\n", encoding="utf-8")
            (mk / "competitions" / nm / "test.csv").write_text("id,text\n", encoding="utf-8")
        pb_mk = mk / "datasets/lumibee/ntl-prefixb-full-115"
        for fn in KI.PB115_FILES:
            (pb_mk / fn).write_text('{"format":"ntl-prefixb-115-v1","features_54":' + json.dumps([f"a{i}" for i in range(54)]) + ',"features_61":' + json.dumps([f"b{i}" for i in range(61)]) + '}' if fn == "spec.json" else "x", encoding="utf-8")
        (mk / "datasets/jamesliebel/flash_iq3xxs-seg-1-of-06-fake.gguf").parent.mkdir(parents=True, exist_ok=True)
        (mk / "datasets/jamesliebel/flash_iq3xxs-seg-1-of-06-fake.gguf").write_bytes(b"x" * 232)
        assert KI.check(mk) == pb_mk
        f_real = {p.name for p in mk.rglob("flash_iq3xxs-seg*-of-06-*.gguf") if p.stat().st_size > 1_000_000}
        assert len(f_real) == 0, "232B stub should be rejected"
        print("  Cell 2 execution + 232B stub rejection passed 100%.")

        print("\n=== Verification 3: V1=ON/OFF Reconstruction (0 Tie-Breaks), safe_zscore_rows, Deadline Cutoff & E2E Fusion ===")
        bad_mat = np.array([[-np.inf, -9999.0, np.nan, -1.5] + [-2.0] * 14, [-1000.0] + [-3.0] * 17], dtype=np.float64)
        zs_bad = post_mod.safe_zscore_rows(bad_mat, floor_gap=20.0)
        assert np.isfinite(zs_bad).all() and abs(float(zs_bad.mean())) < 1e-6

        # Multi-threaded worker no_grad test (mirrors Kaggle 2x T4 ThreadPoolExecutor)
        lin_grad = torch.nn.Linear(4, 2)
        assert lin_grad.weight.requires_grad
        def _mt_worker(rep_idx, val):
            assert not torch.is_grad_enabled(), "Worker thread must run under torch.no_grad()"
            return lin_grad(torch.ones(1, 4) * val).cpu().numpy()
        mt_res, mt_ab = post_mod._run_chunks_on_replicas([1.0, 2.0, 3.0, 4.0], _mt_worker, [None, None])
        assert not mt_ab and len(mt_res) == 4 and all(np.isfinite(arr).all() for _, arr in mt_res)
        print("  Multi-thread torch.no_grad() check passed 100%.")

        tr_df = pd.read_csv(TRAIN_PATH, dtype={"id": str})
        labels = sorted(tr_df["model"].unique())
        mock_te = tr_df[tr_df["prompt_id"].isin(tr_df["prompt_id"].unique()[:3])].reset_index(drop=True)
        n_m = len(mock_te)
        rng = np.random.default_rng(17)
        base_lp = rng.normal(size=(n_m, 18)) * 2.0; base_lp -= _lse(base_lp, axis=1, keepdims=True)
        refined_lp = rng.normal(size=(n_m, 18)) * 2.0; refined_lp -= _lse(refined_lp, axis=1, keepdims=True)
        _post = base_lp.copy(); _post[:8, labels.index("glm-5.3")] += 5.0; _post -= _lse(_post, axis=1, keepdims=True)
        _glm_m = np.isin(np.asarray(labels)[_post.argmax(1)], ["glm-5.3", "glm-5.3-flash"])
        cur_on = np.asarray(labels)[_post.argmax(1)]
        for i in range(n_m):
            if not _glm_m[i]: cur_on[i] = labels[int(refined_lp[i].argmax())]
        buf_on = _io.StringIO()
        with _redir(buf_on):
            Z_on = post_mod.reconstruct_exact_post_v1_lp(refined_lp, base_lp, _post, {"status": "applied"}, _glm_m, _glm_m, None, None, labels, cur_on)
        assert "tie-break" not in buf_on.getvalue()
        P_on = post_mod.safe_fuse_post_v1(Z_on, rng.normal(size=(n_m, 18)) * 0.2, _glm_m, w_ens=0.26, max_flip_rate=0.25)
        assert np.array_equal(P_on[_glm_m].argmax(1), Z_on[_glm_m].argmax(1))

        # Exact V1=OFF mirror of Cell 30 (GLM rows keep base_lp, non-GLM use refined_lp, 0 tie-breaks!)
        _base_off = base_lp.copy(); _base_off[:8, labels.index("glm-5.3")] += 5.0; _base_off -= _lse(_base_off, axis=1, keepdims=True)
        _ref_off = refined_lp.copy(); _ref_off[:4, labels.index("claude-fable-5")] += 6.0; _ref_off -= _lse(_ref_off, axis=1, keepdims=True)
        _base_glm_off = np.isin(np.asarray(labels)[_base_off.argmax(1)], ["glm-5.3", "glm-5.3-flash"])
        cur_off = np.asarray(labels)[np.where(_base_glm_off, _base_off.argmax(1), _ref_off.argmax(1))]
        buf_off = _io.StringIO()
        with _redir(buf_off):
            Z_off = post_mod.reconstruct_exact_post_v1_lp(_ref_off, _base_off, None, {}, np.zeros(n_m, dtype=bool), _base_glm_off, None, None, labels, cur_off)
        assert "tie-break" not in buf_off.getvalue(), f"Unexpected tie-break under V1=OFF Cell 30 rule: {buf_off.getvalue()}"
        P_off = post_mod.safe_fuse_post_v1(Z_off, rng.normal(size=(n_m, 18)) * 0.2, np.zeros(n_m, dtype=bool), w_ens=0.42, max_flip_rate=0.40)
        assert np.isfinite(P_off).all() and np.allclose(P_off.sum(1), 1.0)

        # Tight deadline cutoff test: fold_list=[0, 1, 2] with tight deadline stops cleanly after fold 0
        deb_dir = str(DS_DIR / "pristine_deberta_v3_large")
        sub_t = mock_te["text"].fillna("").astype(str).tolist()[:8]
        sub_cl = np.zeros(len(sub_t), dtype=np.int32)
        dp_dl, dc_dl = post_mod.score_deberta_multires(
            deb_dir, DS_DIR / "adapters/deberta_v3_multires", sub_t, labels,
            clusters=sub_cl, fold_list=[0, 1, 2], batch_size=8, deadline=time.time() + 145.0,
        )
        assert dp_dl is not None and dc_dl is not None and dp_dl.shape == (8, 18) and np.isfinite(dp_dl).all()

        # End-to-end run_post_v1_fusion + live GPU smoke check under V1=OFF
        t_e2e = time.time()
        P_e2e = post_mod.run_post_v1_fusion(
            Z_off, labels, np.zeros(n_m, dtype=bool), str(TRAIN_PATH), mock_te, time.time(),
            v1_applied=False, manifest_override=str(DS_DIR / "sprint85_v4_manifest.json"), deb_fold_list=[0], run_llms=False,
        )
        dt_e2e = time.time() - t_e2e
        assert P_e2e.shape == (n_m, 18) and np.isfinite(P_e2e).all() and np.allclose(P_e2e.sum(1), 1.0)
        assert dt_e2e < 400.0, f"54-row E2E too slow: {dt_e2e:.1f}s"
        post_mod.run_smoke_check(tr_df, mock_te.head(3), manifest_override=str(DS_DIR / "sprint85_v4_manifest.json"))
        print(f"  All V1=ON/OFF, safe_zscore_rows, tight-deadline cutoff, and E2E fusion ({dt_e2e:.1f}s on {n_m} rows) checks passed 100%.")

        print("\n=== Verification 4: weights_only=True from_config+load_state_dict Bit-Exactness + GPU Fold-0 Parity ===")
        assert "AutoModel.from_pretrained(None" not in post_src
        m_ref = AutoModel.from_pretrained(deb_dir, torch_dtype=torch.float16, local_files_only=True).to("cuda:0").eval()
        reps_v = post_mod._instantiate_deberta_replicas(deb_dir, max_gpus=1)
        m_safe = reps_v[0][0]
        test_ids = torch.tensor([[1, 280, 455, 1920, 2]], device="cuda:0")
        test_am = torch.ones_like(test_ids)
        with torch.no_grad():
            max_abs = float((m_ref(input_ids=test_ids, attention_mask=test_am).last_hidden_state.float() - m_safe(input_ids=test_ids, attention_mask=test_am).last_hidden_state.float()).abs().max().item())
        del m_ref
        post_mod._cleanup_deberta_replicas(reps_v)
        print(f"  weights_only=True from_config+load_state_dict bit-exactness: max_abs_diff={max_abs:.1f}")
        assert max_abs == 0.0

        sp0 = json.loads((SPLIT_DIR / "fold0/split.json").read_text())
        va0 = np.array(sp0["validation_rows"], dtype=np.int64)
        va_texts = [tr_df["text"].fillna("").astype(str).iat[i] for i in va0]
        va_prompts = tr_df["prompt_id"].iloc[va0].to_numpy()
        cl0 = pd.factorize(va_prompts)[0].astype(np.int32)

        deb_p, _ = post_mod.score_deberta_multires(deb_dir, DS_DIR / "adapters/deberta_v3_multires", va_texts, labels, clusters=cl0, fold_list=[0], batch_size=16)
        oof_d = np.load(CKPT_DIR / "deberta_v3_multires/oof.npz", allow_pickle=True)
        perm_d = [[str(x) for x in oof_d["labels"]].index(l) for l in labels]
        ref_deb = oof_d["plain"][va0][:, perm_d]; ref_deb = ref_deb - _lse(ref_deb, axis=1, keepdims=True)
        corr_deb = float(np.corrcoef(deb_p.ravel(), ref_deb.ravel())[0, 1])
        agree_deb = float((deb_p.argmax(1) == ref_deb.argmax(1)).mean())
        print(f"  deberta_v3_multires fold0 parity: corr={corr_deb:.6f} | agree={agree_deb:.4f}")
        assert corr_deb > 0.999 and agree_deb >= 0.95

        emb_va0 = np.load(QEMB_PATH).astype(np.float32)[va0]
        emb_va0 /= np.maximum(np.linalg.norm(emb_va0, axis=1, keepdims=True), 1e-9)
        cl_q0 = post_mod.capped_agglo_fast(emb_va0 @ emb_va0.T, cap=18, thr=0.70)
        pos_sub = np.where(np.isin(cl_q0, [0, 1, 2]))[0]
        pr_lg = post_mod.score_deberta_pairwise(deb_dir, DS_DIR / "adapters/deberta_pairwise_sib", [va_texts[i] for i in pos_sub], labels, clusters=cl_q0[pos_sub], fold_list=[0], max_partners=18, batch_size=8)
        pz0 = np.load(CKPT_DIR / "deberta_pairwise_sib/fold0/oof_fold.npz", allow_pickle=True)
        ref_pr = pz0["va_lg"][pos_sub] - _lse(pz0["va_lg"][pos_sub], axis=1, keepdims=True)
        corr_pr = float(np.corrcoef(pr_lg.ravel(), ref_pr.ravel())[0, 1])
        agree_pr = float((pr_lg.argmax(1) == ref_pr.argmax(1)).mean())
        print(f"  deberta_pairwise_sib fold0 parity: corr={corr_pr:.6f} | agree={agree_pr:.4f}")
        assert corr_pr > 0.999 and agree_pr >= 0.95


def main():
    t0 = time.time()
    build_v5_notebook()
    verify_v5()
    benchmark_v5_oof()
    print(f"\nAll Sprint-85 v5 build, verifications & OOF benchmarks completed in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
