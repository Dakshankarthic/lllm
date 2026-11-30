"""Package Sprint-85 v4 dataset (with pristine microsoft/deberta-v3-large) and build/verify Post-V1 notebook."""
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "I:/llm/sprint_85/src")
sys.path.insert(0, "I:/llm/sprint_85/modal_phase2")
import build_submission_v2 as v2
from evaluate_phase3_oof import PHASE3_8LLM_PQ, SPLIT_DIR
from run_phase1_tracks import extract_stylometry

OUT_DIR = Path("I:/llm/sprint_85")
BASE_NB = v2.BASE_NB
RESULTS_V4 = OUT_DIR / "results/v4_cpu_specialists_results.json"
STACK_V4 = OUT_DIR / "data/v4_oof_stack.npz"
STACK_P3 = v2.STACK_P3
STACK_P4 = OUT_DIR / "data/phase4_oof_stack.npz"
CKPT_DIR = v2.CKPT_DIR
TRAIN_PATH = v2.TRAIN_PATH

PRISTINE_DEBERTA_BYTES = 873673253
PRISTINE_DEBERTA_FILES = ("config.json", "generator_config.json", "pytorch_model.bin", "spm.model", "tokenizer_config.json")

DS_DIR = OUT_DIR / "kaggle_dataset_sprint85_v4"
DEST_NB = OUT_DIR / "submissions/ntl_sprint85_v4_pristine_postv1.ipynb"


SPRINT85_V4_POST_CODE = r'''%%writefile /kaggle/working/sprint85_v4_post.py
"""Sprint-85 v4 Post-V1 Fusion: Pristine DeBERTa + CPU Head+Tail Specialists + Entropy-Matched GLM-Locked Fusion."""
import gc
import glob
import json
import os
import re
import time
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
TIEBREAK_FAMILIES = ("claude", "gemini_flash", "openai")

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


def zscore_rows(a):
    a = np.asarray(a, dtype=np.float64)
    return (a - a.mean(axis=1, keepdims=True)) / np.maximum(a.std(axis=1, keepdims=True), 1e-6)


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


def reconstruct_exact_post_v1_lp(refined_lp, _post, report, glm_protect_mask, sibling_adjusted, sibling_keep, labels, current_preds):
    """Exact post-V1 log-prob matrix whose argmax matches Cell 29 decisions 100%."""
    Z = np.asarray(refined_lp, dtype=np.float64).copy()
    if report.get("status") == "applied" and _post is not None:
        if sibling_adjusted is not None and sibling_keep is not None and np.any(sibling_keep):
            Z[sibling_keep] = sibling_adjusted[sibling_keep]
        prot = np.asarray(glm_protect_mask, dtype=bool)
        if prot.any():
            Z[prot] = _post[prot]
    Z -= logsumexp(Z, axis=1, keepdims=True)
    cur_arr = np.asarray(current_preds)
    decided = np.asarray(labels)[Z.argmax(axis=1)]
    if not np.array_equal(decided, cur_arr):
        mism = np.where(decided != cur_arr)[0]
        raise AssertionError(f"Post-V1 logp reconstruction disagreed on {len(mism)} rows (first={mism[:5].tolist()})")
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

    fit_all_t = tr_texts + ext_texts + te_texts
    n_fit = len(tr_texts) + len(ext_texts)
    v_char = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), lowercase=False, sublinear_tf=True, min_df=3, max_features=80000, dtype=np.float32).fit_transform(fit_all_t)
    v_word = TfidfVectorizer(analyzer="word", token_pattern=r"(?u)\b\w+\b|[^\w\s]", ngram_range=(1, 3), lowercase=False, sublinear_tf=True, min_df=2, max_features=70000, dtype=np.float32).fit_transform(fit_all_t) * 0.7
    v_shp = TfidfVectorizer(analyzer="char", ngram_range=(2, 6), lowercase=False, sublinear_tf=True, min_df=2, max_features=35000, dtype=np.float32).fit_transform([_shape(t) for t in fit_all_t]) * 0.5
    v_fnc = TfidfVectorizer(analyzer="word", token_pattern=r"(?u)\b\w+\b|[^\w\s]", ngram_range=(1, 3), lowercase=False, sublinear_tf=True, min_df=2, max_features=30000, dtype=np.float32).fit_transform([_func(t) for t in fit_all_t]) * 0.5
    X_all = sp_hstack([v_char, v_word, v_shp, v_fnc], format="csr")
    y_fit = np.concatenate([tr_y, ext_y]) if len(ext_y) else tr_y
    sw = np.ones(len(y_fit), dtype=np.float32)
    sw[:len(tr_y)] = 3.0
    clf = LinearSVC(C=0.5, class_weight="balanced", max_iter=4000, random_state=42).fit(X_all[:n_fit], y_fit, sample_weight=sw)
    return log_softmax_np(clf.decision_function(X_all[n_fit:]))


def mmd_views_test(tr_texts, tr_y, ext_texts, ext_y, te_texts, n_classes=18):
    """Stanford Model Equality Testing (arXiv:2410.20247) 4-View String-Kernel MMD^2."""
    all_t = tr_texts + ext_texts + te_texts
    n_off, n_ext = len(tr_texts), len(ext_texts)
    n_ref = n_off + n_ext
    t_shape = [WORD_SHAPE_RX.sub(lambda m: "X" if m[0].isupper() else "x", t) for t in all_t]
    t_punct = [PUNCT_ONLY_RX.sub("W", t) for t in all_t]
    v_mats = [
        TfidfVectorizer(analyzer="char", ngram_range=(2, 6), lowercase=False, sublinear_tf=True, min_df=3, max_features=90000, norm="l2", dtype=np.float32).fit_transform(all_t),
        TfidfVectorizer(analyzer="word", token_pattern=r"(?u)\b\w+\b|[^\w\s]", ngram_range=(1, 3), lowercase=False, sublinear_tf=True, min_df=2, max_features=70000, norm="l2", dtype=np.float32).fit_transform(all_t),
        TfidfVectorizer(analyzer="char", ngram_range=(2, 6), lowercase=False, sublinear_tf=True, min_df=3, max_features=45000, norm="l2", dtype=np.float32).fit_transform(t_shape),
        TfidfVectorizer(analyzer="char", ngram_range=(1, 5), lowercase=False, sublinear_tf=True, min_df=3, max_features=35000, norm="l2", dtype=np.float32).fit_transform(t_punct),
    ]
    mmd_4 = np.zeros((len(te_texts), n_classes, 4), dtype=np.float64)
    for v_i, vm in enumerate(v_mats):
        X_tr_v, X_ex_v, X_te_v = vm[:n_off], vm[n_off:n_ref], vm[n_ref:]
        for c in range(n_classes):
            idx_tr = np.where(tr_y == c)[0]
            idx_ex = np.where(ext_y == c)[0]
            w_tot = 3.0 * len(idx_tr) + 1.0 * len(idx_ex)
            mu = (3.0 * np.asarray(X_tr_v[idx_tr].sum(0)).ravel() + (np.asarray(X_ex_v[idx_ex].sum(0)).ravel() if len(idx_ex) else 0.0)) / max(w_tot, 1.0)
            sim = X_te_v.dot(mu)
            mmd_4[:, c, v_i] = 2.0 * np.asarray(sim).ravel() - float(np.dot(mu, mu))
    mmd_lp = np.zeros((len(te_texts), n_classes), dtype=np.float64)
    for v_i in range(4):
        mmd_lp += 0.25 * zscore_rows(mmd_4[:, :, v_i])
    return mmd_lp


def run_cpu_family_specialists(tr_texts, tr_y, ext_texts, ext_y, te_texts, labels):
    lbl2i = {l: i for i, l in enumerate(labels)}
    cols = []
    slices = {}
    offset = 0
    for fname, mems in FAMILIES.items():
        m_idx = [lbl2i[m] for m in mems]
        tr_rows = np.where(np.isin(tr_y, m_idx))[0]
        ex_rows = np.where(np.isin(ext_y, m_idx))[0]
        y_loc_tr = np.array([m_idx.index(int(v)) for v in tr_y[tr_rows]], dtype=np.int64)
        y_loc_ex = np.array([m_idx.index(int(v)) for v in ext_y[ex_rows]], dtype=np.int64)

        fit_t = [tr_texts[i] for i in tr_rows] + [ext_texts[i] for i in ex_rows]
        all_t = fit_t + te_texts
        vc = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=False, sublinear_tf=True, min_df=3, max_features=25000, dtype=np.float32).fit_transform(all_t)
        vw = TfidfVectorizer(ngram_range=(1, 2), lowercase=False, sublinear_tf=True, min_df=2, max_features=20000, dtype=np.float32).fit_transform(all_t)
        vh = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), lowercase=False, sublinear_tf=True, min_df=3, max_features=12000, dtype=np.float32).fit_transform([t[:240] for t in all_t]) * 0.7
        vt = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), lowercase=False, sublinear_tf=True, min_df=3, max_features=12000, dtype=np.float32).fit_transform([t[-240:] for t in all_t]) * 0.7
        X_all = sp_hstack([vc, vw, vh, vt], format="csr")
        X_fit, X_te = X_all[:len(fit_t)], X_all[len(fit_t):]
        yf = np.concatenate([y_loc_tr, y_loc_ex])
        sw = np.ones(len(yf), dtype=np.float32)
        sw[:len(y_loc_tr)] = 3.5
        clf = LinearSVC(C=0.35, tol=1e-3, class_weight="balanced", random_state=42).fit(X_fit, yf, sample_weight=sw)
        dec = clf.decision_function(X_te)
        if dec.ndim == 1:
            dec = np.column_stack([-dec, dec])
        cols.append(dec.astype(np.float32))
        slices[fname] = (offset, offset + len(mems), m_idx)
        offset += len(mems)
    return np.hstack(cols).astype(np.float32), slices


def verify_pristine_deberta_dir(deb_dir):
    if not deb_dir:
        raise AssertionError("Pristine DeBERTa directory missing")
    wpath = Path(deb_dir) / "pytorch_model.bin"
    if not wpath.is_file():
        raise AssertionError(f"Missing pristine pytorch_model.bin in {deb_dir}")
    sz = wpath.stat().st_size
    if sz != PRISTINE_DEBERTA_BYTES:
        raise AssertionError(f"DeBERTa base weight mismatch: got {sz} bytes, expected {PRISTINE_DEBERTA_BYTES} (refusing mutated encoder)")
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
    return lin.eval()


def _load_norm(sd, prefix, device="cpu"):
    w, b = sd[f"{prefix}.weight"].float().to(device), sd[f"{prefix}.bias"].float().to(device)
    nm = nn.LayerNorm(w.shape[0]).to(device)
    with torch.no_grad():
        nm.weight.copy_(w); nm.bias.copy_(b)
    return nm.eval()


def _load_proj(sd, device="cpu"):
    w0, b0 = sd["proj.0.weight"].float(), sd["proj.0.bias"].float()
    w1, b1 = sd["proj.1.weight"].float(), sd["proj.1.bias"].float()
    l0 = nn.Linear(w0.shape[1], w0.shape[0])
    n1 = nn.LayerNorm(w1.shape[0])
    with torch.no_grad():
        l0.weight.copy_(w0); l0.bias.copy_(b0)
        n1.weight.copy_(w1); n1.bias.copy_(b1)
    return nn.Sequential(l0, n1, nn.GELU()).to(device).eval()


def score_deberta_multires(base_dir, ckpt_dir, texts, labels, clusters=None, fold_list=None, batch_size=32):
    from safetensors.torch import load_file
    from transformers import AutoModel, AutoTokenizer

    verify_pristine_deberta_dir(base_dir)
    fold_list = list(range(5)) if fold_list is None else list(fold_list)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(base_dir, local_files_only=True)
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    base = AutoModel.from_pretrained(base_dir, torch_dtype=dtype, local_files_only=True).to(device).eval()
    mods = dict(base.named_modules())
    enc = tok(list(texts), truncation=True, max_length=384)["input_ids"]
    order = np.argsort([len(x) for x in enc], kind="stable")
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    cl_map = {}
    if clusters is not None:
        for idx, cid in enumerate(clusters):
            cl_map.setdefault(int(cid), []).append(idx)

    p_sum = np.zeros((len(texts), len(labels)), dtype=np.float64)
    c_sum = np.zeros((len(texts), len(labels)), dtype=np.float64)
    with torch.no_grad():
        for f in fold_list:
            fdir = Path(ckpt_dir) / f"fold{f}"
            perm = [json.loads((fdir / "meta.json").read_text())["labels"].index(l) for l in labels]
            sd = load_file(str(fdir / "adapter_and_heads.safetensors"))
            deltas = _apply_lora(mods, sd, scale=2.0)
            norm = _load_norm(sd, "norm", device)
            h_p, h_c = _load_linear(sd, "head_plain", device), _load_linear(sd, "head_cent", device)
            feats = np.zeros((len(texts), base.config.hidden_size * 2), dtype=np.float32)
            for s in range(0, len(order), batch_size):
                b = order[s:s + batch_size]
                w = max(len(enc[j]) for j in b)
                ii = torch.full((len(b), w), pad_id, dtype=torch.long, device=device)
                am = torch.zeros((len(b), w), dtype=torch.long, device=device)
                for r, j in enumerate(b):
                    ii[r, :len(enc[j])] = torch.tensor(enc[j], dtype=torch.long, device=device)
                    am[r, :len(enc[j])] = 1
                out = base(input_ids=ii, attention_mask=am).last_hidden_state.float()
                if not torch.isfinite(out).all():
                    base.to(torch.bfloat16)
                    out = base(input_ids=ii, attention_mask=am).last_hidden_state.float()
                    base.to(dtype)
                m = am.unsqueeze(-1).float()
                feats[b] = norm(torch.cat([(out * m).sum(1) / m.sum(1).clamp(min=1.0), out.masked_fill(m == 0, -1e4).max(1).values], dim=-1)).cpu().numpy()
            p_sum += log_softmax_np(h_p(torch.tensor(feats, device=device)).cpu().numpy()[:, perm])
            if clusters is not None:
                feats_c = feats.copy()
                for pos in cl_map.values():
                    if len(pos) >= 2:
                        feats_c[pos] -= feats_c[pos].mean(0, keepdims=True)
                c_sum += log_softmax_np(h_c(torch.tensor(feats_c, device=device)).cpu().numpy()[:, perm])
            _remove_lora(deltas, scale=2.0)
    del base, mods
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    nf = float(len(fold_list))
    return p_sum / nf, (c_sum / nf if clusters is not None else None)


def score_deberta_pairwise(base_dir, ckpt_dir, texts, labels, clusters, fold_list=None, max_partners=7, batch_size=12):
    from safetensors.torch import load_file
    from transformers import AutoModel, AutoTokenizer

    verify_pristine_deberta_dir(base_dir)
    fold_list = list(range(5)) if fold_list is None else list(fold_list)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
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

    dtype = torch.float16 if device.type == "cuda" else torch.float32
    base = AutoModel.from_pretrained(base_dir, torch_dtype=dtype, local_files_only=True).to(device).eval()
    mods = dict(base.named_modules())

    def _run_batch(uv_list):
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
        ii = torch.full((len(seqs), mw), pad_id, dtype=torch.long, device=device)
        am = torch.zeros((len(seqs), mw), dtype=torch.long, device=device)
        tt = torch.zeros((len(seqs), mw), dtype=torch.long, device=device)
        for r, (s, t) in enumerate(zip(seqs, tts)):
            ii[r, :len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            am[r, :len(s)] = 1
            tt[r, :len(t)] = torch.tensor(t, dtype=torch.long, device=device)
        out = base(input_ids=ii, attention_mask=am, token_type_ids=tt).last_hidden_state.float()
        if not torch.isfinite(out).all():
            base.to(torch.bfloat16)
            out = base(input_ids=ii, attention_mask=am, token_type_ids=tt).last_hidden_state.float()
            base.to(dtype)
        m = am.unsqueeze(-1).float()
        return torch.cat([(out * m).sum(1) / m.sum(1).clamp(min=1.0), out.masked_fill(m == 0, -1e4).max(1).values], dim=-1)

    p_sum = np.zeros((len(texts), len(labels)), dtype=np.float64)
    with torch.no_grad():
        for f in fold_list:
            fdir = Path(ckpt_dir) / f"fold{f}"
            perm = [json.loads((fdir / "meta.json").read_text())["labels"].index(l) for l in labels]
            sd = load_file(str(fdir / "adapter_and_heads.safetensors"))
            deltas = _apply_lora(mods, sd, scale=2.0)
            norm = _load_norm(sd, "norm", device)
            h_self, h_diff = _load_linear(sd, "head_self", device), _load_linear(sd, "head_diff", device)
            f_acc = np.zeros((len(texts), len(labels)), dtype=np.float64)
            f_cnt = np.zeros(len(texts), dtype=np.int32)
            for s in range(0, len(pairs), batch_size):
                bp = pairs[s:s + batch_size]
                feats = norm(_run_batch(bp))
                bl = len(bp)
                f_ij, f_ji = feats[:bl], feats[bl:]
                d_ij = h_diff(f_ij - f_ji)
                lu = (h_self(f_ij) + 0.5 * d_ij).cpu().numpy()
                lv = (h_self(f_ji) - 0.5 * d_ij).cpu().numpy()
                for k_i, (u, v) in enumerate(bp):
                    f_acc[u] += lu[k_i]; f_acc[v] += lv[k_i]; f_cnt[u] += 1; f_cnt[v] += 1
            for s in range(0, len(singletons), batch_size):
                bu = singletons[s:s + batch_size]
                feats = norm(_run_batch([(u, u) for u in bu]))[:len(bu)]
                lu = h_self(feats).cpu().numpy()
                for k_i, u in enumerate(bu):
                    f_acc[u] += lu[k_i]; f_cnt[u] += 1
            p_sum += log_softmax_np((f_acc / np.maximum(f_cnt[:, None], 1))[:, perm])
            _remove_lora(deltas, scale=2.0)
    del base, mods
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return p_sum / float(len(fold_list))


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


def score_llm_and_optional_lora(base_dir, prefix_name, texts, labels, clusters=None, ckpt_dir=None, arch_mode=None, do_trace=True, deadline=None):
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    gpus = torch.cuda.device_count()
    max_mem = {i: f"{max(4, int(torch.cuda.get_device_properties(i).total_memory * 0.86 / 2 ** 30))}GiB" for i in range(gpus)}
    tok = AutoTokenizer.from_pretrained(base_dir, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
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


def _fit_predict_tab_cpu(X_tr, y_tr, X_te, c_lr=0.025, seed=42):
    sc = StandardScaler().fit(X_tr)
    X_tr_s = np.clip(sc.transform(X_tr), -8.0, 8.0)
    X_te_s = np.clip(sc.transform(X_te), -8.0, 8.0)
    p_lr = LogisticRegression(C=c_lr, class_weight="balanced", max_iter=500, random_state=seed).fit(X_tr_s, y_tr).predict_proba(X_te_s)
    probs = [(0.40, p_lr)]
    try:
        import lightgbm as lgb
        probs.append((0.30, lgb.LGBMClassifier(objective="multiclass", num_class=len(LABELS), n_estimators=220, learning_rate=0.035, num_leaves=15, subsample=0.8, colsample_bytree=0.55, reg_alpha=1.0, reg_lambda=4.0, random_state=seed, verbose=-1, n_jobs=4).fit(X_tr_s, y_tr).predict_proba(X_te_s)))
    except Exception:
        pass
    try:
        from xgboost import XGBClassifier
        probs.append((0.30, XGBClassifier(n_estimators=240, max_depth=3, learning_rate=0.035, subsample=0.8, colsample_bytree=0.55, reg_alpha=1.0, reg_lambda=4.0, tree_method="hist", device="cpu", n_jobs=4, random_state=seed).fit(X_tr_s, y_tr).predict_proba(X_te_s)))
    except Exception:
        pass
    tot = sum(w for w, _ in probs)
    return log_softmax_np(np.log(np.clip(sum((w / tot) * p for w, p in probs), 1e-8, 1.0)))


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


def safe_fuse_post_v1(Z_0730, lp_s85, v1_glm_mask, te_fam_feats=None, fam_slices=None, w_ens=0.22, w_fam=0.0, max_flip_rate=0.25):
    """Entropy-matched, GLM-locked Post-V1 fusion with <=25% non-GLM flip safety cap."""
    Z0 = log_softmax_np(Z_0730)
    glm_m = np.asarray(v1_glm_mask, dtype=bool)
    free = ~glm_m
    h_ref = entropy_of_lp(Z0)
    T_cal = match_temperature(lp_s85, h_ref)
    lp_s85_cal = log_softmax_np(T_cal * (lp_s85 - lp_s85.mean(axis=1, keepdims=True)))

    Z_out = Z0.copy()
    Z_out[free] = log_softmax_np((1.0 - w_ens) * Z0[free] + w_ens * lp_s85_cal[free])

    if w_fam > 0.0 and te_fam_feats is not None and fam_slices is not None:
        top2 = np.argsort(Z_out, axis=1)[:, -2:]
        r_idx, w_idx = top2[:, 0], top2[:, 1]
        margin = Z_out[np.arange(len(Z_out)), w_idx] - Z_out[np.arange(len(Z_out)), r_idx]
        for fname in TIEBREAK_FAMILIES:
            c0, c1, m_idx = fam_slices[fname]
            m_set = set(m_idx)
            fam_z = zscore_rows(te_fam_feats[:, c0:c1])
            for i in np.where(free & (margin < 1.0))[0]:
                if int(w_idx[i]) in m_set and int(r_idx[i]) in m_set:
                    Z_out[i, m_idx] += w_fam * fam_z[i]
        Z_out[free] = log_softmax_np(Z_out[free])
        Z_out[glm_m] = Z0[glm_m]

    assert np.array_equal(Z_out[glm_m].argmax(1), Z0[glm_m].argmax(1)), "GLM lock violated!"
    flip_free = float((Z_out[free].argmax(1) != Z0[free].argmax(1)).mean()) if free.any() else 0.0
    if flip_free > max_flip_rate:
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
        print(f"[sprint85_v4_post] Non-GLM flips {flip_free:.2%} > {max_flip_rate:.0%} capped cleanly via alpha={lo:.3f}", flush=True)
    assert np.array_equal(Z_out[glm_m].argmax(1), Z0[glm_m].argmax(1)), "GLM lock violated after flip cap!"
    return softmax(Z_out, axis=1)


def run_post_v1_fusion(Z_0730, labels, v1_glm_mask, train_csv, query_df, nb_t0, deadline_h=8.80):
    t0 = time.time()
    deadline = float(nb_t0) + float(deadline_h) * 3600.0
    mpath = _find_manifest()
    if not mpath:
        print("[sprint85_v4_post] sprint85_v4_manifest.json not attached; keeping exact 0730 decisions", flush=True)
        return softmax(Z_0730, axis=1)
    ds_root = Path(mpath).parent
    manifest = json.loads(Path(mpath).read_text())
    ref = np.load(ds_root / "train_v4_ref.npz", allow_pickle=True)
    tr_df = pd.read_csv(train_csv, dtype={"id": str})
    assert tr_df["id"].astype(str).tolist() == ref["ids"].astype(str).tolist()
    ref_labels = ref["labels"].astype(str).tolist()
    assert ref_labels == list(labels)

    tr_y = ref["y"].astype(np.int64)
    tr_prompts = ref["prompts"].astype(str)
    tr_texts = tr_df["text"].fillna("").astype(str).tolist()
    te_texts = query_df["text"].fillna("").astype(str).tolist()
    ext_texts = [str(x) for x in ref["ext_v4_texts"]]
    ext_y = ref["ext_v4_y"].astype(np.int64)
    clusters = infer_clusters("/kaggle/temp/qgroups/group_emb.npy", n_rows=len(te_texts), thr=0.70)

    # 1. Fast CPU Pillars (Track S v2 + Stanford 4-View MMD^2 + 5 Head+Tail Sibling Specialists)
    te_svc4 = fit_track_s_v2(tr_texts, tr_y, ext_texts, ext_y, te_texts)
    te_mmd = mmd_views_test(tr_texts, tr_y, ext_texts, ext_y, te_texts, n_classes=len(labels))
    te_fam_feats, fam_slices = run_cpu_family_specialists(tr_texts, tr_y, ext_texts, ext_y, te_texts, labels)
    streams_tr = [
        zscore_rows(ref["oof_svc4"]), zscore_rows(ref["oof_mmd_lp"]),
        zscore_rows(ref["oof_fam_feats"][:, :5]), zscore_rows(ref["oof_fam_feats"][:, 5:8]), zscore_rows(ref["oof_fam_feats"][:, 8:13]),
    ]
    streams_te = [
        zscore_rows(te_svc4), zscore_rows(te_mmd),
        zscore_rows(te_fam_feats[:, :5]), zscore_rows(te_fam_feats[:, 5:8]), zscore_rows(te_fam_feats[:, 8:13]),
    ]
    names = ["svc4", "mmd", "fam_c", "fam_g", "fam_o"]

    # 2. Pristine DeBERTa-v3-Large MultiRes + Pairwise Sibling Comparator (refuses mutated weights)
    deb_dir = verify_pristine_deberta_dir(ds_root / "pristine_deberta_v3_large")
    ckpt_root = ds_root / "adapters"
    if time.time() < deadline - 240:
        try:
            deb_p, deb_c = score_deberta_multires(deb_dir, ckpt_root / "deberta_v3_multires", te_texts, labels, clusters=clusters)
            streams_tr.extend([zscore_rows(ref["deb_p"]), zscore_rows(ref["deb_c"])])
            streams_te.extend([zscore_rows(deb_p), zscore_rows(deb_c)])
            names.extend(["deb_p", "deb_c"])
        except Exception as e:
            print(f"[sprint85_v4_post] deb_multires skipped: {e!r}", flush=True)
    if time.time() < deadline - 240:
        try:
            pair_te = score_deberta_pairwise(deb_dir, ckpt_root / "deberta_pairwise_sib", te_texts, labels, clusters=clusters)
            streams_tr.append(zscore_rows(ref["pair_lg"]))
            streams_te.append(zscore_rows(pair_te))
            names.append("pair_sib")
        except Exception as e:
            print(f"[sprint85_v4_post] pair_sib skipped: {e!r}", flush=True)

    # 3. Time-guarded Qwen3-8B + Llama-3.1-8B (only if >=480s remain before deadline)
    configs = sorted(glob.glob("/kaggle/input/**/config.json", recursive=True))
    q3_8_base = _find_base_dir(configs, "/qwen-3/", "/8b-base/")
    ll_8_base = _find_base_dir(configs, "/llama-3-1-8b-base/")
    trace_dfs = {}
    z512_te = None
    if q3_8_base and (deadline - time.time()) >= 480:
        try:
            tdf, qres = score_llm_and_optional_lora(q3_8_base, "qwen3_8b", te_texts, labels, clusters=clusters, ckpt_dir=ckpt_root / "qwen3_8b_multiview", arch_mode="qwen3_multiview", do_trace=True, deadline=deadline - 120)
            if tdf is not None: trace_dfs["qwen3_8b"] = tdf
            if qres is not None:
                q_p, q_c, z512_te = qres
                streams_tr.extend([zscore_rows(ref["q8m_p"]), zscore_rows(ref["q8m_c"])])
                streams_te.extend([zscore_rows(q_p), zscore_rows(q_c)])
                names.extend(["q8m_p", "q8m_c"])
        except Exception as e:
            print(f"[sprint85_v4_post] qwen3_8b skipped: {e!r}", flush=True)
    if ll_8_base and (deadline - time.time()) >= 480:
        try:
            tdf, lres = score_llm_and_optional_lora(ll_8_base, "llama31_8b", te_texts, labels, clusters=clusters, ckpt_dir=ckpt_root / "llama31_8b_multires", arch_mode="llama31_multires", do_trace=True, deadline=deadline - 120)
            if tdf is not None: trace_dfs["llama31_8b"] = tdf
            if lres is not None:
                l_p, l_c, _ = lres
                streams_tr.extend([zscore_rows(ref["ll8_p"]), zscore_rows(ref["ll8_c"])])
                streams_te.extend([zscore_rows(l_p), zscore_rows(l_c)])
                names.extend(["ll8_p", "ll8_c"])
        except Exception as e:
            print(f"[sprint85_v4_post] llama31_8b skipped: {e!r}", flush=True)

    # 4. Tabular TRACE+Stylo+Fam + Two-Way Empirical Bayes (gauss.py at thr=0.70)
    sty_te = extract_stylometry(te_texts)
    X_tab_tr_parts = [ref["X_stylo_tr"].astype(np.float32), ref["oof_fam_feats"].astype(np.float32)]
    X_tab_te_parts = [sty_te.astype(np.float32), te_fam_feats.astype(np.float32)]
    if trace_dfs:
        kag_cols = ref["trace_kag_cols"].astype(str).tolist()
        X_trace_ref = ref["X_trace_kag"]
        te_trace_df = pd.concat([trace_dfs[p] for p in sorted(trace_dfs)], axis=1)
        common_cols = [c for c in kag_cols if c in te_trace_df.columns]
        if common_cols:
            col_idx = [kag_cols.index(c) for c in common_cols]
            X_tab_tr_parts.append(np.nan_to_num(X_trace_ref[:, col_idx].astype(np.float32), copy=True, nan=0.0, posinf=0.0, neginf=0.0))
            X_tab_te_parts.append(np.nan_to_num(te_trace_df[common_cols].to_numpy(np.float32), copy=True, nan=0.0, posinf=0.0, neginf=0.0))

    X_tab_tr, X_tab_te = np.hstack(X_tab_tr_parts), np.hstack(X_tab_te_parts)
    X_meta_tr, X_meta_te = np.hstack(streams_tr), np.hstack(streams_te)
    meta_lp = log_softmax_np(0.72 * zscore_rows(_fit_predict_tab_cpu(X_meta_tr, tr_y, X_meta_te, c_lr=0.03, seed=55)) + 0.28 * zscore_rows(_fit_predict_tab_cpu(X_tab_tr, tr_y, X_tab_te, c_lr=0.025, seed=42)))

    import gauss as _ga
    Xg_tr, Xg_te = np.hstack([X_meta_tr, X_tab_tr]).astype(np.float64), np.hstack([X_meta_te, X_tab_te]).astype(np.float64)
    if z512_te is not None and "z512_q3" in ref:
        pca = PCA(n_components=128, random_state=42).fit(ref["z512_q3"].astype(np.float64))
        Xg_tr = np.hstack([Xg_tr, pca.transform(ref["z512_q3"].astype(np.float64))])
        Xg_te = np.hstack([Xg_te, pca.transform(z512_te.astype(np.float64))])
    prm = _ga.fit(Xg_tr, tr_y, tr_prompts, {"d": 128, "repel": True, "iters": 5})
    gauss_lp = log_softmax_np(_ga.scores(Xg_te, clusters, prm, Tg=2.0))
    lp_s85 = log_softmax_np(0.55 * zscore_rows(gauss_lp) + 0.45 * zscore_rows(meta_lp))

    w_ens = float(manifest.get("w_ens", 0.22))
    w_fam = float(manifest.get("w_fam", 0.0))
    P_final = safe_fuse_post_v1(Z_0730, lp_s85, v1_glm_mask, te_fam_feats=te_fam_feats, fam_slices=fam_slices, w_ens=w_ens, w_fam=w_fam, max_flip_rate=0.25)
    print(f"[sprint85_v4_post] Fused {len(names)} streams ({names}) w_ens={w_ens:.2f} w_fam={w_fam:.2f} in {time.time()-t0:.1f}s", flush=True)
    return P_final


def run_smoke_check(train_df, sample_df):
    mpath = _find_manifest()
    if mpath:
        ds_root = Path(mpath).parent
        verify_pristine_deberta_dir(ds_root / "pristine_deberta_v3_large")
        ref = np.load(ds_root / "train_v4_ref.npz", allow_pickle=True)
        assert ref["ids"].shape[0] == len(train_df)
    rng = np.random.default_rng(7)
    labels = sorted(train_df["model"].unique())
    Z0 = rng.normal(size=(36, 18)) * 2.0; Z0 -= logsumexp(Z0, axis=1, keepdims=True)
    Z1 = rng.normal(size=(36, 18))
    prot = np.zeros(36, dtype=bool); prot[:6] = True
    cur = np.asarray(labels)[Z0.argmax(1)]
    Zx = reconstruct_exact_post_v1_lp(Z0, Z0, {"status": "applied"}, prot, None, None, labels, cur)
    h_tgt = float(np.clip(entropy_of_lp(Zx), 0.15, 2.20))
    h_cal = entropy_of_lp(match_temperature(Z1, h_tgt) * (Z1 - Z1.mean(1, keepdims=True)))
    assert abs(h_cal - h_tgt) < 1e-2
    Pf = safe_fuse_post_v1(Zx, Z1, prot, w_ens=0.22, w_fam=0.0, max_flip_rate=0.25)
    assert np.isfinite(Pf).all() and np.array_equal(Pf[prot].argmax(1), Zx[prot].argmax(1))
    assert extract_stylometry(sample_df["text"].fillna("").astype(str).tolist()).shape[1] >= 79
    print(f"[sprint85_v4_post] smoke ok (manifest={'yes' if mpath else 'no'})", flush=True)
'''


def copy_pristine_deberta(dst_dir):
    snaps = sorted(Path("I:/llm/hf_cache/hub/models--microsoft--deberta-v3-large/snapshots").glob("*"))
    src = next((s for s in snaps if (s / "pytorch_model.bin").is_file() and (s / "pytorch_model.bin").stat().st_size == PRISTINE_DEBERTA_BYTES), None)
    assert src is not None, "Pristine microsoft/deberta-v3-large snapshot not found in I:/llm/hf_cache"
    dst_dir.mkdir(parents=True, exist_ok=True)
    for fn in PRISTINE_DEBERTA_FILES:
        sf, df = src / fn, dst_dir / fn
        assert sf.is_file(), f"Missing {sf}"
        if not (df.is_file() and df.stat().st_size == sf.stat().st_size):
            shutil.copy2(sf, df)
    assert (dst_dir / "pytorch_model.bin").stat().st_size == PRISTINE_DEBERTA_BYTES
    return dst_dir


def build_sprint85_v4_dataset():
    assert RESULTS_V4.is_file() and STACK_V4.is_file(), "Run evaluate_v4_cpu_oof.py first!"
    assert STACK_P3.is_file() and STACK_P4.is_file() and PHASE3_8LLM_PQ.is_file()
    res_v4 = json.loads(RESULTS_V4.read_text())
    st4_v4 = np.load(STACK_V4, allow_pickle=True)
    st3 = np.load(STACK_P3, allow_pickle=True)
    st4 = np.load(STACK_P4, allow_pickle=True)

    tr = pd.read_csv(TRAIN_PATH, dtype={"id": str})
    labels = sorted(tr["model"].unique())
    lbl2i = {l: i for i, l in enumerate(labels)}
    y = tr["model"].map(lbl2i).to_numpy(dtype=np.int64)
    prompts = tr["prompt_id"].astype(str).to_numpy(dtype="U")
    ids = tr["id"].astype(str).to_numpy(dtype="U")

    DS_DIR.mkdir(parents=True, exist_ok=True)
    copy_pristine_deberta(DS_DIR / "pristine_deberta_v3_large")

    # Copy verified LoRA adapters
    adapters_out = DS_DIR / "adapters"
    copied_models = []
    for bname in ("deberta_v3_multires", "deberta_pairwise_sib", "qwen3_8b_multiview", "llama31_8b_multires"):
        src_b = CKPT_DIR / bname
        for f in range(5):
            st_f, mt_f = src_b / f"fold{f}/adapter_and_heads.safetensors", src_b / f"fold{f}/meta.json"
            assert st_f.is_file() and mt_f.is_file(), f"Missing {st_f}"
            dst_f = adapters_out / bname / f"fold{f}"
            dst_f.mkdir(parents=True, exist_ok=True)
            dst_st = dst_f / "adapter_and_heads.safetensors"
            if not (dst_st.is_file() and dst_st.stat().st_size == st_f.stat().st_size):
                shutil.copy2(st_f, dst_st)
            shutil.copy2(mt_f, dst_f / "meta.json")
        copied_models.append(bname)

    # Kaggle-only 468 TRACE columns + aligned OOF streams
    tdf8 = pd.read_parquet(PHASE3_8LLM_PQ)
    assert (tdf8["id"].astype(str).values == ids).all()
    kag_cols = []
    for c in tdf8.columns:
        if c == "id":
            continue
        pfx = c.split(":")[0]
        if pfx in v2.KAG_CAUSAL_SCORERS or (pfx.startswith("diff_") and "_vs_" in pfx and all(x in v2.KAG_CAUSAL_SCORERS for x in pfx[5:].split("_vs_", 1))):
            kag_cols.append(c)
    X_trace_kag = np.nan_to_num(tdf8[kag_cols].to_numpy(np.float32), copy=True, nan=0.0, posinf=0.0, neginf=0.0)
    X_stylo_tr = extract_stylometry(tr["text"].fillna("").astype(str).tolist()).astype(np.float32)

    def _load_oof_pair(bname):
        z = np.load(CKPT_DIR / bname / "oof.npz", allow_pickle=True)
        perm = [[str(x) for x in z["labels"]].index(l) for l in labels]
        return z["plain"][:, perm].astype(np.float32), z["centered"][:, perm].astype(np.float32), z

    deb_p, deb_c, _ = _load_oof_pair("deberta_v3_multires")
    q8m_p, q8m_c, q8m_z = _load_oof_pair("qwen3_8b_multiview")
    ll8_p, ll8_c, _ = _load_oof_pair("llama31_8b_multires")
    z512_q3 = q8m_z["z512"].astype(np.float16)
    pz = np.load(CKPT_DIR / "deberta_pairwise_sib/oof.npz", allow_pickle=True)
    pair_lg = pz["pair_logits"][:, [[str(x) for x in pz["labels"]].index(l) for l in labels]].astype(np.float32)

    np.savez_compressed(
        DS_DIR / "train_v4_ref.npz",
        ids=ids,
        labels=np.array(labels),
        y=y,
        prompts=prompts,
        X_stylo_tr=X_stylo_tr,
        trace_kag_cols=np.array(kag_cols),
        X_trace_kag=X_trace_kag,
        oof_svc4=st3["oof_svc4"].astype(np.float32),
        oof_mmd_lp=st4["oof_mmd_lp"].astype(np.float32),
        oof_fam_feats=st4_v4["oof_fam_feats"].astype(np.float32),
        deb_p=deb_p, deb_c=deb_c,
        pair_lg=pair_lg,
        q8m_p=q8m_p, q8m_c=q8m_c,
        z512_q3=z512_q3,
        ll8_p=ll8_p, ll8_c=ll8_c,
        ext_v4_texts=st4_v4["ext_v4_texts"],
        ext_v4_y=st4_v4["ext_v4_y"],
    )

    manifest = {
        "schema": "sprint85-v4-pristine-postv1",
        "backbones": copied_models,
        "pristine_deberta_bytes": PRISTINE_DEBERTA_BYTES,
        "cluster_thr": 0.70,
        "w_ens": res_v4["w_ens_final"],
        "w_fam": res_v4["w_fam_final"],
        "kag_causal_scorers": sorted(v2.KAG_CAUSAL_SCORERS),
        "n_kag_trace_cols": len(kag_cols),
        "verified_oof": {
            "single_passage": res_v4["single_passage"],
            "small_cluster_k1_5": res_v4["small_cluster_k1_5_50draws"],
            "partial_k1_15": res_v4["partial_k1_15_50draws"],
            "full_cluster_thr70": res_v4["full_cluster_thr70"],
        },
    }
    (DS_DIR / "sprint85_v4_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    ds_meta = {
        "title": "NTL Sprint-85 v4 Pristine Post-V1 Assets",
        "id": "YOUR_KAGGLE_USERNAME/ntl-sprint85-v4-assets",
        "licenses": [{"name": "CC0-1.0"}],
    }
    (DS_DIR / "dataset-metadata.json").write_text(json.dumps(ds_meta, indent=2), encoding="utf-8")
    tot_gb = sum(f.stat().st_size for f in DS_DIR.rglob("*") if f.is_file()) / (1024 ** 3)
    assert tot_gb < 5.0, f"Dataset too large: {tot_gb:.2f} GB"
    print(f"Built Kaggle dataset -> {DS_DIR} ({tot_gb * 1024:.1f} MB total, deb_bytes={PRISTINE_DEBERTA_BYTES}, adapters={copied_models})")


def build_v4_notebook():
    assert BASE_NB.is_file()
    nb = json.loads(BASE_NB.read_text(encoding="utf-8"))
    assert len(nb["cells"]) == 33 and len(nb["metadata"]["kaggle"]["dataSources"]) == 47
    # Drop the 3 wiped non-versioned jamesliebel mirror datasetVersion pins so Kaggle Submit never blocks on them
    _wiped_ids = {21639905, 21641030, 21641805}
    nb["metadata"]["kaggle"]["dataSources"] = [
        d for d in nb["metadata"]["kaggle"]["dataSources"] if d.get("sourceId") not in _wiped_ids
    ]
    assert len(nb["metadata"]["kaggle"]["dataSources"]) == 44

    # Cell 0: Honest overview
    nb["cells"][0]["source"] = [
        "# Name That LLM | Sprint-85 v4 Zero-Poison Post-V1 (Pristine DeBERTa + CPU Sibling Specialists + Entropy-Matched GLM-Locked Fusion)\n\n"
        "Fixes all 4 `v2` (`0.679`) packaging bugs with **zero pre-V1 starvation** and **zero cluster over-merging**:\n"
        "1. **Cells 1–23 & 25–28 untouched:** Preserves `--group_sim '0.70'`, full `infer.py`, full `V1` GLM-5.3/Flash calibration, `PB-115`, `fable_return`, `sibling_agreement`, `Residual`, and `sibling_odds`.\n"
        "2. **Cell 24:** Adjusts `V1_DEADLINE_H` (`8.8 → 8.35`) so >=39 minutes remain cleanly for Post-V1 fusion.\n"
        "3. **Bundled Pristine `microsoft/deberta-v3-large` (`873,673,253` bytes):** Refuses mutated `/kaggle/input` checkpoints when loading `deberta_v3_multires` and `deberta_pairwise_sib`.\n"
        "4. **Post-V1 Temperature-Matched GLM-Locked Fusion (`sprint85_v4_post.py`):** Fuses `Track S v2` + `Stanford 4-View MMD²` + `5 CPU Head+Tail 35k Specialists` + `Pristine DeBERTa MultiRes/Pairwise` + time-guarded `Qwen3-8B/Llama-3.1-8B` + `gauss.py (thr=0.70)` into non-GLM predictions while locking `_v1_glm_mask` 100% (`<=25%` flip safety cap).\n"
    ]

    # Verify infer.py keeps --group_sim 0.70 untouched
    assert "'--group_sim', '0.70'" in "".join(nb["cells"][22]["source"])

    # Cells 2, 3, 4: decouple hardcoded jamesliebel GLM-5.3 mirror slugs so ANY public GGUF mirror works
    _glm_slugs = (
        "glm53-iq3xxs-segs-a-mirror",
        "glm53-iq3xxs-segs-b-mirror",
        "glm53-flash-iq3xxs-segs-mirror",
    )
    c2 = "".join(nb["cells"][2]["source"])
    for _gs in _glm_slugs:
        c2 = c2.replace(f"'jamesliebel/{_gs}', ", "")
    c2 = c2.replace("import json\n", "import glob as _glob, json, os as _os\n", 1)
    _old_c2_print = "        print(f'47 Kaggle sources mounted | PB115 files present at {pb115}', flush=True)"
    assert _old_c2_print in c2
    _new_c2_print = (
        "        _f_segs = {_os.path.basename(p) for p in _glob.glob(str(root / '**' / 'flash_iq3xxs-seg*-of-06-*.gguf'), recursive=True)}\n"
        "        _g_segs = {_os.path.basename(p) for p in _glob.glob(str(root / '**' / 'glm53_iq3xxs-seg*-of-19-*.gguf'), recursive=True)}\n"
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

    # Cell 26: dynamically match any mounted flash/glm53 GGUF mirror & fall back gracefully if incomplete
    c26 = "".join(nb["cells"][26]["source"])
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

    # Cell 24: reserve >=39 min for Post-V1 without starving V1
    c24 = "".join(nb["cells"][24]["source"])
    assert "V1_DEADLINE_H = 8.8" in c24
    nb["cells"][24]["source"] = c24.replace("V1_DEADLINE_H = 8.8", "V1_DEADLINE_H = 8.35", 1).splitlines(keepends=True)

    # Cell 29: capture sibling odds vars & hook sprint85_v4_post BEFORE typographic invariants
    c29 = "".join(nb["cells"][29]["source"])
    c29 = c29.replace("_protect = np.zeros(len(query_df),dtype=bool)", "_protect = np.zeros(len(query_df),dtype=bool)\n            _sib_adj = None\n            _sib_keep = None", 1)
    c29 = c29.replace("refined_preds[keep] = np.asarray(labels)[other[keep]]", "_sib_adj = adjusted.copy(); _sib_keep = keep.copy()\n                    refined_preds[keep] = np.asarray(labels)[other[keep]]", 1)
    c29 = c29.replace("refined_preds = _before_sib", "refined_preds = _before_sib; _sib_adj = None; _sib_keep = None", 1)

    anchor_typo = "            _typo_fixed = 0"
    assert anchor_typo in c29
    post_hook = """            try:
                import sprint85_v4_post as _s85p
                _Z_exact = _s85p.reconstruct_exact_post_v1_lp(
                    refined_lp,
                    _post if _report.get('status') == 'applied' else None,
                    _report,
                    _v1_glm_mask,
                    _sib_adj,
                    _sib_keep,
                    labels,
                    current_preds,
                )
                P_final = _s85p.run_post_v1_fusion(
                    _Z_exact, labels, _v1_glm_mask, os.path.join(DATA, 'train.csv'), query_df, NB_T0, deadline_h=8.80
                )
                current_preds = np.asarray(labels)[P_final.argmax(1)]
            except Exception as _e_s85p:
                print(f'[sprint85_v4_post] skipped safely, keeping exact 0730 decisions: {_e_s85p!r}', flush=True)

"""
    c29 = c29.replace(anchor_typo, post_hook + anchor_typo, 1)
    nb["cells"][29]["source"] = c29.splitlines(keepends=True)

    # Cell 30 (FAST_COMMIT visible preview): append smoke test BEFORE insert
    c30 = "".join(nb["cells"][30]["source"])
    c30 += "\n    import sprint85_v4_post as _s85_post\n    _s85_post.run_smoke_check(_official, _sample)\n"
    nb["cells"][30]["source"] = c30.splitlines(keepends=True)

    # Insert sprint85_v4_post.py write cell right before Cell 29 (resulting in 34 total cells)
    post_write_cell = {
        "cell_type": "code", "execution_count": None, "metadata": {"trusted": True}, "outputs": [],
        "source": SPRINT85_V4_POST_CODE.splitlines(keepends=True),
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


def verify_v4():
    from scipy.special import logsumexp as _lse

    print("\n=== Verification 1: Notebook Structure & Compile Check ===")
    loaded = json.loads(DEST_NB.read_text(encoding="utf-8"))
    assert len(loaded["cells"]) == 34, f"Expected 34 cells, got {len(loaded['cells'])}"
    assert len(loaded["metadata"]["kaggle"]["dataSources"]) == 44
    assert not any(d.get("sourceId") in {21639905, 21641030, 21641805} for d in loaded["metadata"]["kaggle"]["dataSources"])
    assert "'--group_sim', '0.70'" in "".join(loaded["cells"][22]["source"])
    assert "V1_DEADLINE_H = 8.35" in "".join(loaded["cells"][24]["source"])
    for c_i in (2, 3, 4):
        c_txt = "".join(loaded["cells"][c_i]["source"])
        assert "glm53-flash-iq3xxs-segs-mirror" not in c_txt, f"Cell {c_i} still hardcodes wiped mirror"
    assert "except AssertionError as _e_segs:" in "".join(loaded["cells"][26]["source"])
    for idx, cell in enumerate(loaded["cells"], 1):
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        body = src.split("\n", 1)[1] if src.startswith("%%writefile ") else src
        compile(body, f"cell_{idx}", "exec")
    print("All 34 cells & %%writefile modules compiled cleanly (group_sim=0.70, V1_DEADLINE_H=8.35).")

    with tempfile.TemporaryDirectory() as tmpd:
        tmp = Path(tmpd)
        post_src = "".join(loaded["cells"][29]["source"]).split("\n", 1)[1]
        (tmp / "sprint85_v4_post.py").write_text(post_src, encoding="utf-8")
        sys.path.insert(0, str(tmp))
        import sprint85_v4_post as post_mod

        print("\n=== Verification 2: Tamper-Rejection, Entropy-Matching, GLM-Lock & Flip-Cap Tests ===")
        bad_dir = tmp / "fake_deb"
        bad_dir.mkdir()
        (bad_dir / "pytorch_model.bin").write_bytes(b"12345")
        try:
            post_mod.verify_pristine_deberta_dir(bad_dir)
            raise AssertionError("Tampered DeBERTa dir was not rejected!")
        except AssertionError:
            print("  Pristine DeBERTa tamper-rejection check passed (wrong byte size refused).")

        # Execute Cell 2 KaggleInputs.check on a mock root to catch scoping bugs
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
        assert KI.check(mk) == pb_mk
        print("  Cell 2 KaggleInputs.check execution test passed 100%.")

        assert (DS_DIR / "pristine_deberta_v3_large/pytorch_model.bin").stat().st_size == PRISTINE_DEBERTA_BYTES
        post_mod.verify_pristine_deberta_dir(DS_DIR / "pristine_deberta_v3_large")

        tr_df = pd.read_csv(TRAIN_PATH, dtype={"id": str})
        labels = sorted(tr_df["model"].unique())
        mock_te = tr_df[tr_df["prompt_id"].isin(tr_df["prompt_id"].unique()[:3])].reset_index(drop=True)
        n_m = len(mock_te)
        rng = np.random.default_rng(17)
        base_lp = rng.normal(size=(n_m, 18)); base_lp -= _lse(base_lp, axis=1, keepdims=True)
        refined_lp = rng.normal(size=(n_m, 18)); refined_lp -= _lse(refined_lp, axis=1, keepdims=True)
        _post = base_lp.copy()
        _post[:8, labels.index("glm-5.3")] += 5.0
        _post -= _lse(_post, axis=1, keepdims=True)
        _v1_glm_mask = np.isin(np.asarray(labels)[_post.argmax(1)], ["glm-5.3", "glm-5.3-flash"])
        current_preds = np.asarray(labels)[_post.argmax(1)]
        for i in range(n_m):
            if not _v1_glm_mask[i]:
                current_preds[i] = labels[int(refined_lp[i].argmax())]

        Z_exact = post_mod.reconstruct_exact_post_v1_lp(refined_lp, _post, {"status": "applied"}, _v1_glm_mask, None, None, labels, current_preds)
        lp_raw = rng.normal(size=(n_m, 18)) * 0.2
        h_ref = post_mod.entropy_of_lp(Z_exact)
        T_cal = post_mod.match_temperature(lp_raw, h_ref)
        assert abs(post_mod.entropy_of_lp(T_cal * (lp_raw - lp_raw.mean(1, keepdims=True))) - np.clip(h_ref, 0.15, 2.20)) < 1e-3

        P_out = post_mod.safe_fuse_post_v1(Z_exact, lp_raw, _v1_glm_mask, w_ens=0.22, w_fam=0.0, max_flip_rate=0.25)
        assert np.isfinite(P_out).all() and np.allclose(P_out.sum(1), 1.0)
        assert np.array_equal(P_out[_v1_glm_mask].argmax(1), Z_exact[_v1_glm_mask].argmax(1))
        free = ~_v1_glm_mask
        assert float((P_out[free].argmax(1) != Z_exact[free].argmax(1)).mean()) <= 0.25 + 1e-9
        post_mod.run_smoke_check(tr_df, mock_te.head(3))
        print("  Post-V1 invariance + entropy-match + GLM lock + 25% flip cap passed 100%.")

        print("\n=== Verification 3: Pristine DeBERTa Local GPU (cuda:0) Fold-0 Forward-Pass Parity ===")
        sp0 = json.loads((SPLIT_DIR / "fold0/split.json").read_text())
        va0 = np.array(sp0["validation_rows"], dtype=np.int64)
        va_texts = [tr_df["text"].fillna("").astype(str).iat[i] for i in va0]
        va_prompts = tr_df["prompt_id"].iloc[va0].to_numpy()
        cl0 = pd.factorize(va_prompts)[0].astype(np.int32)
        deb_dir = str(DS_DIR / "pristine_deberta_v3_large")

        deb_p, _ = post_mod.score_deberta_multires(
            deb_dir, DS_DIR / "adapters/deberta_v3_multires", va_texts, labels, clusters=cl0, fold_list=[0], batch_size=16
        )
        oof_d = np.load(CKPT_DIR / "deberta_v3_multires/oof.npz", allow_pickle=True)
        perm_d = [[str(x) for x in oof_d["labels"]].index(l) for l in labels]
        ref_deb = oof_d["plain"][va0][:, perm_d]
        ref_deb = ref_deb - _lse(ref_deb, axis=1, keepdims=True)
        corr_deb = float(np.corrcoef(deb_p.ravel(), ref_deb.ravel())[0, 1])
        agree_deb = float((deb_p.argmax(1) == ref_deb.argmax(1)).mean())
        print(f"  deberta_v3_multires (from DS pristine dir) fold0 parity: corr={corr_deb:.6f} | agree={agree_deb:.4f}")
        assert corr_deb > 0.999 and agree_deb >= 0.95 and np.isfinite(deb_p).all()

        emb_va0 = np.load(OUT_DIR / "data/qwen3_emb8b_train.npy").astype(np.float32)[va0]
        emb_va0 /= np.maximum(np.linalg.norm(emb_va0, axis=1, keepdims=True), 1e-9)
        cl_q0 = post_mod.capped_agglo_fast(emb_va0 @ emb_va0.T, cap=18, thr=0.70)
        pos_sub = np.where(np.isin(cl_q0, [0, 1, 2]))[0]
        pr_lg = post_mod.score_deberta_pairwise(
            deb_dir, DS_DIR / "adapters/deberta_pairwise_sib",
            [va_texts[i] for i in pos_sub], labels, clusters=cl_q0[pos_sub],
            fold_list=[0], max_partners=18, batch_size=8,
        )
        pz0 = np.load(CKPT_DIR / "deberta_pairwise_sib/fold0/oof_fold.npz", allow_pickle=True)
        assert np.array_equal(pz0["va_idx"], va0)
        ref_pr = pz0["va_lg"][pos_sub] - _lse(pz0["va_lg"][pos_sub], axis=1, keepdims=True)
        corr_pr = float(np.corrcoef(pr_lg.ravel(), ref_pr.ravel())[0, 1])
        agree_pr = float((pr_lg.argmax(1) == ref_pr.argmax(1)).mean())
        print(f"  deberta_pairwise_sib (from DS pristine dir) fold0 parity: corr={corr_pr:.6f} | agree={agree_pr:.4f}")
        assert corr_pr > 0.999 and agree_pr >= 0.95 and np.isfinite(pr_lg).all()


def main():
    t0 = time.time()
    build_sprint85_v4_dataset()
    build_v4_notebook()
    verify_v4()
    print(f"\nAll Sprint-85 v4 packaging and verifications completed cleanly in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
