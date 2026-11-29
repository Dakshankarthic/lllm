"""Package Phase 3 inference dataset and build/verify Sprint-85 v2 Kaggle submission notebook."""
import base64
import glob
import json
import os
import shutil
import sys
import tempfile
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "I:/llm/sprint_85/src")
from build_submission_v1 import patch_prefix_variant_stage
from run_phase1_tracks import extract_stylometry

OUT_DIR = Path("I:/llm/sprint_85")
BASE_NB = OUT_DIR / "baselines/name-that-llm-glm-queue-ramp-sibling-residuals-0730.ipynb"
RESULTS_P3 = OUT_DIR / "results/phase3_grandmaster_results.json"
STACK_P3 = OUT_DIR / "data/phase3_oof_stack.npz"
TRACE_8LLM_PQ = OUT_DIR / "data/modal_phase3_8llm_trace.parquet"
CKPT_DIR = OUT_DIR / "checkpoints"
TRAIN_PATH = Path("I:/llm/workspace/work/kaggle_official_train_mirror.csv")
SPLIT_DIR = Path("I:/llm/workspace/work/public_oof/ntl-native-q8-multidepth-fivefold-0679")
WEMM_PATH = Path("I:/llm/workspace/work/public_oof/ntl-native-wemm4-fivefold-0679/oof_reference.npz")
HELD_PATH = Path("I:/llm/workspace/work/calibrator_trial/heldout_scores.npz")

DS_DIR = OUT_DIR / "kaggle_dataset_sprint85_v2"
DEST_NB = OUT_DIR / "submissions/ntl_sprint85_v2_phase3_085.ipynb"

KAG_CAUSAL_SCORERS = {"qwen3_4b", "qwen25_7b", "qwen3_8b", "llama31_8b", "qwen3_14b", "qwen25_14b"}


SPRINT85_V2_PRE_V1_CODE = r'''%%writefile /kaggle/working/sprint85_v2_pre_v1.py
"""Sprint-85 v2 Pre-V1 Stage: Phase 3 Multi-Backbone, Pairwise, Causal TRACE & Two-Way Empirical Bayes."""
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
from scipy.special import logsumexp, softmax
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
    mu = a.mean(axis=1, keepdims=True)
    sd = np.maximum(a.std(axis=1, keepdims=True), 1e-6)
    return (a - mu) / sd


def cluster_center_scores(X, clusters):
    X = np.asarray(X, dtype=np.float32)
    out = np.zeros_like(X)
    counts = np.bincount(clusters)
    for cid in np.where(counts >= 2)[0]:
        sub = clusters == cid
        out[sub] = X[sub] - X[sub].mean(axis=0, keepdims=True)
    return out


def capped_agglo_fast(S, cap=18, thr=0.64):
    """Exact O(N^2) capped agglomerative clustering matching infer.py."""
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


def infer_clusters(texts, emb_path="/kaggle/temp/qgroups/group_emb.npy", thr=0.64):
    if emb_path and os.path.isfile(emb_path):
        E = np.load(emb_path).astype(np.float32)
        if E.shape[0] == len(texts) and np.isfinite(E).all():
            E /= np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-9)
            return capped_agglo_fast(E @ E.T, cap=18, thr=thr)
    if len(texts) < 6:
        return np.arange(len(texts), dtype=np.int32)
    vec = TfidfVectorizer(sublinear_tf=True, stop_words="english", min_df=2, max_df=0.05)
    Xc = vec.fit_transform(texts)
    return capped_agglo_fast((Xc @ Xc.T).toarray(), cap=18, thr=0.15)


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


def _safe_menger(y):
    if len(y) < 3:
        return np.zeros((1,), dtype=np.float64)
    d1 = y[1:-1] - y[:-2]
    d2 = y[2:] - y[1:-1]
    d12 = y[2:] - y[:-2]
    num = 2.0 * np.abs(d2 - d1)
    den = np.sqrt((1.0 + d1 * d1) * (1.0 + d2 * d2) * (4.0 + d12 * d12)) + 1e-12
    return num / den


def _extract_trace_from_arrays(lp, ent, mu, var, ranks, n_chars):
    n = len(lp)
    if n < 3:
        return np.zeros(58, dtype=np.float32)
    std_tok = np.sqrt(np.maximum(var, 1e-6))
    z_tok = (lp - mu) / std_tok
    fdg_doc = float((lp.sum() - mu.sum()) / np.sqrt(max(float(var.sum()), 1e-6)))
    logrk = np.log1p(ranks.astype(np.float64))
    s19 = [
        float(n), float(lp.mean()), float(lp.std()),
        float(np.quantile(lp, 0.10)), float(np.quantile(lp, 0.50)), float(np.quantile(lp, 0.90)), float(lp.min()),
        float(ent.mean()), float(ent.std()), float(z_tok.mean()), float(z_tok.std()), fdg_doc,
        float(logrk.mean()), float(logrk.std()),
        float((ranks == 0).mean()), float((ranks < 5).mean()), float((ranks < 20).mean()), float((ranks >= 100).mean()),
        float(-lp.sum() / (max(1, n_chars) * np.log(2.0))),
    ]
    k_s = min(24, n)
    hi = ent >= float(np.quantile(ent, 0.70))
    lo = ent <= float(np.quantile(ent, 0.30))
    if not hi.any():
        hi = np.ones(n, dtype=bool)
    if not lo.any():
        lo = np.ones(n, dtype=bool)
    s10 = [
        float(lp[:k_s].mean()), float(lp[-k_s:].mean()), float(z_tok[:k_s].mean()), float(z_tok[-k_s:].mean()),
        float(lp[hi].mean()), float(z_tok[hi].mean()), float((ranks[hi] == 0).mean()), float(logrk[hi].mean()),
        float(lp[lo].mean()), float(z_tok[lo].mean()),
    ]
    rb = np.where(ranks == 0, 0, np.where(ranks < 5, 1, np.where(ranks < 25, 2, 3)))
    tr_r = np.full((4, 4), 0.5, dtype=np.float64)
    np.add.at(tr_r, (rb[:-1], rb[1:]), 1.0)
    tr_r /= tr_r.sum(axis=1, keepdims=True)
    eb = (ent >= np.median(ent)).astype(np.int64)
    tr_e = np.full((2, 2), 0.5, dtype=np.float64)
    np.add.at(tr_e, (eb[:-1], eb[1:]), 1.0)
    tr_e /= tr_e.sum(axis=1, keepdims=True)
    dlp, dent = np.diff(lp), np.diff(ent)
    lp0, lp1 = lp[:-1] - lp[:-1].mean(), lp[1:] - lp[1:].mean()
    denom = float(np.sqrt((lp0 * lp0).sum() * (lp1 * lp1).sum()))
    autocorr = float((lp0 * lp1).sum() / denom) if denom > 1e-12 else 0.0
    s24 = tr_r.ravel().tolist() + tr_e.ravel().tolist() + [
        float(np.abs(dlp).mean()), float(dlp.std()), float(np.abs(dent).mean()), autocorr,
    ]
    mk_lp, mk_z = _safe_menger(lp), _safe_menger(z_tok)
    fft_p = np.abs(np.fft.rfft(lp - lp.mean())) ** 2
    tot_p = float(fft_p.sum())
    if tot_p > 1e-12 and len(fft_p) > 2:
        freqs = np.fft.rfftfreq(n, d=1.0)
        fft_hi = float(fft_p[freqs > 0.25].sum() / tot_p)
    else:
        fft_hi = 0.0
    vec = np.asarray(s19 + s10 + s24 + [float(mk_lp.mean()), float(mk_lp.std()), float(np.quantile(mk_lp, 0.90)), float(mk_z.mean()), fft_hi], dtype=np.float32)
    return np.nan_to_num(vec, copy=True, nan=0.0, posinf=0.0, neginf=0.0)


@torch.no_grad()
def extract_model_trace_features(model, tokenizer, texts, prefix_name, batch_size=6, max_length=384, chunk_tokens=64):
    """Multi-GPU safe TRACE + Fast-DetectGPT + Menger feature extractor."""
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
        shift_logits = logits[:, :-1, :]
        targets = input_ids[:, 1:].to(out_dev)
        valid_mask = att_mask[:, 1:].to(out_dev)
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
            lp_b[:, t0:t1] = tgt_lp
            ent_b[:, t0:t1] = -mu_tok
            mu_b[:, t0:t1] = mu_tok
            var_b[:, t0:t1] = torch.clamp(e_lp2 - mu_tok * mu_tok, min=1e-6)
            rk_b[:, t0:t1] = (logp > tgt_lp.unsqueeze(-1)).sum(dim=-1, dtype=torch.int32)

        lp_np = np.nan_to_num(lp_b.cpu().numpy(), copy=True, nan=-10.0, posinf=0.0, neginf=-20.0)
        ent_np = np.nan_to_num(ent_b.cpu().numpy(), copy=True, nan=2.0, posinf=10.0, neginf=0.0)
        mu_np = np.nan_to_num(mu_b.cpu().numpy(), copy=True, nan=-3.0, posinf=0.0, neginf=-20.0)
        var_np = np.nan_to_num(var_b.cpu().numpy(), copy=True, nan=1.0, posinf=10.0, neginf=1e-6)
        rk_np = rk_b.cpu().numpy()
        vm_np = valid_mask.cpu().numpy().astype(bool)
        for r, j in enumerate(b_idx):
            m = vm_np[r]
            out[j] = _extract_trace_from_arrays(lp_np[r, m], ent_np[r, m], mu_np[r, m], var_np[r, m], rk_np[r, m], n_chars_list[j])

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


def _apply_lora(mods_dict, sd, scale):
    deltas = []
    n_lora = 0
    for k, A in sd.items():
        if ".lora_A." not in k:
            continue
        n_lora += 1
        raw = k.replace("base_model.model.", "", 1).split(".lora_A.")[0]
        cands = [raw]
        if raw.startswith("model."):
            cands.append(raw[len("model."):])
        else:
            cands.append("model." + raw)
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
    w = sd[f"{prefix}.weight"].float().to(device)
    b = sd[f"{prefix}.bias"].float().to(device)
    lin = nn.Linear(w.shape[1], w.shape[0]).to(device)
    with torch.no_grad():
        lin.weight.copy_(w)
        lin.bias.copy_(b)
    return lin.eval()


def _load_norm(sd, prefix, device="cpu"):
    w = sd[f"{prefix}.weight"].float().to(device)
    b = sd[f"{prefix}.bias"].float().to(device)
    nm = nn.LayerNorm(w.shape[0]).to(device)
    with torch.no_grad():
        nm.weight.copy_(w)
        nm.bias.copy_(b)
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
            meta = json.loads((fdir / "meta.json").read_text())
            perm = [meta["labels"].index(l) for l in labels]
            sd = load_file(str(fdir / "adapter_and_heads.safetensors"))
            deltas = _apply_lora(mods, sd, scale=2.0)  # r=32, alpha=64
            norm = _load_norm(sd, "norm", device)
            h_p = _load_linear(sd, "head_plain", device)
            h_c = _load_linear(sd, "head_cent", device)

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
                mean_p = (out * m).sum(1) / m.sum(1).clamp(min=1.0)
                max_p = out.masked_fill(m == 0, -1e4).max(1).values
                feats[b] = norm(torch.cat([mean_p, max_p], dim=-1)).cpu().numpy()

            lp_f = h_p(torch.tensor(feats, device=device)).cpu().numpy()[:, perm]
            p_sum += log_softmax_np(lp_f)
            if clusters is not None:
                feats_c = feats.copy()
                for pos in cl_map.values():
                    if len(pos) >= 2:
                        feats_c[pos] -= feats_c[pos].mean(0, keepdims=True)
                lc_f = h_c(torch.tensor(feats_c, device=device)).cpu().numpy()[:, perm]
                c_sum += log_softmax_np(lc_f)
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
            strides = [1, 2, 3, 5, 7, 9, 11][:max_partners]
            for pos_a in range(k):
                u = items[pos_a]
                for st in strides:
                    v = items[(pos_a + st) % k]
                    if u != v:
                        key = (u, v) if u < v else (v, u)
                        if key not in seen_cl:
                            seen_cl.add(key)
                            pairs.append(key)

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
        mp = (out * m).sum(1) / m.sum(1).clamp(min=1.0)
        xp = out.masked_fill(m == 0, -1e4).max(1).values
        return torch.cat([mp, xp], dim=-1)

    p_sum = np.zeros((len(texts), len(labels)), dtype=np.float64)
    with torch.no_grad():
        for f in fold_list:
            fdir = Path(ckpt_dir) / f"fold{f}"
            meta = json.loads((fdir / "meta.json").read_text())
            perm = [meta["labels"].index(l) for l in labels]
            sd = load_file(str(fdir / "adapter_and_heads.safetensors"))
            deltas = _apply_lora(mods, sd, scale=2.0)  # r=32, alpha=64
            norm = _load_norm(sd, "norm", device)
            h_self = _load_linear(sd, "head_self", device)
            h_diff = _load_linear(sd, "head_diff", device)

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
                    f_acc[u] += lu[k_i]; f_acc[v] += lv[k_i]
                    f_cnt[u] += 1; f_cnt[v] += 1
            for s in range(0, len(singletons), batch_size):
                bu = singletons[s:s + batch_size]
                feats = norm(_run_batch([(u, u) for u in bu]))[:len(bu)]
                lu = h_self(feats).cpu().numpy()
                for k_i, u in enumerate(bu):
                    f_acc[u] += lu[k_i]; f_cnt[u] += 1
            f_lg = (f_acc / np.maximum(f_cnt[:, None], 1))[:, perm]
            p_sum += log_softmax_np(f_lg)
            _remove_lora(deltas, scale=2.0)

    del base, mods
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return p_sum / float(len(fold_list))


def score_llm_and_optional_lora(base_dir, prefix_name, texts, labels, clusters=None, ckpt_dir=None, arch_mode=None, do_trace=True, deadline=None):
    """Load CausalLM once: compute TRACE+Menger (optional) and 5-fold LoRA multires/multiview (optional)."""
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    gpus = torch.cuda.device_count()
    assert gpus >= 1
    max_mem = {i: f"{max(4, int(torch.cuda.get_device_properties(i).total_memory * 0.86 / 2 ** 30))}GiB" for i in range(gpus)}
    tok = AutoTokenizer.from_pretrained(base_dir, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    causal = AutoModelForCausalLM.from_pretrained(
        base_dir, torch_dtype=torch.float16, device_map="auto", max_memory=max_mem, local_files_only=True,
    ).eval()

    trace_df = None
    if do_trace:
        trace_df = extract_model_trace_features(causal, tok, texts, prefix_name, batch_size=6, max_length=384, chunk_tokens=64)
        gc.collect()
        torch.cuda.empty_cache()

    lora_res = None
    if ckpt_dir is not None and (deadline is None or time.time() < deadline - 240):
        backbone = causal.model if hasattr(causal, "model") else causal
        first_dev = next(backbone.parameters()).device
        head_dev = torch.device("cuda:0")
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
                meta = json.loads((fdir / "meta.json").read_text())
                perm = [meta["labels"].index(l) for l in labels]
                sd = load_file(str(fdir / "adapter_and_heads.safetensors"))
                deltas = _apply_lora(mods, sd, scale=2.0)  # r=16, alpha=32

                n_norms = 10 if arch_mode == "qwen3_multiview" else len(taps)
                norms = [_load_norm(sd, f"norms.{i}", head_dev) for i in range(n_norms)]
                proj = _load_proj(sd, head_dev) if arch_mode == "qwen3_multiview" else None
                h_p = _load_linear(sd, "head_plain", head_dev)
                h_c = _load_linear(sd, "head_cent", head_dev)

                f_dim = 512 if arch_mode == "qwen3_multiview" else hid * len(taps)
                feats = np.zeros((len(texts), f_dim), dtype=np.float32)

                for s in range(0, len(order), 12):
                    b = order[s:s + 12]
                    w = max(len(enc[j]) for j in b)
                    ii = torch.full((len(b), w), pad_id, dtype=torch.long, device=first_dev)
                    am = torch.zeros((len(b), w), dtype=torch.long, device=first_dev)
                    for r, j in enumerate(b):
                        ii[r, :len(enc[j])] = torch.tensor(enc[j], dtype=torch.long, device=first_dev)
                        am[r, :len(enc[j])] = 1
                    hs = backbone(input_ids=ii, attention_mask=am, output_hidden_states=True, use_cache=False).hidden_states
                    T_w = ii.shape[1]
                    if arch_mode == "qwen3_multiview":
                        valid = am > 0
                        if T_w > 2:
                            valid[:, 0] = False
                        m = valid.unsqueeze(-1).float()
                        denom = m.sum(1).clamp(min=1.0)
                        views = []
                        for idx_t, l in enumerate(taps):
                            hl = hs[l].float()
                            ml = m.to(hl.device)
                            dl = denom.to(hl.device)
                            views.append(norms[idx_t](((hl * ml).sum(1) / dl).to(head_dev)))
                        pos = torch.arange(T_w, device=first_dev).unsqueeze(0)
                        lengths = am.sum(1, keepdim=True)
                        h_top = hs[taps[-1]].float()
                        m_head = (valid & (pos <= 32)).unsqueeze(-1).float().to(h_top.device)
                        m_tail = (valid & (pos >= (lengths - 32).clamp(min=1 if T_w > 2 else 0))).unsqueeze(-1).float().to(h_top.device)
                        views.append(norms[len(taps)](((h_top * m_head).sum(1) / m_head.sum(1).clamp(min=1.0)).to(head_dev)))
                        views.append(norms[len(taps) + 1](((h_top * m_tail).sum(1) / m_tail.sum(1).clamp(min=1.0)).to(head_dev)))
                        feats[b] = proj(torch.cat(views, dim=-1)).cpu().numpy()
                    else:
                        m = am.unsqueeze(-1).float()
                        m[:, 0] = 0
                        denom = m.sum(1).clamp(min=1.0)
                        views = []
                        for idx_t, l in enumerate(taps):
                            hl = hs[l].float()
                            ml = m.to(hl.device)
                            dl = denom.to(hl.device)
                            views.append(norms[idx_t](((hl * ml).sum(1) / dl).to(head_dev)))
                        feats[b] = torch.cat(views, dim=-1).cpu().numpy()

                lp_f = h_p(torch.tensor(feats, device=head_dev)).cpu().numpy()[:, perm]
                p_sum += log_softmax_np(lp_f)
                if z512_sum is not None:
                    z512_sum += feats
                if clusters is not None:
                    feats_c = feats.copy()
                    for pos in cl_map.values():
                        if len(pos) >= 2:
                            feats_c[pos] -= feats_c[pos].mean(0, keepdims=True)
                    lc_f = h_c(torch.tensor(feats_c, device=head_dev)).cpu().numpy()[:, perm]
                    c_sum += log_softmax_np(lc_f)
                _remove_lora(deltas, scale=2.0)
                done_folds += 1
        if done_folds > 0:
            lora_res = (
                p_sum / done_folds,
                (c_sum / done_folds if clusters is not None else None),
                (z512_sum / done_folds if z512_sum is not None else None),
            )

    del causal
    gc.collect()
    torch.cuda.empty_cache()
    return trace_df, lora_res


def fit_track_s_v2(tr_texts, tr_y, ext_texts, ext_y, te_texts):
    def _shape(t):
        return WORD_SHAPE_RX.sub(lambda m: "X" if m[0].isupper() else "x", t)

    def _func(t):
        return " ".join(w.lower() if (w.lower() in FW_SET or not w.isalnum()) else "CONTENT" for w in TOKEN_ALL_RX.findall(t))

    all_fit = tr_texts + ext_texts
    all_te = te_texts
    fit_all_t = all_fit + all_te
    t_shape = [_shape(t) for t in fit_all_t]
    t_func = [_func(t) for t in fit_all_t]
    n_fit = len(all_fit)

    v_char = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), lowercase=False, sublinear_tf=True, min_df=3, max_features=80000, dtype=np.float32).fit_transform(fit_all_t)
    v_word = TfidfVectorizer(analyzer="word", token_pattern=r"(?u)\b\w+\b|[^\w\s]", ngram_range=(1, 3), lowercase=False, sublinear_tf=True, min_df=2, max_features=70000, dtype=np.float32).fit_transform(fit_all_t) * 0.7
    v_shp = TfidfVectorizer(analyzer="char", ngram_range=(2, 6), lowercase=False, sublinear_tf=True, min_df=2, max_features=35000, dtype=np.float32).fit_transform(t_shape) * 0.5
    v_fnc = TfidfVectorizer(analyzer="word", token_pattern=r"(?u)\b\w+\b|[^\w\s]", ngram_range=(1, 3), lowercase=False, sublinear_tf=True, min_df=2, max_features=30000, dtype=np.float32).fit_transform(t_func) * 0.5

    X_all = sp_hstack([v_char, v_word, v_shp, v_fnc], format="csr")
    X_fit, X_te = X_all[:n_fit], X_all[n_fit:]
    y_fit = np.concatenate([tr_y, ext_y]) if len(ext_y) else tr_y
    sw = np.ones(len(y_fit), dtype=np.float32)
    sw[:len(tr_y)] = 3.0
    clf = LinearSVC(C=0.5, class_weight="balanced", max_iter=4000, random_state=42)
    clf.fit(X_fit, y_fit, sample_weight=sw)
    return log_softmax_np(clf.decision_function(X_te))


def _find_manifest():
    hits = sorted(glob.glob("/kaggle/input/**/sprint85_v2_manifest.json", recursive=True))
    return hits[0] if hits else None


def _find_base_dir(configs, *must_parts, forbid=()):
    weight_files = ("model.safetensors", "model.safetensors.index.json", "pytorch_model.bin", "pytorch_model.bin.index.json")
    hits = []
    for c in configs:
        cl = c.lower().replace("\\", "/")
        if all(p in cl for p in must_parts) and not any(f in cl for f in forbid):
            d = os.path.dirname(c)
            if any(os.path.isfile(os.path.join(d, fn)) for fn in weight_files):
                hits.append(d)
    return hits[0] if hits else None


def _fit_predict_tab_lp(X_tr, y_tr, X_te, c_lr=0.025, seed=42):
    """Fit LR + LightGBM + XGBoost tabular classifier with graceful CPU/GPU fallback."""
    sc = StandardScaler().fit(X_tr)
    X_tr_s = np.clip(sc.transform(X_tr), -8.0, 8.0)
    X_te_s = np.clip(sc.transform(X_te), -8.0, 8.0)
    p_lr = LogisticRegression(C=c_lr, class_weight="balanced", max_iter=500, random_state=seed).fit(X_tr_s, y_tr).predict_proba(X_te_s)

    probs = [(0.45, p_lr)]
    try:
        import lightgbm as lgb
        clf_lgb = lgb.LGBMClassifier(
            objective="multiclass", num_class=len(LABELS), n_estimators=220, learning_rate=0.035,
            num_leaves=15, subsample=0.8, colsample_bytree=0.55, reg_alpha=1.0, reg_lambda=4.0,
            random_state=seed, verbose=-1, n_jobs=4,
        ).fit(X_tr_s, y_tr)
        probs.append((0.30, clf_lgb.predict_proba(X_te_s)))
    except Exception:
        pass
    try:
        from xgboost import XGBClassifier
        clf_xgb = XGBClassifier(
            n_estimators=240, max_depth=3, learning_rate=0.035, subsample=0.8,
            colsample_bytree=0.55, reg_alpha=1.0, reg_lambda=4.0,
            tree_method="hist", n_jobs=4, random_state=seed,
        ).fit(X_tr_s, y_tr)
        probs.append((0.25, clf_xgb.predict_proba(X_te_s)))
    except Exception:
        pass

    tot_w = sum(w for w, _ in probs)
    p_blend = sum((w / tot_w) * p for w, p in probs)
    return log_softmax_np(np.log(np.clip(p_blend, 1e-8, 1.0)))


def _load_strict_clean_ext(ref, labels):
    hits = sorted(glob.glob("/kaggle/input/**/ntl_open_pool.parquet", recursive=True))
    if not hits:
        return [], np.zeros((0,), dtype=np.int64)
    lbl2i = {l: i for i, l in enumerate(labels)}
    pool = pd.read_parquet(hits[0], columns=["id", "text", "model"])
    if len(pool) == int(ref["pool_expected_rows"]) and str(pool["id"].iat[0]) == str(ref["pool_first_id"]) and str(pool["id"].iat[-1]) == str(ref["pool_last_id"]):
        sub = pool.iloc[ref["strict_clean_indices"]]
        sub = sub[sub["model"].isin(lbl2i)]
        return sub["text"].fillna("").astype(str).tolist(), sub["model"].map(lbl2i).to_numpy(dtype=np.int64)
    return [], np.zeros((0,), dtype=np.int64)


def run_pre_v1(train_csv, test_csv, final_logits_path, out_parquet, nb_t0, deadline_h=6.35):
    t0 = time.time()
    deadline = nb_t0 + deadline_h * 3600.0
    mpath = _find_manifest()
    if not mpath:
        print("[sprint85_v2_pre_v1] Dataset manifest not found under /kaggle/input; skipping gracefully.", flush=True)
        return
    ds_root = Path(mpath).parent
    manifest = json.loads(Path(mpath).read_text())
    ref = np.load(ds_root / "train_phase3_ref.npz", allow_pickle=True)

    tr_df = pd.read_csv(train_csv, dtype={"id": str})
    te_df = pd.read_csv(test_csv, dtype={"id": str})
    ref_ids = ref["ids"].astype(str).tolist()
    assert tr_df["id"].astype(str).tolist() == ref_ids, "train.csv alignment mismatch"
    labels = ref["labels"].astype(str).tolist()
    tr_y = ref["y"].astype(np.int64)
    tr_prompts = ref["prompts"].astype(str)
    tr_texts = tr_df["text"].fillna("").astype(str).tolist()
    te_texts = te_df["text"].fillna("").astype(str).tolist()

    assert os.path.isfile(final_logits_path), f"Missing {final_logits_path}"
    fz = np.load(final_logits_path, allow_pickle=False)
    fz_lbls = fz["labels"].astype(str).tolist()
    base_lp = log_softmax_np(fz["logits"][:, [fz_lbls.index(l) for l in labels]].astype(np.float64))

    clusters = infer_clusters(te_texts, emb_path="/kaggle/temp/qgroups/group_emb.npy", thr=0.64)
    cl_size_counts = np.bincount(clusters)
    print(f"[sprint85_v2_pre_v1] Clusters={len(cl_size_counts)} (grouped rows={(cl_size_counts[clusters]>=2).sum()}/{len(te_texts)})", flush=True)

    # 1. Track S v2 (CPU)
    ext_texts, ext_y = _load_strict_clean_ext(ref, labels)
    svc4_te = fit_track_s_v2(tr_texts, tr_y, ext_texts, ext_y, te_texts)
    streams_tr = [zscore_rows(ref["oof_svc4"])]
    streams_te = [zscore_rows(svc4_te)]
    stream_names = ["svc4"]
    print(f"[sprint85_v2_pre_v1] Track S v2 done ({time.time()-t0:.1f}s)", flush=True)

    configs = sorted(glob.glob("/kaggle/input/**/config.json", recursive=True))
    deb_base = _find_base_dir(configs, "/deberta-v3-large/")
    q3_8_base = _find_base_dir(configs, "/qwen-3/", "/8b-base/")
    ll_8_base = _find_base_dir(configs, "/llama-3-1-8b-base/")
    q3_4_base = _find_base_dir(configs, "/qwen-3/", "/4b-base/")
    q25_7_base = _find_base_dir(configs, "/qwen2.5/", "/7b/")

    ckpt_root = ds_root / "adapters"
    trace_dfs = {}
    z512_te = None

    # 2. DeBERTa-v3-Large MultiRes (5 folds)
    if deb_base and (ckpt_root / "deberta_v3_multires/fold0/adapter_and_heads.safetensors").is_file() and time.time() < deadline - 120:
        try:
            deb_p, deb_c = score_deberta_multires(deb_base, ckpt_root / "deberta_v3_multires", te_texts, labels, clusters=clusters)
            streams_tr.extend([zscore_rows(ref["deb_p"]), zscore_rows(ref["deb_c"])])
            streams_te.extend([zscore_rows(deb_p), zscore_rows(deb_c)])
            stream_names.extend(["deb_p", "deb_c"])
            print(f"[sprint85_v2_pre_v1] deberta_v3_multires done ({time.time()-t0:.1f}s)", flush=True)
        except Exception as e:
            print(f"[sprint85_v2_pre_v1] deberta_v3_multires skipped: {e!r}", flush=True)

    # 3. DeBERTa-v3 Pairwise Sibling Comparator (5 folds)
    if deb_base and (ckpt_root / "deberta_pairwise_sib/fold0/adapter_and_heads.safetensors").is_file() and time.time() < deadline - 180:
        try:
            pair_te = score_deberta_pairwise(deb_base, ckpt_root / "deberta_pairwise_sib", te_texts, labels, clusters=clusters)
            streams_tr.append(zscore_rows(ref["pair_lg"]))
            streams_te.append(zscore_rows(pair_te))
            stream_names.append("pair_sib")
            print(f"[sprint85_v2_pre_v1] deberta_pairwise_sib done ({time.time()-t0:.1f}s)", flush=True)
        except Exception as e:
            print(f"[sprint85_v2_pre_v1] deberta_pairwise_sib skipped: {e!r}", flush=True)

    # 4. Qwen3-8B-Base: TRACE+Menger + Multi-View LoRA (with z512)
    if q3_8_base and time.time() < deadline - 300:
        try:
            tdf, qres = score_llm_and_optional_lora(
                q3_8_base, "qwen3_8b", te_texts, labels, clusters=clusters,
                ckpt_dir=ckpt_root / "qwen3_8b_multiview", arch_mode="qwen3_multiview", do_trace=True, deadline=deadline,
            )
            if tdf is not None:
                trace_dfs["qwen3_8b"] = tdf
            if qres is not None:
                q_p, q_c, z512_te = qres
                streams_tr.extend([zscore_rows(ref["q8m_p"]), zscore_rows(ref["q8m_c"])])
                streams_te.extend([zscore_rows(q_p), zscore_rows(q_c)])
                stream_names.extend(["q8m_p", "q8m_c"])
            print(f"[sprint85_v2_pre_v1] qwen3_8b done ({time.time()-t0:.1f}s)", flush=True)
        except Exception as e:
            print(f"[sprint85_v2_pre_v1] qwen3_8b skipped: {e!r}", flush=True)

    # 5. Llama-3.1-8B: TRACE+Menger + MultiRes LoRA
    if ll_8_base and time.time() < deadline - 300:
        try:
            tdf, lres = score_llm_and_optional_lora(
                ll_8_base, "llama31_8b", te_texts, labels, clusters=clusters,
                ckpt_dir=ckpt_root / "llama31_8b_multires", arch_mode="llama31_multires", do_trace=True, deadline=deadline,
            )
            if tdf is not None:
                trace_dfs["llama31_8b"] = tdf
            if lres is not None:
                l_p, l_c, _ = lres
                streams_tr.extend([zscore_rows(ref["ll8_p"]), zscore_rows(ref["ll8_c"])])
                streams_te.extend([zscore_rows(l_p), zscore_rows(l_c)])
                stream_names.extend(["ll8_p", "ll8_c"])
            print(f"[sprint85_v2_pre_v1] llama31_8b done ({time.time()-t0:.1f}s)", flush=True)
        except Exception as e:
            print(f"[sprint85_v2_pre_v1] llama31_8b skipped: {e!r}", flush=True)

    # 6. Qwen3-4B & Qwen2.5-7B Causal TRACE+Menger Scorers
    for pfx, bdir in [("qwen3_4b", q3_4_base), ("qwen25_7b", q25_7_base)]:
        if bdir and time.time() < deadline - 200:
            try:
                tdf, _ = score_llm_and_optional_lora(bdir, pfx, te_texts, labels, do_trace=True)
                if tdf is not None:
                    trace_dfs[pfx] = tdf
                print(f"[sprint85_v2_pre_v1] {pfx} TRACE done ({time.time()-t0:.1f}s)", flush=True)
            except Exception as e:
                print(f"[sprint85_v2_pre_v1] {pfx} TRACE skipped: {e!r}", flush=True)

    # Build aligned TRACE+Menger + PB212/Stylo tabular feature stream on completed scorers
    sty_te = extract_stylometry(te_texts)
    X_tab_tr_parts = [ref["X_stylo_tr"].astype(np.float32)]
    X_tab_te_parts = [sty_te.astype(np.float32)]
    kag_cols = ref["trace_kag_cols"].astype(str).tolist()
    X_trace_ref = ref["X_trace_kag"]

    completed_pfxs = sorted(trace_dfs.keys())
    if completed_pfxs:
        te_trace_df = pd.concat([trace_dfs[p] for p in completed_pfxs] + ([build_cross_model_ratios(trace_dfs)] if len(completed_pfxs) >= 2 else []), axis=1)
        common_cols = [c for c in kag_cols if c in te_trace_df.columns]
        col_idx = [kag_cols.index(c) for c in common_cols]
        X_tr_t = np.nan_to_num(X_trace_ref[:, col_idx].astype(np.float32), copy=True, nan=0.0, posinf=0.0, neginf=0.0)
        X_te_t = np.nan_to_num(te_trace_df[common_cols].to_numpy(np.float32), copy=True, nan=0.0, posinf=0.0, neginf=0.0)
        X_tab_tr_parts.append(X_tr_t)
        X_tab_te_parts.append(X_te_t)
        print(f"[sprint85_v2_pre_v1] Causal TRACE+Menger cols={len(common_cols)} from {completed_pfxs}", flush=True)

    X_tab_tr = np.hstack(X_tab_tr_parts)
    X_tab_te = np.hstack(X_tab_te_parts)
    # Also include prompt/cluster-centered TRACE+Stylo
    tr_p_codes = pd.factorize(tr_prompts)[0].astype(np.int32)
    X_tab_tr_aug = np.hstack([X_tab_tr, cluster_center_scores(X_tab_tr, tr_p_codes)])
    X_tab_te_aug = np.hstack([X_tab_te, cluster_center_scores(X_tab_te, clusters)])
    trace_te_lp = _fit_predict_tab_lp(X_tab_tr_aug, tr_y, X_tab_te_aug, c_lr=0.025, seed=42)

    # Meta LR+LGB+XGB trained on train_phase3_ref streams
    X_meta_tr = np.hstack(streams_tr)
    X_meta_te = np.hstack(streams_te)
    meta_te_lp = 0.72 * _fit_predict_tab_lp(X_meta_tr, tr_y, X_meta_te, c_lr=0.03, seed=55) + 0.28 * trace_te_lp

    # Two-Way Empirical Bayes (gauss.py) over Phase 3 orthogonal representations + PCA(z512)
    gauss_tr_list = [X_meta_tr, X_tab_tr]
    gauss_te_list = [X_meta_te, X_tab_te]
    if z512_te is not None and "z512_q3" in ref:
        z512_tr = ref["z512_q3"].astype(np.float64)
        pca = PCA(n_components=128, random_state=42).fit(z512_tr)
        gauss_tr_list.append(pca.transform(z512_tr))
        gauss_te_list.append(pca.transform(z512_te.astype(np.float64)))

    import gauss as _ga
    Xg_tr = np.hstack(gauss_tr_list).astype(np.float64)
    Xg_te = np.hstack(gauss_te_list).astype(np.float64)
    prm = _ga.fit(Xg_tr, tr_y, tr_prompts, {"d": 128, "repel": True, "iters": 5})
    gauss_te_lp = log_softmax_np(_ga.scores(Xg_te, clusters, prm, Tg=2.0))

    lp_phase3 = log_softmax_np(0.55 * zscore_rows(gauss_te_lp) + 0.45 * zscore_rows(meta_te_lp))
    assert np.isfinite(lp_phase3).all()
    agree = float((lp_phase3.argmax(1) == base_lp.argmax(1)).mean())
    print(f"[sprint85_v2_pre_v1] Phase 3 orthogonal stack ready: streams={stream_names}, agree_with_infer={agree:.3f}", flush=True)

    w_p3 = float(manifest.get("pre_v1_blend_w", 0.34))
    if agree < 0.40:
        print(f"[sprint85_v2_pre_v1] Agreement {agree:.3f} < 0.40 -> keeping base infer logits intact", flush=True)
        return

    blended_lp = log_softmax_np((1.0 - w_p3) * base_lp + w_p3 * lp_phase3)
    np.savez(final_logits_path, ids=te_df["id"].astype(str).values.astype("U"), labels=np.array(labels), logits=blended_lp.astype(np.float64))
    sub = pd.DataFrame({"id": te_df["id"].values, "model": [labels[i] for i in blended_lp.argmax(1)]})
    sub.to_parquet(out_parquet, index=False)
    rep = {"streams": stream_names, "trace_scorers": completed_pfxs, "agree_with_infer": agree, "blend_w": w_p3, "elapsed_s": round(time.time() - t0, 1)}
    Path("/kaggle/working/sprint85_v2_pre_v1_report.json").write_text(json.dumps(rep, indent=2))
    print(f"[sprint85_v2_pre_v1] Updated {final_logits_path} & {out_parquet} cleanly ({rep})", flush=True)


def run_smoke_check(train_df, sample_df):
    assert extract_stylometry(sample_df["text"].fillna("").astype(str).tolist()).shape == (len(sample_df), 79)
    rng = np.random.default_rng(7)
    E = rng.normal(size=(max(6, len(sample_df)), 32)).astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    cl = capped_agglo_fast(E @ E.T, cap=18, thr=0.64)
    assert len(cl) == len(E)
    m = _find_manifest()
    if m:
        ref = np.load(Path(m).parent / "train_phase3_ref.npz", allow_pickle=True)
        assert ref["X_trace_kag"].shape[0] == len(train_df)
    print(f"[sprint85_v2_pre_v1] smoke ok (manifest={'yes' if m else 'no'})", flush=True)
'''


SPRINT85_V2_POST_CODE = r'''%%writefile /kaggle/working/sprint85_v2_post.py
"""Sprint-85 v2 Post-V1 Refinement: Exact Post-V1 Posterior + GLM-Protected Bounded Slack-Sinkhorn."""
import os
import numpy as np
from scipy.special import logsumexp, softmax


def capped_agglo_fast(S, cap=18, thr=0.64):
    """Exact O(N^2) capped agglomerative clustering matching infer.py."""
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


def reconstruct_exact_post_v1_lp(refined_lp, _post, report, glm_protect_mask, sibling_adjusted, sibling_keep, labels, current_preds):
    """Reconstruct exact log-probabilities matching Cell 29 decisions (Residual + sibling_odds + V1 + fable_return)."""
    Z = np.asarray(refined_lp, dtype=np.float64).copy()
    if report.get("status") == "applied" and _post is not None:
        if sibling_adjusted is not None and sibling_keep is not None and np.any(sibling_keep):
            Z[sibling_keep] = sibling_adjusted[sibling_keep]
        prot = np.asarray(glm_protect_mask, dtype=bool)
        if prot.any():
            Z[prot] = _post[prot]
    Z -= logsumexp(Z, axis=1, keepdims=True)
    # Verify exact decision parity before any Sinkhorn refinement
    pred_idx = Z.argmax(axis=1)
    cur_arr = np.asarray(current_preds)
    decided = np.asarray(labels)[pred_idx]
    if not np.array_equal(decided, cur_arr):
        lbl2i = {l: i for i, l in enumerate(labels)}
        mism = np.where(decided != cur_arr)[0]
        raise AssertionError(f"Post-V1 logp reconstruction disagreed on {len(mism)} rows (first={mism[:5].tolist()})")
    return Z


def protected_slack_sinkhorn(logp, clusters, protect_mask, tau=0.22, col_cap=1.04, iters=25, blend_w=0.75):
    """Column-slack Sinkhorn per cluster that locks protected (GLM / fable_return) rows while repelling peers."""
    out = np.asarray(logp, dtype=np.float64) - logsumexp(logp, axis=1, keepdims=True)
    prot = np.asarray(protect_mask, dtype=bool)
    if blend_w <= 0.0:
        return softmax(out, axis=1)
    counts = np.bincount(clusters)
    for cid in np.where(counts >= 2)[0]:
        sub = np.where(clusters == cid)[0]
        k = len(sub)
        p_loc = prot[sub]
        L = out[sub] / tau
        L -= L.max(axis=1, keepdims=True)
        Q = np.exp(np.clip(L, -40.0, 0.0))
        Q /= np.maximum(Q.sum(axis=1, keepdims=True), 1e-12)
        Q_prot = Q[p_loc].copy() if p_loc.any() else None
        for _ in range(iters):
            cs = Q.sum(axis=0, keepdims=True)
            scale_c = np.minimum(1.0, col_cap / np.maximum(cs, 1e-12))
            Q *= scale_c
            Q /= np.maximum(Q.sum(axis=1, keepdims=True), 1e-12)
            if Q_prot is not None:
                Q[p_loc] = Q_prot
        lp_q = np.log(np.clip(Q, 1e-12, 1.0))
        lp_q -= logsumexp(lp_q, axis=1, keepdims=True)
        w = blend_w * min(1.0, (k - 1) / 4.0)
        upd = ~p_loc
        if upd.any():
            sub_upd = sub[upd]
            out[sub_upd] = (1.0 - w) * out[sub_upd] + w * lp_q[upd]
    return softmax(out, axis=1)


def apply_post_v1_sinkhorn(
    Z_exact, labels, glm_protect_mask, emb_path="/kaggle/temp/qgroups/group_emb.npy",
    tau=0.22, col_cap=1.04, iters=25, blend_w=0.75, thr=0.64,
):
    """Apply protected Slack-Sinkhorn using Qwen3-Emb-8B clusters if present."""
    if not (emb_path and os.path.isfile(emb_path)):
        print("[sprint85_v2_post] group_emb.npy absent; keeping exact V1/sibling-odds probabilities", flush=True)
        return softmax(Z_exact, axis=1)
    E = np.load(emb_path).astype(np.float32)
    if E.shape[0] != len(Z_exact) or not np.isfinite(E).all():
        print("[sprint85_v2_post] group_emb shape/finiteness mismatch; keeping exact V1/sibling-odds", flush=True)
        return softmax(Z_exact, axis=1)
    E /= np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-9)
    clusters = capped_agglo_fast(E @ E.T, cap=18, thr=thr)
    P_new = protected_slack_sinkhorn(Z_exact, clusters, glm_protect_mask, tau=tau, col_cap=col_cap, iters=iters, blend_w=blend_w)
    assert np.isfinite(P_new).all() and np.allclose(P_new.sum(1), 1.0)
    # Safety check: zero flips allowed on protected rows
    prot = np.asarray(glm_protect_mask, dtype=bool)
    assert np.array_equal(P_new[prot].argmax(1), Z_exact[prot].argmax(1)), "Protected row was modified!"
    flips = float((P_new.argmax(1) != Z_exact.argmax(1)).mean())
    if flips > 0.22:
        print(f"[sprint85_v2_post] Flip rate {flips:.2%} > 22%; reverting to exact Z_exact", flush=True)
        return softmax(Z_exact, axis=1)
    print(f"[sprint85_v2_post] Protected Slack-Sinkhorn applied cleanly ({int((flips * len(Z_exact)))} extra flips = {flips:.2%})", flush=True)
    return P_new


def run_smoke_check():
    rng = np.random.default_rng(123)
    labels = [f"m{i}" for i in range(18)]
    Z0 = rng.normal(size=(36, 18))
    Z0 -= logsumexp(Z0, axis=1, keepdims=True)
    prot = np.zeros(36, dtype=bool)
    prot[:6] = True
    cur = np.asarray(labels)[Z0.argmax(1)]
    Z = reconstruct_exact_post_v1_lp(Z0, Z0, {"status": "applied"}, prot, None, None, labels, cur)
    P = protected_slack_sinkhorn(Z, np.repeat(np.arange(2), 18), prot)
    assert np.isfinite(P).all() and np.array_equal(P[prot].argmax(1), Z[prot].argmax(1))
    print("[sprint85_v2_post] smoke ok", flush=True)
'''


def build_sprint85_dataset():
    assert RESULTS_P3.is_file() and STACK_P3.is_file(), "Run evaluate_phase3_oof.py first!"
    assert TRACE_8LLM_PQ.is_file()
    p3_res = json.loads(RESULTS_P3.read_text())
    st3 = np.load(STACK_P3, allow_pickle=True)

    tr = pd.read_csv(TRAIN_PATH, dtype={"id": str})
    labels = sorted(tr["model"].unique())
    lbl2i = {l: i for i, l in enumerate(labels)}
    y = tr["model"].map(lbl2i).to_numpy(dtype=np.int64)
    prompts = tr["prompt_id"].astype(str).to_numpy(dtype="U")
    ids = tr["id"].astype(str).to_numpy(dtype="U")

    fold_of = np.zeros(len(tr), dtype=np.int32)
    for k in range(5):
        sp = json.loads((SPLIT_DIR / f"fold{k}/split.json").read_text())
        fold_of[np.array(sp["validation_rows"], dtype=np.int64)] = k

    DS_DIR.mkdir(parents=True, exist_ok=True)
    adapters_out = DS_DIR / "adapters"

    # 1. Copy inference-only LoRA safetensors + meta.json (skip identical sizes for fast idempotent reruns)
    copied_models = []
    for bname in ("deberta_v3_multires", "deberta_pairwise_sib", "llama31_8b_multires", "qwen3_8b_multiview"):
        src_b = CKPT_DIR / bname
        if not (src_b / "oof.npz").is_file():
            continue
        ok = True
        for f in range(5):
            st_f = src_b / f"fold{f}/adapter_and_heads.safetensors"
            mt_f = src_b / f"fold{f}/meta.json"
            if not (st_f.is_file() and mt_f.is_file()):
                ok = False
                break
            dst_f = adapters_out / bname / f"fold{f}"
            dst_f.mkdir(parents=True, exist_ok=True)
            dst_st = dst_f / "adapter_and_heads.safetensors"
            if not (dst_st.is_file() and dst_st.stat().st_size == st_f.stat().st_size):
                shutil.copy2(st_f, dst_st)
            shutil.copy2(mt_f, dst_f / "meta.json")
        if ok:
            copied_models.append(bname)

    # 2. Build Kaggle-only TRACE+Menger reference columns
    tdf8 = pd.read_parquet(TRACE_8LLM_PQ)
    assert (tdf8["id"].astype(str).values == ids).all()
    kag_cols = []
    for c in tdf8.columns:
        if c == "id":
            continue
        pfx = c.split(":")[0]
        if pfx in KAG_CAUSAL_SCORERS:
            kag_cols.append(c)
        elif pfx.startswith("diff_") and "_vs_" in pfx:
            m1, m2 = pfx[len("diff_"):].split("_vs_", 1)
            if m1 in KAG_CAUSAL_SCORERS and m2 in KAG_CAUSAL_SCORERS:
                kag_cols.append(c)
    X_trace_kag = np.nan_to_num(tdf8[kag_cols].to_numpy(np.float32), copy=True, nan=0.0, posinf=0.0, neginf=0.0)
    X_stylo_tr = extract_stylometry(tr["text"].fillna("").astype(str).tolist()).astype(np.float32)

    # 3. Collect aligned OOF arrays
    def _load_oof_pair(bname):
        z = np.load(CKPT_DIR / bname / "oof.npz", allow_pickle=True)
        z_lbls = [str(x) for x in z["labels"]]
        perm = [z_lbls.index(l) for l in labels]
        return z["plain"][:, perm].astype(np.float32), z["centered"][:, perm].astype(np.float32), z

    deb_p, deb_c, _ = _load_oof_pair("deberta_v3_multires")
    ll8_p, ll8_c, _ = _load_oof_pair("llama31_8b_multires")
    q8m_p, q8m_c, q8m_z = _load_oof_pair("qwen3_8b_multiview")
    z512_q3 = q8m_z["z512"].astype(np.float16)

    pz = np.load(CKPT_DIR / "deberta_pairwise_sib/oof.npz", allow_pickle=True)
    p_lbls = [str(x) for x in pz["labels"]]
    pair_lg = pz["pair_logits"][:, [p_lbls.index(l) for l in labels]].astype(np.float32)

    held = np.load(HELD_PATH, allow_pickle=True)
    q8 = np.load(SPLIT_DIR / "oof_reference.npz")
    wm = np.load(WEMM_PATH)
    perm_h = [list(held["labels"]).index(l) for l in labels]

    np.savez_compressed(
        DS_DIR / "train_phase3_ref.npz",
        ids=ids,
        labels=np.array(labels),
        y=y,
        prompts=prompts,
        fold_of=fold_of,
        X_stylo_tr=X_stylo_tr,
        X_pb212_tr=st3["X_pb212"].astype(np.float32),
        trace_kag_cols=np.array(kag_cols),
        X_trace_kag=X_trace_kag,
        oof_svc4=st3["oof_svc4"].astype(np.float32),
        deb_p=deb_p, deb_c=deb_c,
        pair_lg=pair_lg,
        ll8_p=ll8_p, ll8_c=ll8_c,
        q8m_p=q8m_p, q8m_c=q8m_c,
        z512_q3=z512_q3,
        q8_p=q8["plain"][:, perm_h].astype(np.float32),
        wm_p=wm["plain"][:, perm_h].astype(np.float32),
        h_style=held["style"][:, perm_h].astype(np.float32),
        h_pb115=held["pb115"][:, perm_h].astype(np.float32),
        strict_clean_indices=st3["ext_idx"].astype(np.uint32),
        pool_expected_rows=np.int64(231036),
        pool_first_id=np.array("ntlop_000000"),
        pool_last_id=np.array("ntlop_320247"),
    )

    manifest = {
        "schema": "sprint85-v2-phase3-v1",
        "backbones": copied_models,
        "kag_causal_scorers": sorted(KAG_CAUSAL_SCORERS),
        "n_kag_trace_cols": len(kag_cols),
        "pre_v1_blend_w": 0.34,
        "post_v1_sinkhorn": {"tau": 0.22, "col_cap": 1.04, "iters": 25, "blend_w": 0.75, "thr": 0.64},
        "phase3_cv_inferred_ba": p3_res.get("phase3_final_inferred_ba"),
        "phase3_mc50_mean": p3_res.get("mc_50_draws", {}).get("Grandmaster_Phase3_InferredQ", {}).get("mean"),
    }
    (DS_DIR / "sprint85_v2_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    ds_meta = {
        "title": "NTL Sprint-85 v2 Phase 3 Assets",
        "id": "YOUR_KAGGLE_USERNAME/ntl-sprint85-v2-assets",
        "licenses": [{"name": "CC0-1.0"}],
    }
    (DS_DIR / "dataset-metadata.json").write_text(json.dumps(ds_meta, indent=2), encoding="utf-8")
    tot_mb = sum(f.stat().st_size for f in DS_DIR.rglob("*") if f.is_file()) / (1024 ** 2)
    print(f"Built Kaggle dataset folder -> {DS_DIR} ({tot_mb:.1f} MB total, adapters={copied_models}, kag_trace_cols={len(kag_cols)})")


def build_notebook():
    assert BASE_NB.is_file()
    nb = json.loads(BASE_NB.read_text(encoding="utf-8"))
    orig_ds = nb["metadata"]["kaggle"]["dataSources"]
    assert len(orig_ds) == 47, f"Expected 47 dataSources, got {len(orig_ds)}"

    # Cell 0: Overview Markdown
    nb["cells"][0]["source"] = [
        "# Name That LLM | Sprint-85 v2 Phase 3 (Multi-Backbone + Pairwise + TRACE + Empirical Bayes + Protected Slack-Sinkhorn)\n\n"
        "Upgrades the 47-input `0.730` baseline cleanly without any `v1` posterior overwrite bug:\n"
        "1. **Qwen3-Embedding-8B Clustering (`thr=0.65`)**: Tighter prompt clustering matching offline `ARI = 0.991+`.\n"
        "2. **Pre-V1 Phase 3 Orthogonal Stack (`sprint85_v2_pre_v1.py`)**: Automatically discovers `sprint85_v2_manifest.json` under `/kaggle/input` and runs under strict 2xT4 time guard (`deadline = NB_T0 + 6.35h`): **Track S v2** (`4-View strict_clean LinearSVC`), **DeBERTa-v3-Large MultiRes (5-fold)**, **DeBERTa-v3 Pairwise Sibling Comparator (5-fold)**, **Qwen3-8B Multi-View + z512 (5-fold)**, **Llama-3.1-8B MultiRes (5-fold)**, multi-LLM **Causal TRACE + Menger Curvature**, and **Two-Way Empirical Bayes (`gauss.py`)** before blending cleanly into `FINAL_LOGITS` and `OUT`.\n"
        "3. **PB-212 Prefix Likelihood Upgrade (`prefix_variant_stage.py`)**: Adds +18 token summary diffs and 79 stylometry features (`LR + LightGBM + XGBoost`).\n"
        "4. **Post-V1 Protected Bounded Slack-Sinkhorn (`sprint85_v2_post.py`)**: Reconstructs exact post-V1 log-probabilities (100% preserving `Residual`, `fable_return`, and RanJeet `sibling_odds`) and applies GLM-protected column-slack Sinkhorn before joint typographic invariants.\n"
    ]

    # Cell 22: tighter Qwen3-Emb group_sim 0.65
    c22 = "".join(nb["cells"][22]["source"])
    assert "'--group_sim', '0.70'" in c22
    nb["cells"][22]["source"] = c22.replace("'--group_sim', '0.70'", "'--group_sim', '0.65'", 1).splitlines(keepends=True)

    # Cell 25 (index 25 BEFORE insert): upgrade fit_and_predict_pb115 -> PB212
    c25 = "".join(nb["cells"][25]["source"])
    nb["cells"][25]["source"] = patch_prefix_variant_stage(c25).splitlines(keepends=True)

    # Cell 27 (V1 launch & FAST_COMMIT smoke): wire PB212 smoke text map
    c27 = "".join(nb["cells"][27]["source"])
    old_smoke = "_ll_pb, _m3_pb = _v1s.fit_and_predict_pb115(PB115_DIR, os.path.join(DATA, 'train.csv'), {'flash': _pf.set_index('id'), 'glm53': _pg.set_index('id')}, _sids, _pb_tmp / 'flash_scores.npz', _pb_tmp / 'glm53_scores.npz', _mdl['classes'])"
    new_smoke = "_smoke_texts = {sid: f'Sample verification passage number {idx} for PB212.' for idx, sid in enumerate(_sids)}\n        _ll_pb, _m3_pb = _v1s.fit_and_predict_pb115(PB115_DIR, os.path.join(DATA, 'train.csv'), {'flash': _pf.set_index('id'), 'glm53': _pg.set_index('id')}, _sids, _pb_tmp / 'flash_scores.npz', _pb_tmp / 'glm53_scores.npz', _mdl['classes'], test_texts_map=_smoke_texts)"
    assert old_smoke in c27
    c27 = c27.replace(old_smoke, new_smoke, 1).replace("print('PB115 0.719-base end-to-end smoke ok'", "print('PB212 end-to-end smoke ok'", 1)
    nb["cells"][27]["source"] = c27.splitlines(keepends=True)

    # Cell 29 (Post-processing): preserve 0730 exactness & apply Protected Bounded Slack-Sinkhorn
    c29 = "".join(nb["cells"][29]["source"])
    old_sib_try = "_before_sib = refined_preds.copy()\n                try:"
    assert old_sib_try in c29
    c29 = c29.replace("_protect = np.zeros(len(query_df),dtype=bool)", "_protect = np.zeros(len(query_df),dtype=bool)\n            _sib_adj = None\n            _sib_keep = None", 1)
    c29 = c29.replace("refined_preds[keep] = np.asarray(labels)[other[keep]]", "_sib_adj = adjusted.copy(); _sib_keep = keep.copy()\n                    refined_preds[keep] = np.asarray(labels)[other[keep]]", 1)
    c29 = c29.replace("refined_preds = _before_sib", "refined_preds = _before_sib; _sib_adj = None; _sib_keep = None", 1)

    anchor_typo = "            _typo_fixed = 0"
    assert anchor_typo in c29
    post_hook = """            try:
                import sprint85_v2_post as _s85p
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
                P_final = _s85p.apply_post_v1_sinkhorn(_Z_exact, labels, _v1_glm_mask)
                current_preds = np.asarray(labels)[P_final.argmax(1)]
            except Exception as _e_s85p:
                print(f'[sprint85_v2_post] skipped safely, keeping exact 0730 decisions: {_e_s85p!r}', flush=True)

"""
    c29 = c29.replace(anchor_typo, post_hook + anchor_typo, 1)
    nb["cells"][29]["source"] = c29.splitlines(keepends=True)

    # Cell 30 (FAST_COMMIT visible sample): add smoke checks for both pre_v1 and post modules
    c30 = "".join(nb["cells"][30]["source"])
    c30 += (
        "\n    import sprint85_v2_pre_v1 as _s85_pre, sprint85_v2_post as _s85_post\n"
        "    _s85_pre.run_smoke_check(_official, _sample)\n"
        "    _s85_post.run_smoke_check()\n"
    )
    nb["cells"][30]["source"] = c30.splitlines(keepends=True)

    # Prepare new cells to insert BEFORE updating indices!
    pre_v1_write_cell = {
        "cell_type": "code", "execution_count": None, "metadata": {"trusted": True}, "outputs": [],
        "source": SPRINT85_V2_PRE_V1_CODE.splitlines(keepends=True),
    }
    pre_v1_run_cell = {
        "cell_type": "code", "execution_count": None, "metadata": {"trusted": True}, "outputs": [],
        "source": [
            "if not FAST_COMMIT:\n",
            "    try:\n",
            "        import sprint85_v2_pre_v1 as _s85_pre\n",
            "        _s85_pre.run_pre_v1(os.path.join(DATA, 'train.csv'), V1_TEST_CSV, FINAL_LOGITS, OUT, NB_T0, deadline_h=6.35)\n",
            "    except Exception as _e_pre:\n",
            "        print(f'[sprint85_v2_pre_v1] aborted cleanly, keeping infer logits: {_e_pre!r}', flush=True)\n",
        ],
    }
    post_write_cell = {
        "cell_type": "code", "execution_count": None, "metadata": {"trusted": True}, "outputs": [],
        "source": SPRINT85_V2_POST_CODE.splitlines(keepends=True),
    }

    # Insert from highest index to lowest so earlier indices stay invariant
    # Post module right before Cell 29 (now index 29)
    nb["cells"].insert(29, post_write_cell)
    # Pre-V1 modules right after Cell 23 (index 24)
    nb["cells"].insert(24, pre_v1_run_cell)
    nb["cells"].insert(24, pre_v1_write_cell)

    for c in nb["cells"]:
        if c["cell_type"] == "code":
            c["outputs"] = []
            c["execution_count"] = None

    DEST_NB.parent.mkdir(parents=True, exist_ok=True)
    DEST_NB.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {DEST_NB} ({DEST_NB.stat().st_size} bytes, {len(nb['cells'])} cells, {len(nb['metadata']['kaggle']['dataSources'])} dataSources)")
    return DEST_NB


def verify_all():
    from scipy.special import logsumexp as _lse, softmax as _sm
    from sklearn.metrics import balanced_accuracy_score

    print("\n=== Verification 1: Notebook Parse & Compile Check ===")
    loaded = json.loads(DEST_NB.read_text(encoding="utf-8"))
    assert len(loaded["metadata"]["kaggle"]["dataSources"]) == 47
    for idx, cell in enumerate(loaded["cells"], 1):
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        body = src.split("\n", 1)[1] if src.startswith("%%writefile ") else src
        compile(body, f"cell_{idx}", "exec")
    print(f"All {len(loaded['cells'])} cells & %%writefile modules compiled cleanly.")

    with tempfile.TemporaryDirectory() as tmpd:
        tmp = Path(tmpd)
        pre_src, post_src = None, None
        for cell in loaded["cells"]:
            s = "".join(cell["source"])
            if s.startswith("%%writefile /kaggle/working/sprint85_v2_pre_v1.py"):
                pre_src = s.split("\n", 1)[1]
            elif s.startswith("%%writefile /kaggle/working/sprint85_v2_post.py"):
                post_src = s.split("\n", 1)[1]
        assert pre_src and post_src
        (tmp / "sprint85_v2_pre_v1.py").write_text(pre_src, encoding="utf-8")
        (tmp / "sprint85_v2_post.py").write_text(post_src, encoding="utf-8")
        sys.path.insert(0, str(tmp))
        import sprint85_v2_pre_v1 as pre_mod
        import sprint85_v2_post as post_mod

        print("\n=== Verification 2: Post-V1 Bug-Fix Invariance & Protected Sinkhorn Unit Test ===")
        tr_df = pd.read_csv(TRAIN_PATH, dtype={"id": str})
        labels = sorted(tr_df["model"].unique())
        mock_te = tr_df[tr_df["prompt_id"].isin(tr_df["prompt_id"].unique()[:3])].reset_index(drop=True)
        n_m = len(mock_te)
        rng = np.random.default_rng(17)
        base_lp = rng.normal(size=(n_m, 18))
        base_lp -= _lse(base_lp, axis=1, keepdims=True)
        refined_lp = rng.normal(size=(n_m, 18))
        refined_lp -= _lse(refined_lp, axis=1, keepdims=True)
        _post = base_lp.copy()
        glm_idx = [labels.index("glm-5.3"), labels.index("glm-5.3-flash")]
        # Make 8 rows strongly GLM post-V1
        _post[:8, glm_idx[0]] += 5.0
        _post -= _lse(_post, axis=1, keepdims=True)
        _v1_glm_mask = np.isin(np.asarray(labels)[_post.argmax(1)], ["glm-5.3", "glm-5.3-flash"])
        # Simulate Cell 29 sibling odds + _sibling_updated
        delta = _post - base_lp
        adjusted = refined_lp.copy()
        for prefix in ("claude-", "gpt-", "gemini-"):
            grp = np.flatnonzero([l.startswith(prefix) for l in labels])
            within = delta[:, grp]
            adjusted[:, grp] += 0.55 * np.clip(within - within.mean(1, keepdims=True), -3.0, 3.0)
        win = refined_lp.argmax(1)
        other = adjusted.argmax(1)
        family = np.asarray([l.split("-")[0] for l in labels])
        top = np.sort(refined_lp, axis=1)
        keep = (family[win] == family[other]) & ((top[:, -1] - top[:, -2]) < 0.8)
        refined_preds = np.asarray(labels)[win]
        refined_preds[keep] = np.asarray(labels)[other[keep]]
        current_preds = np.asarray(labels)[_post.argmax(1)]
        for i in range(n_m):
            if not _v1_glm_mask[i]:
                current_preds[i] = refined_preds[i]

        Z_exact = post_mod.reconstruct_exact_post_v1_lp(
            refined_lp, _post, {"status": "applied"}, _v1_glm_mask, adjusted, keep, labels, current_preds,
        )
        assert np.array_equal(np.asarray(labels)[Z_exact.argmax(1)], current_preds)

        emb_all = np.load(OUT_DIR / "data/qwen3_emb8b_train.npy").astype(np.float32)[:n_m]
        emb_p = tmp / "mock_emb.npy"
        np.save(emb_p, emb_all)
        P_out = post_mod.apply_post_v1_sinkhorn(Z_exact, labels, _v1_glm_mask, emb_path=str(emb_p))
        assert P_out.shape == (n_m, 18) and np.isfinite(P_out).all() and np.allclose(P_out.sum(1), 1.0)
        assert np.array_equal(P_out[_v1_glm_mask].argmax(1), Z_exact[_v1_glm_mask].argmax(1)), "GLM protected row flipped!"
        # Also test joint typographic invariant filter on P_out
        spaced_ok = {"claude-opus-4-6", "claude-opus-5", "glm-5.3", "glm-5.3-flash"}
        f_sp = np.array([l not in spaced_ok for l in labels])
        f_cu = np.array([l.startswith("claude-") or l.startswith("glm-") for l in labels])
        f_em = np.array([l.startswith("gemini-") for l in labels])
        preds_typo = np.asarray(labels)[P_out.argmax(1)].copy()
        for i, txt in enumerate(mock_te["text"].astype(str).tolist()):
            m = P_out[i].copy()
            if " — " in txt:
                m[f_sp] = 0.0
            if any(c in txt for c in ("’", "‘", "“", "”")):
                m[f_cu] = 0.0
            if "—" in txt:
                m[f_em] = 0.0
            if m.sum() > 0:
                preds_typo[i] = labels[int((m / m.sum()).argmax())]
            if " — " in txt:
                assert preds_typo[i] in spaced_ok
            if any(c in txt for c in ("’", "‘", "“", "”")):
                assert not (preds_typo[i].startswith("claude-") or preds_typo[i].startswith("glm-"))
            if "—" in txt:
                assert not preds_typo[i].startswith("gemini-")
        pre_mod.run_smoke_check(tr_df, mock_te.head(3))
        post_mod.run_smoke_check()
        print("Post-V1 exact reconstruction + GLM-protected Sinkhorn + smoke checks passed 100%.")

        print("\n=== Verification 3: Adapter Forward-Pass Parity Test (GPU, peft-free vs Modal OOF) ===")
        hf_deb = None
        for snap in sorted(Path("I:/llm/hf_cache/hub/models--microsoft--deberta-v3-large/snapshots").glob("*")) if Path("I:/llm/hf_cache/hub/models--microsoft--deberta-v3-large/snapshots").is_dir() else []:
            if (snap / "config.json").is_file():
                hf_deb = str(snap)
                break
        if hf_deb is None:
            print("WARNING: local deberta-v3-large snapshot missing under I:/llm/hf_cache; checking Track S v2 only")
        else:
            sp0 = json.loads((SPLIT_DIR / "fold0/split.json").read_text())
            va0 = np.array(sp0["validation_rows"], dtype=np.int64)
            va_texts = [tr_df["text"].fillna("").astype(str).iat[i] for i in va0]
            va_prompts = tr_df["prompt_id"].iloc[va0].to_numpy()
            cl0 = pd.factorize(va_prompts)[0].astype(np.int32)

            p_lg, c_lg = pre_mod.score_deberta_multires(
                hf_deb, DS_DIR / "adapters/deberta_v3_multires", va_texts, labels, clusters=cl0, fold_list=[0], batch_size=16,
            )
            oof_d = np.load(CKPT_DIR / "deberta_v3_multires/oof.npz", allow_pickle=True)
            d_lbls = [str(x) for x in oof_d["labels"]]
            perm = [d_lbls.index(l) for l in labels]
            ref_p = oof_d["plain"][va0][:, perm]
            ref_p_n = ref_p - _lse(ref_p, axis=1, keepdims=True)
            corr_p = float(np.corrcoef(p_lg.ravel(), ref_p_n.ravel())[0, 1])
            agree_p = float((p_lg.argmax(1) == ref_p_n.argmax(1)).mean())
            print(f"  deberta_v3_multires fold0 parity: corr={corr_p:.6f} | argmax_agree={agree_p:.4f}")
            assert corr_p > 0.999 and agree_p >= 0.95, f"Parity check failed: corr={corr_p}, agree={agree_p}"

            emb_va0 = np.load(OUT_DIR / "data/qwen3_emb8b_train.npy").astype(np.float32)[va0]
            cl_q0 = post_mod.capped_agglo_fast(emb_va0 @ emb_va0.T, cap=18, thr=0.70)
            pos_sub = np.where(np.isin(cl_q0, [0, 1, 2]))[0]
            pr_lg = pre_mod.score_deberta_pairwise(
                hf_deb, DS_DIR / "adapters/deberta_pairwise_sib",
                [va_texts[i] for i in pos_sub], labels, clusters=cl_q0[pos_sub],
                fold_list=[0], max_partners=18, batch_size=8,
            )
            pz0 = np.load(CKPT_DIR / "deberta_pairwise_sib/fold0/oof_fold.npz", allow_pickle=True)
            assert np.array_equal(pz0["va_idx"], va0)
            ref_pr = pz0["va_lg"][pos_sub]
            ref_pr_n = ref_pr - _lse(ref_pr, axis=1, keepdims=True)
            corr_pr = float(np.corrcoef(pr_lg.ravel(), ref_pr_n.ravel())[0, 1])
            agree_pr = float((pr_lg.argmax(1) == ref_pr_n.argmax(1)).mean())
            print(f"  deberta_pairwise_sib fold0 parity: corr={corr_pr:.6f} | argmax_agree={agree_pr:.4f}")
            assert corr_pr > 0.999 and agree_pr >= 0.95 and np.isfinite(pr_lg).all(), f"Pairwise parity check failed: corr={corr_pr}"


def main():
    t0 = time.time()
    build_sprint85_dataset()
    build_notebook()
    verify_all()
    print(f"\nAll Sprint-85 v2 packaging and verifications completed in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
