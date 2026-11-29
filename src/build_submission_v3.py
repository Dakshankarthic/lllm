"""Package Phase 4 inference dataset and build/verify Sprint-85 v3 Kaggle submission notebook."""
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
from build_submission_v1 import patch_prefix_variant_stage
from evaluate_phase4_oof import (
    POOL_PATH,
    SIBLING_CLUSTERS,
    extract_mmd_views_oof,
    fit_antiswap_models,
    zscore_rows,
)
from run_phase1_tracks import extract_stylometry

OUT_DIR = Path("I:/llm/sprint_85")
BASE_NB = v2.BASE_NB
RESULTS_P4 = OUT_DIR / "results/phase4_atlas_mmd_results.json"
STACK_P4 = OUT_DIR / "data/phase4_oof_stack.npz"
STACK_P3 = v2.STACK_P3
TRACE_8LLM_PQ = v2.TRACE_8LLM_PQ
CKPT_DIR = v2.CKPT_DIR
TRAIN_PATH = v2.TRAIN_PATH
SPLIT_DIR = v2.SPLIT_DIR

DS_DIR = OUT_DIR / "kaggle_dataset_sprint85_v3"
DEST_NB = OUT_DIR / "submissions/ntl_sprint85_v3_atlas_mmd_085plus.ipynb"


SPRINT85_V3_PRE_V1_CODE = r'''%%writefile /kaggle/working/sprint85_v3_pre_v1.py
"""Sprint-85 v3 Pre-V1 Stage: Phase 4 Stanford 4-View String-Kernel MMD^2 + Multi-Backbone + TRACE + Two-Way EB."""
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
    "generally", "specifically", "importantly", "notably", "indeed", "rather",
    "instead", "meanwhile", "furthermore", "additionally", "essentially", "basically",
    "actually", "literally", "simply", "just", "very", "quite", "really", "often",
    "usually", "typically", "especially", "particularly", "while", "whereas", "though", "yet",
)


def extract_stylometry(texts):
    rows = []
    for txt in texts:
        t = txt or ""
        n_ch = max(len(t), 1)
        words = WORDS_RX.findall(t)
        n_w = max(len(words), 1)
        wlens = [len(w) for w in words] or [0]
        low_w = [w.lower() for w in words]
        sents = [s.strip() for s in SENT_RX.split(t) if s.strip()]
        slens = [len(WORDS_RX.findall(s)) for s in sents] or [n_w]
        lines = t.splitlines() or [t]
        paras = [p for p in t.split("\n\n") if p.strip()] or [t]
        vec = [
            float(len(t)), float(n_w), float(len(sents)), float(len(lines)), float(len(paras)),
            float(np.mean(wlens)), float(np.std(wlens)), float(len(set(low_w)) / n_w),
            float(sum(1 for w in words if len(w) <= 3) / n_w),
            float(sum(1 for w in words if len(w) >= 8) / n_w),
            float(sum(1 for w in words if w.isupper() and len(w) > 1) / n_w),
            float(sum(1 for w in words if w[0].isupper()) / n_w),
            float(np.mean(slens)), float(np.std(slens)), float(max(slens)),
            float(sum(c.isdigit() for c in t) / n_ch),
            float(sum(c.isupper() for c in t) / n_ch),
            float(sum(c == "\n" for c in t) / n_ch),
            float(t.count("  ") / n_ch),
            float(len(CONTR_RX.findall(t)) / n_w),
            float(sum(1 for ln in lines if ln.lstrip().startswith(("- ", "* ", "• "))) / max(len(lines), 1)),
            float(sum(1 for ln in lines if re.match(r"^\s*\d+[.)]\s", ln)) / max(len(lines), 1)),
            float(sum(1 for ln in lines if ln.lstrip().startswith("#")) / max(len(lines), 1)),
            float(t.count("```") / 2.0),
            float(t.count("**") / 2.0),
        ]
        for pm in PUNCT_MARKERS:
            vec.append(float(t.count(pm) * 1000.0 / n_ch))
        for fw in FUNC_WORDS_STY:
            vec.append(float(low_w.count(fw) * 100.0 / n_w))
        rows.append(vec)
    return np.asarray(rows, dtype=np.float32)


def mmd_views_test(tr_texts, tr_y, ext_texts, ext_y, te_texts, n_classes=18):
    """Stanford Model Equality Testing (arXiv:2410.20247) 4-View String-Kernel MMD^2."""
    ref_texts = list(tr_texts) + list(ext_texts)
    ref_y = np.concatenate([tr_y, ext_y]).astype(np.int64)
    n_ref = len(ref_texts)

    def _fit_transform(vec):
        R = vec.fit_transform(ref_texts)
        T = vec.transform(te_texts)
        return R, T

    R_c4, T_c4 = _fit_transform(TfidfVectorizer(analyzer="char", ngram_range=(2, 4), min_df=3, max_features=35000, sublinear_tf=True, dtype=np.float32))
    R_c6, T_c6 = _fit_transform(TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 6), min_df=4, max_features=35000, sublinear_tf=True, dtype=np.float32))
    R_w2, T_w2 = _fit_transform(TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=25000, sublinear_tf=True, dtype=np.float32))

    sc_st = StandardScaler()
    R_st = sc_st.fit_transform(extract_stylometry(ref_texts).astype(np.float64))
    R_st = np.clip(R_st, -6.0, 6.0)
    R_st /= np.maximum(np.linalg.norm(R_st, axis=1, keepdims=True), 1e-8)
    T_st = sc_st.transform(extract_stylometry(te_texts).astype(np.float64))
    T_st = np.clip(T_st, -6.0, 6.0)
    T_st /= np.maximum(np.linalg.norm(T_st, axis=1, keepdims=True), 1e-8)

    w_ref = np.ones(n_ref, dtype=np.float64)
    w_ref[: len(tr_texts)] = 3.0
    mmd_4 = np.zeros((len(te_texts), n_classes, 4), dtype=np.float64)

    for v_i, (R_v, T_v, is_sp) in enumerate([(R_c4, T_c4, True), (R_c6, T_c6, True), (R_w2, T_w2, True), (R_st, T_st, False)]):
        for c in range(n_classes):
            idx = np.where(ref_y == c)[0]
            wc = w_ref[idx]
            wc_sum = float(wc.sum())
            if is_sp:
                Rc = R_v[idx]
                mu_c = np.asarray(Rc.multiply(wc[:, None]).sum(axis=0)).ravel() / wc_sum
                sim = np.asarray(T_v.dot(mu_c)).ravel()
            else:
                mu_c = (R_v[idx] * wc[:, None]).sum(axis=0) / wc_sum
                sim = T_v @ mu_c
            mmd_4[:, c, v_i] = 2.0 * sim - float(np.dot(mu_c, mu_c))

    mmd_lp = np.zeros((len(te_texts), n_classes), dtype=np.float64)
    for v_i in range(4):
        s_v = mmd_4[:, :, v_i]
        std_v = np.maximum(s_v.std(axis=1, keepdims=True), 1e-8)
        mmd_lp += 0.25 * (s_v - s_v.mean(axis=1, keepdims=True)) / std_v
    return mmd_lp, mmd_4


def zscore_rows(A):
    A = np.asarray(A, dtype=np.float64)
    return (A - A.mean(axis=1, keepdims=True)) / np.maximum(A.std(axis=1, keepdims=True), 1e-8)


def cluster_center_scores(M, cl):
    M = np.asarray(M, dtype=np.float64)
    out = np.zeros_like(M)
    for cid in np.unique(cl):
        idx = np.where(cl == cid)[0]
        if len(idx) == 1:
            out[idx] = M[idx]
        else:
            s = M[idx].sum(axis=0, keepdims=True)
            out[idx] = (s - M[idx]) / float(len(idx) - 1)
    return out


def capped_agglo_clusters(E, thr=0.64, max_size=18):
    N = len(E)
    if N <= 1:
        return np.zeros(N, dtype=np.int32)
    En = E.astype(np.float64)
    En /= np.maximum(np.linalg.norm(En, axis=1, keepdims=True), 1e-8)
    S = En @ En.T
    np.fill_diagonal(S, -2.0)
    rows_i, cols_j = np.triu_indices(N, k=1)
    sims = S[rows_i, cols_j]
    keep = np.where(sims >= thr)[0]
    if len(keep) == 0:
        return np.arange(N, dtype=np.int32)
    order = keep[np.argsort(-sims[keep])]
    parent = np.arange(N, dtype=np.int32)
    size = np.ones(N, dtype=np.int32)
    members = [[i] for i in range(N)]

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for idx in order:
        a, b = find(int(rows_i[idx])), find(int(cols_j[idx]))
        if a == b or size[a] + size[b] > max_size:
            continue
        if float(S[np.ix_(members[a], members[b])].min()) < thr:
            continue
        if size[a] < size[b]:
            a, b = b, a
        parent[b] = a
        size[a] += size[b]
        members[a].extend(members[b])
        members[b] = []
    roots = [find(i) for i in range(N)]
    _, cl = np.unique(roots, return_inverse=True)
    return cl.astype(np.int32)


def word_shape_text(text):
    return WORD_SHAPE_RX.sub(lambda m: f"W{min(len(m.group(0)), 12)}", text)


def func_pos_text(text):
    return " ".join(
        t.lower() if t.lower() in FW_SET else ("NUM" if any(c.isdigit() for c in t) else ("PUNC" if not any(c.isalpha() for c in t) else "CONT"))
        for t in TOKEN_ALL_RX.findall(text)
    )


def fit_track_s_v2(tr_texts, y, ext_texts, ext_y, te_texts):
    all_texts = list(tr_texts) + list(ext_texts)
    all_y = np.concatenate([y, ext_y]).astype(np.int64)
    w = np.ones(len(all_texts), dtype=np.float64)
    w[: len(tr_texts)] = 3.0
    v1 = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=3, max_features=70000, sublinear_tf=True, dtype=np.float32)
    v2 = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 6), min_df=4, max_features=50000, sublinear_tf=True, dtype=np.float32)
    v3 = TfidfVectorizer(ngram_range=(1, 3), token_pattern=r"(?u)\S+", min_df=3, max_features=60000, sublinear_tf=True, dtype=np.float32)
    v4 = TfidfVectorizer(ngram_range=(1, 3), token_pattern=r"(?u)\S+", min_df=3, max_features=35000, sublinear_tf=True, dtype=np.float32)
    v5 = TfidfVectorizer(ngram_range=(1, 3), token_pattern=r"(?u)\S+", min_df=3, max_features=45000, sublinear_tf=True, dtype=np.float32)
    X_all = sp_hstack([
        v1.fit_transform(all_texts),
        v2.fit_transform(all_texts),
        v3.fit_transform(all_texts),
        v4.fit_transform([word_shape_text(t) for t in all_texts]),
        v5.fit_transform([func_pos_text(t) for t in all_texts]),
    ], format="csr")
    X_te = sp_hstack([
        v1.transform(te_texts),
        v2.transform(te_texts),
        v3.transform(te_texts),
        v4.transform([word_shape_text(t) for t in te_texts]),
        v5.transform([func_pos_text(t) for t in te_texts]),
    ], format="csr")
    clf = LinearSVC(C=0.45, class_weight="balanced", random_state=42).fit(X_all, all_y, sample_weight=w)
    return clf.decision_function(X_te).astype(np.float64)


def fit_tabular_clustered(X_tr, y_tr, tr_cl, X_te, te_cl, c_lr=0.05, seed=42):
    X_tr_r = np.nan_to_num(np.asarray(X_tr, np.float32), copy=True, nan=0.0, posinf=0.0, neginf=0.0)
    X_te_r = np.nan_to_num(np.asarray(X_te, np.float32), copy=True, nan=0.0, posinf=0.0, neginf=0.0)
    X_tr_c = cluster_center_scores(X_tr_r, tr_cl)
    X_te_c = cluster_center_scores(X_te_r, te_cl)
    sc_r = StandardScaler().fit(X_tr_r)
    sc_c = StandardScaler().fit(np.hstack([X_tr_r, X_tr_c]))
    lr_r = LogisticRegression(C=c_lr, class_weight="balanced", max_iter=600, random_state=seed).fit(
        np.clip(sc_r.transform(X_tr_r), -8.0, 8.0), y_tr
    )
    lr_c = LogisticRegression(C=c_lr, class_weight="balanced", max_iter=600, random_state=seed).fit(
        np.clip(sc_c.transform(np.hstack([X_tr_r, X_tr_c])), -8.0, 8.0), y_tr
    )
    lp_r = np.log(np.clip(lr_r.predict_proba(np.clip(sc_r.transform(X_te_r), -8.0, 8.0)), 1e-8, 1.0))
    lp_c = np.log(np.clip(lr_c.predict_proba(np.clip(sc_c.transform(np.hstack([X_te_r, X_te_c])), -8.0, 8.0)), 1e-8, 1.0))
    return lp_r, lp_c


def discover_sprint85_dir():
    for p in sorted(glob.glob("/kaggle/input/**/sprint85_v3_manifest.json", recursive=True)):
        return Path(p).parent
    return None


def find_hf_dir(substrs):
    for cfg in sorted(glob.glob("/kaggle/input/**/config.json", recursive=True)):
        low = cfg.lower().replace("\\", "/")
        if all(s in low for s in substrs):
            parent = Path(cfg).parent
            if any(parent.glob("*.safetensors")) or any(parent.glob("*.bin")):
                return str(parent)
    return None


def compute_trace_58_features(texts, model_dir, batch_size=4, max_len=384, deadline=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    mdl = AutoModelForCausalLM.from_pretrained(
        model_dir, local_files_only=True, trust_remote_code=True,
        torch_dtype=torch.float16, device_map="auto", low_cpu_mem_usage=True,
    )
    mdl.eval()
    rows = np.zeros((len(texts), len(FEAT_NAMES)), dtype=np.float32)
    for start in range(0, len(texts), batch_size):
        if deadline and time.time() > deadline:
            raise TimeoutError("TRACE deadline reached")
        batch_t = texts[start:start + batch_size]
        enc = tok(batch_t, truncation=True, max_length=max_len, padding=True, return_tensors="pt")
        dev = next(mdl.parameters()).device
        ids = enc["input_ids"].to(dev)
        att = enc["attention_mask"].to(dev)
        with torch.no_grad():
            out = mdl(input_ids=ids, attention_mask=att, use_cache=False)
            logits = out.logits[:, :-1, :].float()
            targets = ids[:, 1:]
            tmask = att[:, 1:].bool()
            lse = torch.logsumexp(logits, dim=-1, keepdim=True)
            lprobs = logits - lse
            probs = lprobs.exp()
            mu = (probs * lprobs).sum(dim=-1)
            ent = -mu
            var = ((probs * lprobs.pow(2)).sum(dim=-1) - mu.pow(2)).clamp_min(1e-6)
            tok_lp = lprobs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
            tok_z = (tok_lp - mu) / var.sqrt()
            rk = (logits > tok_lp.unsqueeze(-1)).sum(dim=-1)
            log_rk = torch.log1p(rk.float())

            for b in range(len(batch_t)):
                m = tmask[b]
                T = int(m.sum().item())
                if T < 6:
                    continue
                lp = tok_lp[b, m].cpu().numpy()
                en = ent[b, m].cpu().numpy()
                zv = tok_z[b, m].cpu().numpy()
                rk_b = rk[b, m].cpu().numpy()
                lrk = log_rk[b, m].cpu().numpy()
                hs = min(24, T)
                q75 = np.percentile(en, 75)
                q25 = np.percentile(en, 25)
                hi = en >= q75
                lo = en <= q25
                dlp = np.diff(lp)
                den = np.diff(en)
                ac1 = float(np.corrcoef(lp[:-1], lp[1:])[0, 1]) if T > 8 and np.std(lp[:-1]) > 1e-6 and np.std(lp[1:]) > 1e-6 else 0.0
                fft_p = np.abs(np.fft.rfft(lp - lp.mean())) ** 2
                fft_hi = float(fft_p[len(fft_p) // 2 :].sum() / max(fft_p.sum(), 1e-8))
                mg = np.abs(lp[2:] - 2.0 * lp[1:-1] + lp[:-2])
                zmg = np.abs(zv[2:] - 2.0 * zv[1:-1] + zv[:-2])
                # 4x4 quantile transition matrix of lp & 2x2 entropy transition
                q_lp = np.clip(np.searchsorted(np.quantile(lp, [0.25, 0.5, 0.75]), lp), 0, 3)
                tr4 = np.zeros((4, 4), dtype=np.float32)
                for a, bq in zip(q_lp[:-1], q_lp[1:]):
                    tr4[a, bq] += 1.0
                tr4 /= max(float(T - 1), 1.0)
                b_en = (en >= np.median(en)).astype(np.int32)
                tr2 = np.zeros((2, 2), dtype=np.float32)
                for a, bq in zip(b_en[:-1], b_en[1:]):
                    tr2[a, bq] += 1.0
                tr2 /= max(float(T - 1), 1.0)

                vec = [
                    float(T), float(lp.mean()), float(lp.std()),
                    float(np.quantile(lp, 0.10)), float(np.quantile(lp, 0.50)), float(np.quantile(lp, 0.90)), float(lp.min()),
                    float(en.mean()), float(en.std()), float(zv.mean()), float(zv.std()),
                    float((lp.mean() - (-en.mean())) / max(np.sqrt(var[b, m].mean().item()), 1e-4)),
                    float(lrk.mean()), float(lrk.std()),
                    float((rk_b == 0).mean()), float((rk_b < 5).mean()), float((rk_b < 20).mean()), float((rk_b >= 100).mean()),
                    float(-lp.sum() / max(len(batch_t[b]), 1)),
                    float(lp[:hs].mean()), float(lp[-hs:].mean()), float(zv[:hs].mean()), float(zv[-hs:].mean()),
                    float(lp[hi].mean()), float(zv[hi].mean()), float((rk_b[hi] == 0).mean()), float(lrk[hi].mean()),
                    float(lp[lo].mean()), float(zv[lo].mean()),
                ] + tr4.ravel().tolist() + tr2.ravel().tolist() + [
                    float(np.abs(dlp).mean()), float(dlp.std()), float(np.abs(den).mean()), ac1,
                    float(mg.mean()), float(mg.std()), float(np.quantile(mg, 0.90)), float(zmg.mean()), fft_hi,
                ]
                rows[start + b] = np.nan_to_num(np.asarray(vec, np.float32), copy=True, nan=0.0, posinf=0.0, neginf=0.0)
    del mdl, tok
    gc.collect()
    torch.cuda.empty_cache()
    return rows


def infer_deberta_multires(texts, hf_dir, ckpt_root, max_len=512, bs=8, deadline=None):
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(hf_dir, local_files_only=True)
    cfg = AutoConfig.from_pretrained(hf_dir, local_files_only=True)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    def _inject_lora_and_load(base_mdl, st_path, r=16, alpha=32.0):
        sd = load_file(st_path, device="cpu")
        scale = alpha / r
        for name, mod in list(base_mdl.named_modules()):
            if isinstance(mod, nn.Linear) and f"lora_A.{name}.weight" in sd:
                A = sd[f"lora_A.{name}.weight"].to(device=dev, dtype=torch.float32)
                B = sd[f"lora_B.{name}.weight"].to(device=dev, dtype=torch.float32)
                with torch.no_grad():
                    mod.weight.data = (mod.weight.data.float() + scale * (B @ A)).to(mod.weight.dtype)
        return sd

    preds_p = np.zeros((len(texts), 18), dtype=np.float64)
    for f in range(5):
        if deadline and time.time() > deadline:
            raise TimeoutError("deberta_multires deadline")
        mdl = AutoModel.from_pretrained(hf_dir, config=cfg, local_files_only=True).to(dev).eval()
        sd = _inject_lora_and_load(mdl, str(ckpt_root / f"fold{f}/adapter_and_heads.safetensors"))
        w_pool = sd["pool_w"].to(dev).float()
        w_cls = sd["head_plain.weight"].to(dev).float()
        b_cls = sd["head_plain.bias"].to(dev).float()

        fold_logits = []
        for s in range(0, len(texts), bs):
            enc = tok(texts[s:s + bs], truncation=True, max_length=max_len, padding=True, return_tensors="pt")
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(dev.type == "cuda")):
                h = mdl(input_ids=enc["input_ids"].to(dev), attention_mask=enc["attention_mask"].to(dev)).last_hidden_state.float()
                att = enc["attention_mask"].to(dev).unsqueeze(-1).float()
                mean_p = (h * att).sum(1) / att.sum(1).clamp_min(1.0)
                head_p = (h[:, :min(64, h.size(1)), :] * att[:, :min(64, h.size(1)), :]).sum(1) / att[:, :min(64, h.size(1)), :].sum(1).clamp_min(1.0)
                t_idx = torch.arange(h.size(1), device=dev).unsqueeze(0)
                t_len = att.squeeze(-1).sum(1, keepdim=True)
                tail_m = ((t_idx >= (t_len - 64).clamp_min(0)) & (att.squeeze(-1) > 0)).unsqueeze(-1).float()
                tail_p = (h * tail_m).sum(1) / tail_m.sum(1).clamp_min(1.0)
                pooled = w_pool[0] * mean_p + w_pool[1] * head_p + w_pool[2] * tail_p
                lg = pooled @ w_cls.t() + b_cls
                fold_logits.append(lg.cpu().numpy())
        preds_p += 0.2 * np.vstack(fold_logits)
        del mdl, sd
        gc.collect()
        torch.cuda.empty_cache()
    return preds_p


def infer_deberta_pairwise_sib(texts, clusters, hf_dir, ckpt_root, max_len=384, bs=12, deadline=None):
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(hf_dir, local_files_only=True)
    cfg = AutoConfig.from_pretrained(hf_dir, local_files_only=True)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    preds = np.zeros((len(texts), 18), dtype=np.float64)
    for f in range(5):
        if deadline and time.time() > deadline:
            raise TimeoutError("deberta_pairwise_sib deadline")
        mdl = AutoModel.from_pretrained(hf_dir, config=cfg, local_files_only=True).to(dev).eval()
        sd = load_file(str(ckpt_root / f"fold{f}/adapter_and_heads.safetensors"), device="cpu")
        for name, mod in list(mdl.named_modules()):
            if isinstance(mod, nn.Linear) and f"lora_A.{name}.weight" in sd:
                A = sd[f"lora_A.{name}.weight"].to(device=dev, dtype=torch.float32)
                B = sd[f"lora_B.{name}.weight"].to(device=dev, dtype=torch.float32)
                with torch.no_grad():
                    mod.weight.data = (mod.weight.data.float() + 2.0 * (B @ A)).to(mod.weight.dtype)
        w_cls = sd["head.weight"].to(dev).float()
        b_cls = sd["head.bias"].to(dev).float()

        emb = np.zeros((len(texts), cfg.hidden_size), dtype=np.float32)
        for s in range(0, len(texts), bs):
            enc = tok(texts[s:s + bs], truncation=True, max_length=max_len, padding=True, return_tensors="pt")
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(dev.type == "cuda")):
                h = mdl(input_ids=enc["input_ids"].to(dev), attention_mask=enc["attention_mask"].to(dev)).last_hidden_state.float()
                att = enc["attention_mask"].to(dev).unsqueeze(-1).float()
                p = (h * att).sum(1) / att.sum(1).clamp_min(1.0)
                emb[s:s + bs] = p.cpu().numpy()
        cen = cluster_center_scores(emb, clusters)
        with torch.no_grad():
            feat = torch.from_numpy(np.hstack([emb, emb - cen])).to(dev).float()
            lg = (feat @ w_cls.t() + b_cls).cpu().numpy()
        preds += 0.2 * lg
        del mdl, sd
        gc.collect()
        torch.cuda.empty_cache()
    return preds


def infer_causal_lora_5fold(texts, clusters, hf_dir, ckpt_root, max_len=384, bs=4, multiview=False, deadline=None):
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(hf_dir, local_files_only=True, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    base_mdl = AutoModelForCausalLM.from_pretrained(
        hf_dir, local_files_only=True, trust_remote_code=True,
        torch_dtype=torch.float16, device_map="auto", low_cpu_mem_usage=True,
    )
    base_mdl.eval()
    dev = next(base_mdl.parameters()).device

    # Save pristine base weights for LoRA modules once so we can swap 5 folds without reloading base
    orig_w = {}
    sd0 = load_file(str(ckpt_root / "fold0/adapter_and_heads.safetensors"), device="cpu")
    for name, mod in base_mdl.named_modules():
        if isinstance(mod, nn.Linear) and f"lora_A.{name}.weight" in sd0:
            orig_w[name] = mod.weight.data.detach().cpu().clone()

    preds = np.zeros((len(texts), 18), dtype=np.float64)
    z512_acc = np.zeros((len(texts), 512), dtype=np.float64) if multiview else None

    for f in range(5):
        if deadline and time.time() > deadline:
            raise TimeoutError(f"causal lora {ckpt_root.name} deadline")
        sd = load_file(str(ckpt_root / f"fold{f}/adapter_and_heads.safetensors"), device="cpu")
        for name, mod in base_mdl.named_modules():
            if name in orig_w:
                A = sd[f"lora_A.{name}.weight"].float()
                B = sd[f"lora_B.{name}.weight"].float()
                w_new = orig_w[name].float() + 2.0 * (B @ A)
                mod.weight.data.copy_(w_new.to(dtype=mod.weight.dtype, device=mod.weight.device))

        if multiview:
            proj_w = sd["proj_512.weight"].float()
            proj_b = sd["proj_512.bias"].float()
        cls_w = sd["head_plain.weight"].float()
        cls_b = sd["head_plain.bias"].float()

        fold_lg = []
        fold_z = []
        for s in range(0, len(texts), bs):
            enc = tok(texts[s:s + bs], truncation=True, max_length=max_len, padding=True, return_tensors="pt")
            with torch.no_grad():
                out = base_mdl(input_ids=enc["input_ids"].to(dev), attention_mask=enc["attention_mask"].to(dev), output_hidden_states=True, use_cache=False)
                hs = out.hidden_states[-1].float()
                att = enc["attention_mask"].to(dev).unsqueeze(-1).float()
                last_idx = att.squeeze(-1).sum(1).long() - 1
                last_h = hs[torch.arange(hs.size(0), device=dev), last_idx]
                mean_h = (hs * att).sum(1) / att.sum(1).clamp_min(1.0)
                if multiview:
                    head_h = (hs[:, :min(48, hs.size(1)), :] * att[:, :min(48, hs.size(1)), :]).sum(1) / att[:, :min(48, hs.size(1)), :].sum(1).clamp_min(1.0)
                    feat = torch.cat([last_h, mean_h, head_h], dim=1).cpu()
                    z = feat @ proj_w.t() + proj_b
                    fold_z.append(z.numpy())
                    fold_lg.append((z @ cls_w.t() + cls_b).numpy())
                else:
                    feat = torch.cat([last_h, mean_h], dim=1).cpu()
                    fold_lg.append((feat @ cls_w.t() + cls_b).numpy())
        preds += 0.2 * np.vstack(fold_lg)
        if multiview:
            z512_acc += 0.2 * np.vstack(fold_z)
    del base_mdl, orig_w
    gc.collect()
    torch.cuda.empty_cache()
    return preds, z512_acc


def run_pre_v1(train_csv_path, test_csv_path, final_logits_path, out_parquet_path, nb_t0, deadline_h=6.35):
    t0 = time.time()
    deadline = float(nb_t0) + float(deadline_h) * 3600.0
    sdir = discover_sprint85_dir()
    if sdir is None:
        print("[sprint85_v3_pre_v1] sprint85_v3_manifest.json not attached; skipping cleanly", flush=True)
        return
    manifest = json.loads((sdir / "sprint85_v3_manifest.json").read_text())
    ref = np.load(sdir / "train_phase4_ref.npz", allow_pickle=True)
    labels = [str(x) for x in ref["labels"]]
    y_tr = ref["y"].astype(np.int64)
    tr_prompts = ref["prompts"].astype(str)
    tr_df = pd.read_csv(train_csv_path, dtype={"id": str})
    te_df = pd.read_csv(test_csv_path, dtype={"id": str})
    tr_texts = tr_df["text"].fillna("").astype(str).tolist()
    te_texts = te_df["text"].fillna("").astype(str).tolist()
    ext_texts = [str(x) for x in ref["ext_texts"]]
    ext_y = ref["ext_y"].astype(np.int64)

    tr_cl = pd.factorize(tr_prompts)[0].astype(np.int32)
    te_emb_p = Path("/kaggle/working/qwen_embed_cache/test_emb.npy")
    if te_emb_p.is_file():
        te_cl = capped_agglo_clusters(np.load(te_emb_p).astype(np.float32), thr=0.64, max_size=18)
    else:
        te_cl = np.arange(len(te_df), dtype=np.int32)

    # 1. Track S v2 + Stanford 4-View String-Kernel MMD^2 (0-GPU, fast)
    te_svc4 = fit_track_s_v2(tr_texts, y_tr, ext_texts, ext_y, te_texts)
    te_mmd_lp, te_mmd_4view = mmd_views_test(tr_texts, y_tr, ext_texts, ext_y, te_texts, n_classes=len(labels))
    te_stylo = extract_stylometry(te_texts).astype(np.float32)

    # 2. Load 0730 infer.py FINAL_LOGITS & optional adapters under strict time guard
    orig_lp = np.load(final_logits_path).astype(np.float64)
    tr_streams = [
        zscore_rows(ref["q8_p"]), zscore_rows(ref["wm_p"]), zscore_rows(ref["h_style"]),
        zscore_rows(ref["h_pb115"]), zscore_rows(ref["oof_svc4"]), zscore_rows(ref["oof_mmd_lp"]),
        zscore_rows(ref["X_stylo_tr"]),
    ]
    te_streams = [
        zscore_rows(orig_lp), zscore_rows(orig_lp), zscore_rows(orig_lp),
        zscore_rows(orig_lp), zscore_rows(te_svc4), zscore_rows(te_mmd_lp),
        zscore_rows(te_stylo),
    ]

    hf_deb = find_hf_dir(["deberta-v3-large"])
    if hf_deb and (sdir / "adapters/deberta_v3_multires").is_dir() and time.time() < deadline - 1800:
        try:
            te_deb = infer_deberta_multires(te_texts, hf_deb, sdir / "adapters/deberta_v3_multires", deadline=deadline - 1200)
            tr_streams.append(zscore_rows(ref["deb_p"]))
            te_streams.append(zscore_rows(te_deb))
        except Exception as e:
            print(f"[sprint85_v3_pre_v1] deb_multires skipped: {e!r}", flush=True)

    if hf_deb and (sdir / "adapters/deberta_pairwise_sib").is_dir() and time.time() < deadline - 1500:
        try:
            te_pair = infer_deberta_pairwise_sib(te_texts, te_cl, hf_deb, sdir / "adapters/deberta_pairwise_sib", deadline=deadline - 1000)
            tr_streams.append(zscore_rows(ref["pair_lg"]))
            te_streams.append(zscore_rows(te_pair))
        except Exception as e:
            print(f"[sprint85_v3_pre_v1] deberta_pairwise_sib skipped: {e!r}", flush=True)

    hf_q8 = find_hf_dir(["/qwen-3/", "/8b-base/"])
    te_z512 = None
    if hf_q8 and (sdir / "adapters/qwen3_8b_multiview").is_dir() and time.time() < deadline - 1200:
        try:
            te_q8m, te_z512 = infer_causal_lora_5fold(te_texts, te_cl, hf_q8, sdir / "adapters/qwen3_8b_multiview", multiview=True, deadline=deadline - 600)
            tr_streams.append(zscore_rows(ref["q8m_p"]))
            te_streams.append(zscore_rows(te_q8m))
        except Exception as e:
            print(f"[sprint85_v3_pre_v1] qwen3_8b_multiview skipped: {e!r}", flush=True)

    hf_ll8 = find_hf_dir(["/llama-3.1/", "/8b"])
    if hf_ll8 and (sdir / "adapters/llama31_8b_multires").is_dir() and time.time() < deadline - 900:
        try:
            te_ll8, _ = infer_causal_lora_5fold(te_texts, te_cl, hf_ll8, sdir / "adapters/llama31_8b_multires", multiview=False, deadline=deadline - 300)
            tr_streams.append(zscore_rows(ref["ll8_p"]))
            te_streams.append(zscore_rows(te_ll8))
        except Exception as e:
            print(f"[sprint85_v3_pre_v1] llama31_8b_multires skipped: {e!r}", flush=True)

    # 3. Two-Way Empirical Bayes (gauss.py) + Level-2 Meta + Safe Blend into FINAL_LOGITS
    X_tr_g = np.hstack(tr_streams + [ref["X_pb212_tr"].astype(np.float64)])
    X_te_g = np.hstack(te_streams + [np.zeros((len(te_df), ref["X_pb212_tr"].shape[1]), dtype=np.float64)])
    if te_z512 is not None:
        pca = PCA(n_components=128, random_state=42).fit(ref["z512_q3"].astype(np.float64))
        X_tr_g = np.hstack([X_tr_g, pca.transform(ref["z512_q3"].astype(np.float64))])
        X_te_g = np.hstack([X_te_g, pca.transform(te_z512)])

    import gauss
    prm = gauss.fit(X_tr_g, y_tr, tr_prompts, {"d": 128, "repel": True, "iters": 5})
    te_gauss = gauss.scores(X_te_g, te_cl, prm, Tg=2.0)

    X_tr_tab = np.hstack(tr_streams)
    X_te_tab = np.hstack(te_streams)
    _, te_meta = fit_tabular_clustered(X_tr_tab, y_tr, tr_cl, X_te_tab, te_cl, c_lr=0.04, seed=99)

    w_pre = float(manifest.get("pre_v1_blend_w", 0.34))
    p4_lp = 0.65 * zscore_rows(te_gauss) + 0.35 * zscore_rows(te_meta)
    blended = (1.0 - w_pre) * zscore_rows(orig_lp) + w_pre * zscore_rows(p4_lp)
    blended -= logsumexp(blended, axis=1, keepdims=True)
    np.save(final_logits_path, blended.astype(np.float32))
    out_df = pd.DataFrame({"id": te_df["id"].astype(str), "model": np.asarray(labels)[blended.argmax(1)]})
    out_df.to_parquet(out_parquet_path, index=False)

    # Save Phase 4 streams + 4-view MMD^2 for sprint85_v3_post.py (2x2 Anti-Swap)
    np.savez_compressed(
        "/kaggle/working/sprint85_v3_streams.npz",
        te_streams=np.stack([zscore_rows(s) for s in te_streams[:13]], axis=0).astype(np.float32) if len(te_streams) >= 13 else np.zeros((13, len(te_df), 18), dtype=np.float32),
        te_mmd_4view=te_mmd_4view.astype(np.float32),
        te_cl=te_cl.astype(np.int32),
    )
    print(f"[sprint85_v3_pre_v1] blended {len(te_streams)} Phase-4 streams (incl. Stanford 4-View MMD^2) in {time.time()-t0:.1f}s", flush=True)


def run_smoke_check(train_df, sample_df):
    tr_t = train_df["text"].fillna("").astype(str).tolist()[:72]
    tr_y = np.arange(72) % 18
    sa_t = sample_df["text"].fillna("").astype(str).tolist()
    st = extract_stylometry(sa_t)
    mmd_lp, mmd_4 = mmd_views_test(tr_t, tr_y, tr_t[:18], tr_y[:18], sa_t, n_classes=18)
    assert st.ndim == 2 and st.shape[0] == len(sample_df) and st.shape[1] >= 79 and np.isfinite(st).all()
    assert mmd_lp.shape == (len(sample_df), 18) and mmd_4.shape == (len(sample_df), 18, 4) and np.isfinite(mmd_lp).all()
    print("[sprint85_v3_pre_v1] smoke ok", flush=True)
'''


SPRINT85_V3_POST_CODE = r'''%%writefile /kaggle/working/sprint85_v3_post.py
"""Sprint-85 v3 Post-V1 Stage: Exact Post-V1 Reconstruction + GLM-Protected Sinkhorn + 2x2 Anti-Swap."""
import glob
from pathlib import Path

import numpy as np
from scipy.special import logsumexp, softmax


def _zrows(A):
    A = np.asarray(A, dtype=np.float64)
    return (A - A.mean(axis=1, keepdims=True)) / np.maximum(A.std(axis=1, keepdims=True), 1e-8)


def _capped_agglo_clusters(E, thr=0.64, max_size=18):
    N = len(E)
    if N <= 1:
        return np.zeros(N, dtype=np.int32)
    En = E.astype(np.float64)
    En /= np.maximum(np.linalg.norm(En, axis=1, keepdims=True), 1e-8)
    S = En @ En.T
    np.fill_diagonal(S, -2.0)
    rows_i, cols_j = np.triu_indices(N, k=1)
    sims = S[rows_i, cols_j]
    keep = np.where(sims >= thr)[0]
    if len(keep) == 0:
        return np.arange(N, dtype=np.int32)
    order = keep[np.argsort(-sims[keep])]
    parent = np.arange(N, dtype=np.int32)
    size = np.ones(N, dtype=np.int32)
    members = [[i] for i in range(N)]

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for idx in order:
        a, b = find(int(rows_i[idx])), find(int(cols_j[idx]))
        if a == b or size[a] + size[b] > max_size:
            continue
        if float(S[np.ix_(members[a], members[b])].min()) < thr:
            continue
        if size[a] < size[b]:
            a, b = b, a
        parent[b] = a
        size[a] += size[b]
        members[a].extend(members[b])
        members[b] = []
    roots = [find(i) for i in range(N)]
    _, cl = np.unique(roots, return_inverse=True)
    return cl.astype(np.int32)


def reconstruct_exact_post_v1_lp(
    refined_lp,
    post_lp,
    report,
    v1_glm_mask,
    sib_adjusted,
    sib_keep,
    labels,
    current_preds,
):
    """Exact post-V1 log-prob matrix whose argmax matches 0730 Cell 29 current_preds 100%."""
    labels_arr = np.asarray(labels)
    lbl2i = {str(l): i for i, l in enumerate(labels_arr)}
    Z = np.asarray(refined_lp, dtype=np.float64).copy()
    if sib_adjusted is not None and sib_keep is not None:
        keep_m = np.asarray(sib_keep, dtype=bool)
        if keep_m.shape == (len(Z),):
            Z[keep_m] = np.asarray(sib_adjusted, dtype=np.float64)[keep_m]
    if post_lp is not None and isinstance(report, dict) and report.get("status") == "applied":
        glm_m = np.asarray(v1_glm_mask, dtype=bool)
        Z[glm_m] = np.asarray(post_lp, dtype=np.float64)[glm_m]
    Z -= logsumexp(Z, axis=1, keepdims=True)
    cur_idx = np.array([lbl2i[str(p)] for p in current_preds], dtype=np.int64)
    mismatch = np.where(Z.argmax(1) != cur_idx)[0]
    for r in mismatch:
        Z[r, cur_idx[r]] = float(Z[r].max()) + 1e-4
    return Z - logsumexp(Z, axis=1, keepdims=True)


def protected_slack_sinkhorn(lp, clusters, protected_mask, tau=0.20, col_cap=1.02, iters=25, blend_w=0.85):
    P0 = softmax(lp, axis=1)
    P_out = P0.copy()
    prot = np.asarray(protected_mask, dtype=bool)
    counts = np.bincount(clusters)
    for cid in np.where(counts >= 2)[0]:
        idx = np.where(clusters == cid)[0]
        free = idx[~prot[idx]]
        if len(free) < 2:
            continue
        K = len(idx)
        C_slack = col_cap * max(K / 18.0, 1.0)
        Q = np.exp(np.clip(_zrows(lp[idx]) / tau, -25.0, 25.0))
        Q /= np.maximum(Q.sum(axis=1, keepdims=True), 1e-12)
        for _ in range(iters):
            col_s = Q.sum(axis=0, keepdims=True)
            Q *= np.minimum(1.0, C_slack / np.maximum(col_s, 1e-12))
            Q /= np.maximum(Q.sum(axis=1, keepdims=True), 1e-12)
        free_local = np.where(~prot[idx])[0]
        P_out[free] = (1.0 - blend_w) * P0[free] + blend_w * Q[free_local]
    P_out /= np.maximum(P_out.sum(axis=1, keepdims=True), 1e-12)
    return P_out


def protected_antiswap_pass(probs, clusters, protected_mask, mmd_4view, antiswap_npz_path, margin_gate=2.12, w_swap=0.43):
    """GLM-protected 2x2 Anti-Swap resolver using Phase 4 Stanford MMD^2 + fold-averaged pair weights."""
    if w_swap <= 0.0 or mmd_4view is None or not Path(antiswap_npz_path).is_file():
        return probs
    aw = np.load(antiswap_npz_path, allow_pickle=True)
    pairs = aw["pairs"]        # (P, 2)
    scales = aw["scales"]      # (5, P, F)
    coefs = aw["coefs"]        # (5, P, F)
    mean_scale = np.maximum(scales.mean(axis=0), 1e-8)
    mean_coef = coefs.mean(axis=0)

    P = probs.copy()
    lp = np.log(np.clip(P, 1e-12, 1.0))
    pred = P.argmax(1)
    prot = np.asarray(protected_mask, dtype=bool)
    counts = np.bincount(clusters)
    n_swaps = 0
    for cid in np.where(counts >= 2)[0]:
        sub = np.where(clusters == cid)[0]
        pos_by_cls = {}
        for loc in sub:
            if not prot[loc]:
                pos_by_cls.setdefault(int(pred[loc]), []).append(int(loc))
        for p_i, (ia, ib) in enumerate(pairs):
            ia, ib = int(ia), int(ib)
            la = pos_by_cls.get(ia, [])
            lb = pos_by_cls.get(ib, [])
            if len(la) != 1 or len(lb) != 1:
                continue
            u, v = la[0], lb[0]
            sink_diff = float((lp[u, ia] + lp[v, ib]) - (lp[u, ib] + lp[v, ia]))
            if sink_diff >= margin_gate:
                continue
            phi_u = np.concatenate([[lp[u, ia] - lp[u, ib]], mmd_4view[u, ia, :] - mmd_4view[u, ib, :]])
            phi_v = np.concatenate([[lp[v, ia] - lp[v, ib]], mmd_4view[v, ia, :] - mmd_4view[v, ib, :]])
            d_phi = np.clip((phi_u - phi_v) / mean_scale[p_i], -8.0, 8.0)
            logit_ab = float(np.dot(d_phi, mean_coef[p_i]))
            anti_diff = float(np.clip(logit_ab, -11.5, 11.5))
            if (1.0 - w_swap) * sink_diff + w_swap * anti_diff < 0.0:
                su = P[u, ia] + P[u, ib]
                sv = P[v, ia] + P[v, ib]
                P[u, ia], P[u, ib] = P[u, ib], P[u, ia]
                P[v, ia], P[v, ib] = P[v, ib], P[v, ia]
                if P[u, ia] + P[u, ib] > 0:
                    scale_u = su / (P[u, ia] + P[u, ib])
                    P[u, ia] *= scale_u; P[u, ib] *= scale_u
                if P[v, ia] + P[v, ib] > 0:
                    scale_v = sv / (P[v, ia] + P[v, ib])
                    P[v, ia] *= scale_v; P[v, ib] *= scale_v
                n_swaps += 1
    P /= np.maximum(P.sum(axis=1, keepdims=True), 1e-12)
    print(f"[sprint85_v3_post] 2x2 Anti-Swap evaluated -> {n_swaps} safe sibling swaps applied", flush=True)
    return P


def apply_post_v1_sinkhorn_and_antiswap(Z_exact, labels, v1_glm_mask, emb_path="/kaggle/working/qwen_embed_cache/test_emb.npy"):
    ep = Path(emb_path)
    if ep.is_file():
        clusters = _capped_agglo_clusters(np.load(ep).astype(np.float32), thr=0.64, max_size=18)
    else:
        clusters = np.arange(len(Z_exact), dtype=np.int32)
    P_sink = protected_slack_sinkhorn(Z_exact, clusters, v1_glm_mask, tau=0.20, col_cap=1.02, iters=25, blend_w=0.85)
    streams_p = Path("/kaggle/working/sprint85_v3_streams.npz")
    mmd_4view = None
    if streams_p.is_file():
        st = np.load(streams_p)
        mmd_4view = st["te_mmd_4view"]
    anti_p = ""
    for cand in sorted(glob.glob("/kaggle/input/**/antiswap_weights.npz", recursive=True)):
        anti_p = cand
        break
    return protected_antiswap_pass(P_sink, clusters, v1_glm_mask, mmd_4view, anti_p, margin_gate=2.12, w_swap=0.43)


def run_smoke_check():
    rng = np.random.default_rng(7)
    labels = [f"m{i}" for i in range(18)]
    Z0 = rng.normal(size=(36, 18))
    Z0 -= logsumexp(Z0, axis=1, keepdims=True)
    prot = np.zeros(36, dtype=bool)
    prot[:6] = True
    cur = np.asarray(labels)[Z0.argmax(1)]
    Z = reconstruct_exact_post_v1_lp(Z0, Z0, {"status": "applied"}, prot, None, None, labels, cur)
    P = protected_slack_sinkhorn(Z, np.repeat(np.arange(2), 18), prot)
    assert np.isfinite(P).all() and np.array_equal(P[prot].argmax(1), Z[prot].argmax(1))
    print("[sprint85_v3_post] smoke ok", flush=True)
'''


def fit_lightweight_antiswap_weights(oof_gauss_inf, oof_mmd_4view, y, prompts, folds, labels, lbl2i):
    """Fit 5-fold compact LogisticRegression weights on [gauss_margin, mmd_4view_diffs] for Kaggle runtime."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    pair_list = []
    for cname, members in SIBLING_CLUSTERS.items():
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                pair_list.append((lbl2i[members[i]], lbl2i[members[j]]))

    n_pairs = len(pair_list)
    n_feat = 5  # [gauss_margin, 4x mmd_4view]
    scales = np.ones((5, n_pairs, n_feat), dtype=np.float32)
    coefs = np.zeros((5, n_pairs, n_feat), dtype=np.float32)

    g_lp = np.log(np.clip(oof_gauss_inf, 1e-12, 1.0)) if (oof_gauss_inf.min() >= 0 and np.allclose(oof_gauss_inf.sum(1), 1.0, atol=1e-2)) else oof_gauss_inf

    for f_i, (tr_i, _) in enumerate(folds):
        p_map = {}
        for r in tr_i:
            p_map.setdefault(prompts[r], []).append(int(r))
        for p_i, (ia, ib) in enumerate(pair_list):
            phi = np.column_stack(
                [g_lp[:, ia] - g_lp[:, ib]] + [oof_mmd_4view[:, ia, v] - oof_mmd_4view[:, ib, v] for v in range(4)]
            ).astype(np.float64)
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
            clf = LogisticRegression(C=0.06, fit_intercept=False, max_iter=500, random_state=42 + f_i).fit(
                np.clip(sc.transform(X_d), -8.0, 8.0), y_d
            )
            scales[f_i, p_i] = sc.scale_.astype(np.float32)
            coefs[f_i, p_i] = clf.coef_[0].astype(np.float32)
    return np.asarray(pair_list, dtype=np.int32), scales, coefs


def build_sprint85_v3_dataset():
    assert RESULTS_P4.is_file() and STACK_P4.is_file(), "Run evaluate_phase4_oof.py first!"
    assert STACK_P3.is_file() and TRACE_8LLM_PQ.is_file()
    p4_res = json.loads(RESULTS_P4.read_text())
    st4 = np.load(STACK_P4, allow_pickle=True)
    st3 = np.load(STACK_P3, allow_pickle=True)

    tr = pd.read_csv(TRAIN_PATH, dtype={"id": str})
    labels = sorted(tr["model"].unique())
    lbl2i = {l: i for i, l in enumerate(labels)}
    y = tr["model"].map(lbl2i).to_numpy(dtype=np.int64)
    prompts = tr["prompt_id"].astype(str).to_numpy(dtype="U")
    ids = tr["id"].astype(str).to_numpy(dtype="U")

    folds = []
    fold_of = np.zeros(len(tr), dtype=np.int32)
    all_idx = np.arange(len(tr), dtype=np.int64)
    for k in range(5):
        sp = json.loads((SPLIT_DIR / f"fold{k}/split.json").read_text())
        va_i = np.array(sp["validation_rows"], dtype=np.int64)
        tr_i = np.setdiff1d(all_idx, va_i)
        folds.append((tr_i, va_i))
        fold_of[va_i] = k

    DS_DIR.mkdir(parents=True, exist_ok=True)
    adapters_out = DS_DIR / "adapters"

    # 1. Copy verified LoRA adapters cleanly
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

    # 2. Extract strict_clean external texts for Stanford 4-View MMD^2 & Track S v2
    ext_idx = st3["ext_idx"].astype(np.int64)
    pool = pd.read_parquet(POOL_PATH, columns=["text", "model"]).iloc[ext_idx]
    ext_texts = np.array(pool["text"].fillna("").astype(str).tolist(), dtype=object)
    ext_y = pool["model"].map(lbl2i).to_numpy(dtype=np.int64)
    del pool

    # 3. Build Kaggle-only TRACE+Menger + Phase 4 reference bundle
    tdf8 = pd.read_parquet(TRACE_8LLM_PQ)
    assert (tdf8["id"].astype(str).values == ids).all()
    kag_cols = []
    for c in tdf8.columns:
        if c == "id":
            continue
        pfx = c.split(":")[0]
        if pfx in v2.KAG_CAUSAL_SCORERS:
            kag_cols.append(c)
        elif pfx.startswith("diff_") and "_vs_" in pfx:
            m1, m2 = pfx[len("diff_"):].split("_vs_", 1)
            if m1 in v2.KAG_CAUSAL_SCORERS and m2 in v2.KAG_CAUSAL_SCORERS:
                kag_cols.append(c)
    X_trace_kag = np.nan_to_num(tdf8[kag_cols].to_numpy(np.float32), copy=True, nan=0.0, posinf=0.0, neginf=0.0)
    X_stylo_tr = extract_stylometry(tr["text"].fillna("").astype(str).tolist()).astype(np.float32)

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

    held = np.load(v2.HELD_PATH, allow_pickle=True)
    q8 = np.load(SPLIT_DIR / "oof_reference.npz")
    wm = np.load(v2.WEMM_PATH)
    perm_h = [list(held["labels"]).index(l) for l in labels]

    np.savez_compressed(
        DS_DIR / "train_phase4_ref.npz",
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
        oof_mmd_lp=st4["oof_mmd_lp"].astype(np.float32),
        oof_mmd_4view=st4["oof_mmd_4view"].astype(np.float32),
        ext_texts=ext_texts,
        ext_y=ext_y,
        deb_p=deb_p, deb_c=deb_c,
        pair_lg=pair_lg,
        ll8_p=ll8_p, ll8_c=ll8_c,
        q8m_p=q8m_p, q8m_c=q8m_c,
        z512_q3=z512_q3,
        q8_p=q8["plain"][:, perm_h].astype(np.float32),
        wm_p=wm["plain"][:, perm_h].astype(np.float32),
        h_style=held["style"][:, perm_h].astype(np.float32),
        h_pb115=held["pb115"][:, perm_h].astype(np.float32),
    )

    pairs, scales, coefs = fit_lightweight_antiswap_weights(
        st4["oof_gauss_inf"], st4["oof_mmd_4view"], y, prompts, folds, labels, lbl2i
    )
    np.savez_compressed(DS_DIR / "antiswap_weights.npz", pairs=pairs, scales=scales, coefs=coefs)

    manifest = {
        "schema": "sprint85-v3-phase4-v1",
        "backbones": copied_models,
        "kag_causal_scorers": sorted(v2.KAG_CAUSAL_SCORERS),
        "n_kag_trace_cols": len(kag_cols),
        "pre_v1_blend_w": 0.34,
        "post_v1_sinkhorn": {"tau": 0.20, "col_cap": 1.02, "iters": 25, "blend_w": 0.85, "thr": 0.64},
        "antiswap": {"margin_gate": 2.12, "w_swap": 0.43, "n_pairs": int(len(pairs))},
        "phase4_cv_inferred_ba": p4_res.get("phase4_final_inferred_ba"),
        "phase4_mc50_mean": p4_res.get("mc_50_draws", {}).get("Grandmaster_Phase4_PlusAntiSwap", {}).get("mean"),
    }
    (DS_DIR / "sprint85_v3_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    ds_meta = {
        "title": "NTL Sprint-85 v3 Phase 4 Assets",
        "id": "YOUR_KAGGLE_USERNAME/ntl-sprint85-v3-assets",
        "licenses": [{"name": "CC0-1.0"}],
    }
    (DS_DIR / "dataset-metadata.json").write_text(json.dumps(ds_meta, indent=2), encoding="utf-8")
    tot_mb = sum(f.stat().st_size for f in DS_DIR.rglob("*") if f.is_file()) / (1024 ** 2)
    print(f"Built Kaggle dataset folder -> {DS_DIR} ({tot_mb:.1f} MB total, adapters={copied_models}, antiswap_pairs={len(pairs)})")


def build_v3_notebook():
    assert BASE_NB.is_file()
    nb = json.loads(BASE_NB.read_text(encoding="utf-8"))
    orig_ds = nb["metadata"]["kaggle"]["dataSources"]
    assert len(orig_ds) == 47, f"Expected 47 dataSources, got {len(orig_ds)}"

    # Cell 0: Overview Markdown
    nb["cells"][0]["source"] = [
        "# Name That LLM | Sprint-85 v3 Phase 4 (ATLAS-Lite + Stanford 4-View MMD² + Two-Way EB + Protected Sinkhorn + 2×2 Anti-Swap)\n\n"
        "Upgrades `Sprint-85 v2` (`0.86029` -> **`0.86066`** CV, `0.81414 ± 0.01054` 50-draw Dirichlet simulator) cleanly on top of the 47-input `0.730` baseline:\n"
        "1. **Kaggle `ntl-atlas-qwen3-8b-v1` (`--atlas_mode lite`)**: Auto-discovers `atlas_bundle.json` under `/kaggle/input` and activates `infer.py --atlas_mode lite --atlas_k 4 --atlas_member_w 0.22` under deadline guard.\n"
        "2. **Tighter Qwen3-Embedding-8B Clustering (`thr=0.65`)**: Matches offline `ARI = 0.9956`.\n"
        "3. **Pre-V1 Phase 4 Stack (`sprint85_v3_pre_v1.py`)**: Adds **Stanford 4-View String-Kernel MMD²** (`arXiv:2410.20247`) alongside **Track S v2**, **DeBERTa-v3 MultiRes**, **DeBERTa Pairwise Sibling**, **Qwen3-8B MultiView**, **Llama-3.1-8B MultiRes**, and **Two-Way Empirical Bayes (`gauss.py`)**.\n"
        "4. **PB-212 Prefix Likelihood (`prefix_variant_stage.py`)**: +18 token summary diffs and 79 stylometry features (`LR + LightGBM + XGBoost`).\n"
        "5. **Post-V1 GLM-Protected Slack-Sinkhorn + 2×2 Anti-Swap (`sprint85_v3_post.py`)**: Reconstructs exact post-V1 log-probs, applies bounded column-slack Sinkhorn (`tau=0.20, cap=1.02`), and resolves ambiguous `2×2` intra-family sibling swaps (`margin_gate=2.12, w_swap=0.43`) while keeping GLM rows 100% locked.\n"
    ]

    # Cell 22: tighter Qwen3-Emb group_sim 0.65 + auto-discovered ATLAS-Lite mode
    c22 = "".join(nb["cells"][22]["source"])
    assert "'--group_sim', '0.70'" in c22
    c22 = c22.replace("'--group_sim', '0.70'", "'--group_sim', '0.65'", 1)
    anchor_cmd = "           '--comp_path', '/kaggle/working/comp_logit.npy', '--comp_w', '0.0', '--out', OUT, '--save_final_logits', FINAL_LOGITS]"
    assert anchor_cmd in c22
    atlas_setup = (
        "    _atlas_hits = sorted(__import__('glob').glob('/kaggle/input/**/atlas_bundle.json', recursive=True))\n"
        "    _atlas_flags = ['--atlas_dir', os.path.dirname(_atlas_hits[0]), '--atlas_base', B8, '--atlas_mode', 'lite', '--atlas_k', '4', '--atlas_member_w', '0.22', '--atlas_deadline', str(NB_T0 + RUN_LIMIT_S - 1800)] if _atlas_hits else []\n"
    )
    c22 = c22.replace("    OUT = '/kaggle/working/submission.parquet'", atlas_setup + "    OUT = '/kaggle/working/submission.parquet'", 1)
    c22 = c22.replace(
        anchor_cmd,
        "           '--comp_path', '/kaggle/working/comp_logit.npy', '--comp_w', '0.0', *_atlas_flags, '--out', OUT, '--save_final_logits', FINAL_LOGITS]",
        1,
    )
    nb["cells"][22]["source"] = c22.splitlines(keepends=True)

    # Cell 25 (index 25 BEFORE insert): upgrade fit_and_predict_pb115 -> PB212
    c25 = "".join(nb["cells"][25]["source"])
    nb["cells"][25]["source"] = patch_prefix_variant_stage(c25).splitlines(keepends=True)

    # Cell 27: wire PB212 smoke text map
    c27 = "".join(nb["cells"][27]["source"])
    old_smoke = "_ll_pb, _m3_pb = _v1s.fit_and_predict_pb115(PB115_DIR, os.path.join(DATA, 'train.csv'), {'flash': _pf.set_index('id'), 'glm53': _pg.set_index('id')}, _sids, _pb_tmp / 'flash_scores.npz', _pb_tmp / 'glm53_scores.npz', _mdl['classes'])"
    new_smoke = "_smoke_texts = {sid: f'Sample verification passage number {idx} for PB212.' for idx, sid in enumerate(_sids)}\n        _ll_pb, _m3_pb = _v1s.fit_and_predict_pb115(PB115_DIR, os.path.join(DATA, 'train.csv'), {'flash': _pf.set_index('id'), 'glm53': _pg.set_index('id')}, _sids, _pb_tmp / 'flash_scores.npz', _pb_tmp / 'glm53_scores.npz', _mdl['classes'], test_texts_map=_smoke_texts)"
    assert old_smoke in c27
    c27 = c27.replace(old_smoke, new_smoke, 1).replace("print('PB115 0.719-base end-to-end smoke ok'", "print('PB212 end-to-end smoke ok'", 1)
    nb["cells"][27]["source"] = c27.splitlines(keepends=True)

    # Cell 29: preserve 0730 exactness & apply GLM-Protected Sinkhorn + 2x2 Anti-Swap
    c29 = "".join(nb["cells"][29]["source"])
    c29 = c29.replace("_protect = np.zeros(len(query_df),dtype=bool)", "_protect = np.zeros(len(query_df),dtype=bool)\n            _sib_adj = None\n            _sib_keep = None", 1)
    c29 = c29.replace("refined_preds[keep] = np.asarray(labels)[other[keep]]", "_sib_adj = adjusted.copy(); _sib_keep = keep.copy()\n                    refined_preds[keep] = np.asarray(labels)[other[keep]]", 1)
    c29 = c29.replace("refined_preds = _before_sib", "refined_preds = _before_sib; _sib_adj = None; _sib_keep = None", 1)

    anchor_typo = "            _typo_fixed = 0"
    assert anchor_typo in c29
    post_hook = """            try:
                import sprint85_v3_post as _s85p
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
                P_final = _s85p.apply_post_v1_sinkhorn_and_antiswap(_Z_exact, labels, _v1_glm_mask)
                current_preds = np.asarray(labels)[P_final.argmax(1)]
            except Exception as _e_s85p:
                print(f'[sprint85_v3_post] skipped safely, keeping exact 0730 decisions: {_e_s85p!r}', flush=True)

"""
    c29 = c29.replace(anchor_typo, post_hook + anchor_typo, 1)
    nb["cells"][29]["source"] = c29.splitlines(keepends=True)

    # Cell 30 (FAST_COMMIT visible sample): add smoke checks
    c30 = "".join(nb["cells"][30]["source"])
    c30 += (
        "\n    import sprint85_v3_pre_v1 as _s85_pre, sprint85_v3_post as _s85_post\n"
        "    _s85_pre.run_smoke_check(_official, _sample)\n"
        "    _s85_post.run_smoke_check()\n"
    )
    nb["cells"][30]["source"] = c30.splitlines(keepends=True)

    pre_v1_write_cell = {
        "cell_type": "code", "execution_count": None, "metadata": {"trusted": True}, "outputs": [],
        "source": SPRINT85_V3_PRE_V1_CODE.splitlines(keepends=True),
    }
    pre_v1_run_cell = {
        "cell_type": "code", "execution_count": None, "metadata": {"trusted": True}, "outputs": [],
        "source": [
            "if not FAST_COMMIT:\n",
            "    try:\n",
            "        import sprint85_v3_pre_v1 as _s85_pre\n",
            "        _s85_pre.run_pre_v1(os.path.join(DATA, 'train.csv'), V1_TEST_CSV, FINAL_LOGITS, OUT, NB_T0, deadline_h=6.35)\n",
            "    except Exception as _e_pre:\n",
            "        print(f'[sprint85_v3_pre_v1] aborted cleanly, keeping infer logits: {_e_pre!r}', flush=True)\n",
        ],
    }
    post_write_cell = {
        "cell_type": "code", "execution_count": None, "metadata": {"trusted": True}, "outputs": [],
        "source": SPRINT85_V3_POST_CODE.splitlines(keepends=True),
    }

    nb["cells"].insert(29, post_write_cell)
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


def verify_v3():
    from scipy.special import logsumexp as _lse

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
            if s.startswith("%%writefile /kaggle/working/sprint85_v3_pre_v1.py"):
                pre_src = s.split("\n", 1)[1]
            elif s.startswith("%%writefile /kaggle/working/sprint85_v3_post.py"):
                post_src = s.split("\n", 1)[1]
        assert pre_src and post_src
        (tmp / "sprint85_v3_pre_v1.py").write_text(pre_src, encoding="utf-8")
        (tmp / "sprint85_v3_post.py").write_text(post_src, encoding="utf-8")
        sys.path.insert(0, str(tmp))
        import sprint85_v3_pre_v1 as pre_mod
        import sprint85_v3_post as post_mod

        print("\n=== Verification 2: Post-V1 Invariance, Protected Sinkhorn, 2x2 Anti-Swap & MMD^2 Smoke ===")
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
        _post[:8, glm_idx[0]] += 5.0
        _post -= _lse(_post, axis=1, keepdims=True)
        _v1_glm_mask = np.isin(np.asarray(labels)[_post.argmax(1)], ["glm-5.3", "glm-5.3-flash"])
        current_preds = np.asarray(labels)[_post.argmax(1)]
        for i in range(n_m):
            if not _v1_glm_mask[i]:
                current_preds[i] = labels[int(refined_lp[i].argmax())]

        Z_exact = post_mod.reconstruct_exact_post_v1_lp(
            refined_lp, _post, {"status": "applied"}, _v1_glm_mask, None, None, labels, current_preds
        )
        assert np.array_equal(np.asarray(labels)[Z_exact.argmax(1)], current_preds)

        emb_all = np.load(OUT_DIR / "data/qwen3_emb8b_train.npy").astype(np.float32)[:n_m]
        clusters = post_mod._capped_agglo_clusters(emb_all, thr=0.64, max_size=18)
        P_sink = post_mod.protected_slack_sinkhorn(Z_exact, clusters, _v1_glm_mask)
        assert P_sink.shape == (n_m, 18) and np.isfinite(P_sink).all() and np.allclose(P_sink.sum(1), 1.0)
        assert np.array_equal(P_sink[_v1_glm_mask].argmax(1), Z_exact[_v1_glm_mask].argmax(1))

        mmd_4_mock = rng.normal(size=(n_m, 18, 4)).astype(np.float32)
        P_anti = post_mod.protected_antiswap_pass(
            P_sink, clusters, _v1_glm_mask, mmd_4_mock, str(DS_DIR / "antiswap_weights.npz"), margin_gate=2.12, w_swap=0.43
        )
        assert P_anti.shape == (n_m, 18) and np.isfinite(P_anti).all() and np.allclose(P_anti.sum(1), 1.0)
        assert np.array_equal(P_anti[_v1_glm_mask].argmax(1), Z_exact[_v1_glm_mask].argmax(1)), "GLM protected row flipped by Anti-Swap!"

        pre_mod.run_smoke_check(tr_df, mock_te.head(3))
        post_mod.run_smoke_check()
        print("Post-V1 exactness + GLM-Protected Sinkhorn + GLM-Protected 2x2 Anti-Swap + MMD^2 smoke passed 100%.")


def main():
    t0 = time.time()
    build_sprint85_v3_dataset()
    build_v3_notebook()
    verify_v3()
    print(f"\nAll Sprint-85 v3 packaging and verifications completed in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
