"""GPU Vectorized TRACE (2D Token-Transition), Fast-DetectGPT, and Menger Curvature Feature Extractor.

Implements:
  - 19 Summary & Analytical Fast-DetectGPT stats
  - 10 Positional & High-Entropy Choice-Point slices
  - 24 TRACE token-transition Markov + step-dynamics features (Shetty et al., 2026)
  - 5 Perplexity Curve Geometry & Menger Curvature features (Zhang & Yang, arXiv:2504.04216)
Total: 58 features per scorer LLM per passage, computed via chunked float32 log-softmax (zero argsort).
"""
import math
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

FEAT_NAMES = [
    # 19 Summary & Analytical FDG
    "n_tok", "lp_mean", "lp_std", "lp_q10", "lp_q50", "lp_q90", "lp_min",
    "ent_mean", "ent_std", "z_mean", "z_std", "fdg_doc",
    "logrank_mean", "logrank_std", "top1_rate", "top5_rate", "top20_rate", "rank100_rate", "bpc",
    # 10 Positional & High/Low Entropy Slices
    "lp_head24", "lp_tail24", "z_head24", "z_tail24",
    "lp_hi_ent", "z_hi_ent", "top1_hi_ent", "logrk_hi_ent", "lp_lo_ent", "z_lo_ent",
    # 24 TRACE Token-Transition & Step Dynamics
    "tr_r0_0", "tr_r0_1", "tr_r0_2", "tr_r0_3",
    "tr_r1_0", "tr_r1_1", "tr_r1_2", "tr_r1_3",
    "tr_r2_0", "tr_r2_1", "tr_r2_2", "tr_r2_3",
    "tr_r3_0", "tr_r3_1", "tr_r3_2", "tr_r3_3",
    "tr_e0_0", "tr_e0_1", "tr_e1_0", "tr_e1_1",
    "dlp_abs_mean", "dlp_std", "dent_abs_mean", "lp_autocorr_lag1",
    # 5 Perplexity Curve Geometry & Menger Curvature
    "menger_mean", "menger_std", "menger_q90", "z_menger_mean", "fft_hi_ratio",
]
assert len(FEAT_NAMES) == 58


def _safe_menger(y):
    """Discrete Menger curvature across consecutive triplets (t-1, t, t+1) on 1D sequence y."""
    if len(y) < 3:
        return np.zeros((1,), dtype=np.float64)
    d1 = y[1:-1] - y[:-2]
    d2 = y[2:] - y[1:-1]
    d12 = y[2:] - y[:-2]
    num = 2.0 * np.abs(d2 - d1)
    den = np.sqrt((1.0 + d1 * d1) * (1.0 + d2 * d2) * (4.0 + d12 * d12)) + 1e-12
    return num / den


def _extract_from_arrays(lp, ent, mu, var, ranks, n_chars):
    """Compute all 58 features from per-token 1D numpy arrays for a single passage."""
    n = len(lp)
    if n < 3:
        return np.zeros(58, dtype=np.float32)

    std_tok = np.sqrt(np.maximum(var, 1e-6))
    z_tok = (lp - mu) / std_tok
    fdg_doc = float((lp.sum() - mu.sum()) / math.sqrt(max(float(var.sum()), 1e-6)))
    logrk = np.log1p(ranks.astype(np.float64))

    # 19 Summary
    s19 = [
        float(n),
        float(lp.mean()), float(lp.std()),
        float(np.quantile(lp, 0.10)), float(np.quantile(lp, 0.50)), float(np.quantile(lp, 0.90)), float(lp.min()),
        float(ent.mean()), float(ent.std()),
        float(z_tok.mean()), float(z_tok.std()), fdg_doc,
        float(logrk.mean()), float(logrk.std()),
        float((ranks == 0).mean()),
        float((ranks < 5).mean()),
        float((ranks < 20).mean()),
        float((ranks >= 100).mean()),
        float(-lp.sum() / (max(1, n_chars) * math.log(2.0))),
    ]

    # 10 Positional & Choice-Point Slices
    k_slice = min(24, n)
    q70 = float(np.quantile(ent, 0.70))
    q30 = float(np.quantile(ent, 0.30))
    hi = ent >= q70
    lo = ent <= q30
    if not hi.any():
        hi = np.ones(n, dtype=bool)
    if not lo.any():
        lo = np.ones(n, dtype=bool)
    s10 = [
        float(lp[:k_slice].mean()), float(lp[-k_slice:].mean()),
        float(z_tok[:k_slice].mean()), float(z_tok[-k_slice:].mean()),
        float(lp[hi].mean()), float(z_tok[hi].mean()),
        float((ranks[hi] == 0).mean()), float(logrk[hi].mean()),
        float(lp[lo].mean()), float(z_tok[lo].mean()),
    ]

    # 24 TRACE transitions & dynamics
    # Rank bins: 0 -> top1, 1 -> [1..4], 2 -> [5..24], 3 -> >=25
    rb = np.where(ranks == 0, 0, np.where(ranks < 5, 1, np.where(ranks < 25, 2, 3)))
    tr_r = np.full((4, 4), 0.5, dtype=np.float64)  # Laplace smoothing alpha=0.5
    np.add.at(tr_r, (rb[:-1], rb[1:]), 1.0)
    tr_r /= tr_r.sum(axis=1, keepdims=True)

    eb = (ent >= np.median(ent)).astype(np.int64)
    tr_e = np.full((2, 2), 0.5, dtype=np.float64)
    np.add.at(tr_e, (eb[:-1], eb[1:]), 1.0)
    tr_e /= tr_e.sum(axis=1, keepdims=True)

    dlp = np.diff(lp)
    dent = np.diff(ent)
    lp0, lp1 = lp[:-1] - lp[:-1].mean(), lp[1:] - lp[1:].mean()
    denom = float(np.sqrt((lp0 * lp0).sum() * (lp1 * lp1).sum()))
    autocorr = float((lp0 * lp1).sum() / denom) if denom > 1e-12 else 0.0

    s24 = (
        tr_r.ravel().tolist()
        + tr_e.ravel().tolist()
        + [float(np.abs(dlp).mean()), float(dlp.std()), float(np.abs(dent).mean()), autocorr]
    )

    # 5 Menger Curvature & Spectral Burstiness
    mk_lp = _safe_menger(lp)
    mk_z = _safe_menger(z_tok)
    centered_lp = lp - lp.mean()
    fft_p = np.abs(np.fft.rfft(centered_lp)) ** 2
    tot_p = float(fft_p.sum())
    if tot_p > 1e-12 and len(fft_p) > 2:
        freqs = np.fft.rfftfreq(n, d=1.0)
        fft_hi = float(fft_p[freqs > 0.25].sum() / tot_p)
    else:
        fft_hi = 0.0

    s5 = [
        float(mk_lp.mean()), float(mk_lp.std()), float(np.quantile(mk_lp, 0.90)),
        float(mk_z.mean()), fft_hi,
    ]
    vec = np.asarray(s19 + s10 + s24 + s5, dtype=np.float32)
    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)


@torch.no_grad()
def extract_model_trace_features(model, tokenizer, texts, prefix_name, batch_size=8, max_length=384, chunk_tokens=64):
    """Run causal LM over texts and return DataFrame with columns `{prefix_name}:{feat}`."""
    device = next(model.parameters()).device
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    bos = tokenizer.bos_token_id

    enc_ids = []
    n_chars_list = []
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
        input_ids = torch.full((bs, max_w), tokenizer.pad_token_id, dtype=torch.long, device=device)
        att_mask = torch.zeros((bs, max_w), dtype=torch.long, device=device)
        for r, j in enumerate(b_idx):
            seq = enc_ids[j]
            input_ids[r, :len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
            att_mask[r, :len(seq)] = 1

        logits = model(input_ids=input_ids, attention_mask=att_mask, use_cache=False).logits
        # Shift for next-token prediction: logits[:, :-1] predicts input_ids[:, 1:]
        shift_logits = logits[:, :-1, :]
        targets = input_ids[:, 1:]
        valid_mask = att_mask[:, 1:]
        T = shift_logits.shape[1]

        lp_b = torch.zeros((bs, T), dtype=torch.float32, device=device)
        ent_b = torch.zeros((bs, T), dtype=torch.float32, device=device)
        mu_b = torch.zeros((bs, T), dtype=torch.float32, device=device)
        var_b = torch.zeros((bs, T), dtype=torch.float32, device=device)
        rk_b = torch.zeros((bs, T), dtype=torch.int32, device=device)

        for t0 in range(0, T, chunk_tokens):
            t1 = min(T, t0 + chunk_tokens)
            lg = shift_logits[:, t0:t1, :].float()
            logp = F.log_softmax(lg, dim=-1)
            probs = torch.exp(logp)

            tgt = targets[:, t0:t1].unsqueeze(-1)
            tgt_lp = logp.gather(-1, tgt).squeeze(-1)
            mu_tok = (probs * logp).sum(dim=-1)
            ent_tok = -mu_tok
            e_lp2 = (probs * (logp * logp)).sum(dim=-1)
            var_tok = torch.clamp(e_lp2 - mu_tok * mu_tok, min=1e-6)
            ranks_tok = (logp > tgt_lp.unsqueeze(-1)).sum(dim=-1, dtype=torch.int32)

            lp_b[:, t0:t1] = tgt_lp
            ent_b[:, t0:t1] = ent_tok
            mu_b[:, t0:t1] = mu_tok
            var_b[:, t0:t1] = var_tok
            rk_b[:, t0:t1] = ranks_tok

        lp_np = lp_b.cpu().numpy()
        ent_np = ent_b.cpu().numpy()
        mu_np = mu_b.cpu().numpy()
        var_np = var_b.cpu().numpy()
        rk_np = rk_b.cpu().numpy()
        vm_np = valid_mask.cpu().numpy().astype(bool)

        for r, j in enumerate(b_idx):
            m = vm_np[r]
            out[j] = _extract_from_arrays(lp_np[r, m], ent_np[r, m], mu_np[r, m], var_np[r, m], rk_np[r, m], n_chars_list[j])

    cols = [f"{prefix_name}:{c}" for c in FEAT_NAMES]
    return pd.DataFrame(out, columns=cols)


def build_cross_model_ratios(dfs_by_prefix):
    """Compute pairwise differential features across all pairs of scorer LLMs."""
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
