"""Modal Phase 3A: Parallel 14B/8B TRACE+Menger Bank + Qwen3-Embedding-8B Extraction."""
import io
import json
from pathlib import Path

import modal
import numpy as np
import pandas as pd

app = modal.App("sprint85-phase3-14b-trace-qemb")
hf_vol = modal.Volume.from_name("sprint85-hf-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.5.0",
        "transformers>=4.48.0",
        "accelerate",
        "safetensors",
        "sentencepiece",
        "protobuf",
        "scipy",
        "pandas",
        "pyarrow",
        "numpy",
    )
    .add_local_file("I:/llm/sprint_85/modal_phase2/trace_features.py", "/root/trace_features.py")
    .add_local_file("I:/llm/sprint_85/modal_phase2/bundle/official_train.parquet", "/root/official_train.parquet")
)

PHASE3_SCORERS = [
    ("qwen3_14b", "Qwen/Qwen3-14B-Base"),
    ("qwen25_14b", "Qwen/Qwen2.5-14B"),
    ("qwen3_8b", "Qwen/Qwen3-8B-Base"),
]


@app.function(
    image=image,
    gpu=["A10G", "L4", "A100-40GB"],
    timeout=600,
    volumes={"/root/hf_cache": hf_vol},
)
def extract_qwen3_emb8b() -> tuple[bytes, float, str]:
    import gc
    import os
    import time

    os.environ["HF_HOME"] = "/root/hf_cache"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer

    t0 = time.time()
    repo = "Qwen/Qwen3-Embedding-8B"
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[qwen3_emb8b] Loading {repo} on {gpu_name}...", flush=True)

    df = pd.read_parquet("/root/official_train.parquet")
    texts = df["text"].fillna("").astype(str).tolist()

    tok = AutoTokenizer.from_pretrained(repo, trust_remote_code=False)
    auto, plain = tok("hello")["input_ids"], tok("hello", add_special_tokens=False)["input_ids"]
    eos = auto[-1] if (len(auto) > len(plain) and auto[-1] != plain[-1]) else (tok.eos_token_id if tok.eos_token_id is not None else 151643)
    pad = tok.pad_token_id if tok.pad_token_id is not None else eos

    mdl = AutoModel.from_pretrained(repo, torch_dtype=torch.bfloat16, device_map={"": 0}, trust_remote_code=False).eval()
    device = next(mdl.parameters()).device

    ids = []
    for t in texts:
        x = tok(t, truncation=True, max_length=511)["input_ids"]
        ids.append(x if (len(x) > 0 and x[-1] == eos) else x + [eos])

    order = np.argsort([len(x) for x in ids], kind="stable")
    emb = np.zeros((len(texts), mdl.config.hidden_size), dtype=np.float16)

    with torch.inference_mode():
        for s in range(0, len(order), 16):
            idx = order[s:s + 16]
            w = max(len(ids[i]) for i in idx)
            inp = torch.full((len(idx), w), pad, dtype=torch.long, device=device)
            att = torch.zeros((len(idx), w), dtype=torch.long, device=device)
            for r, i in enumerate(idx):
                seq = ids[i]
                inp[r, :len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
                att[r, :len(seq)] = 1
            hidden = mdl(input_ids=inp, attention_mask=att, use_cache=False).last_hidden_state
            last_idx = (att.sum(1) - 1).clamp(min=0)
            vec = hidden[torch.arange(len(idx), device=device), last_idx].float()
            emb[idx] = F.normalize(vec, dim=-1).cpu().numpy().astype(np.float16)

    assert np.isfinite(emb).all(), "Non-finite Qwen3-Embedding-8B output!"
    dt = float(time.time() - t0)
    print(f"[qwen3_emb8b] Done {emb.shape} in {dt:.1f}s on {gpu_name}", flush=True)

    buf = io.BytesIO()
    np.save(buf, emb)
    del mdl, tok
    gc.collect()
    torch.cuda.empty_cache()
    hf_vol.commit()
    return buf.getvalue(), dt, gpu_name


@app.function(
    image=image,
    gpu=["A100-40GB", "A100-80GB"],
    timeout=1500,
    max_containers=3,
    volumes={"/root/hf_cache": hf_vol},
)
def score_14b_model(spec: tuple[str, str]) -> tuple[str, bytes, float, str]:
    import gc
    import os
    import sys
    import time

    os.environ["HF_HOME"] = "/root/hf_cache"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    sys.path.insert(0, "/root")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trace_features import extract_model_trace_features

    short_name, repo_id = spec
    t0 = time.time()
    gpu_name = torch.cuda.get_device_name(0)
    hf_vol.reload()
    print(f"[{short_name}] Loading {repo_id} on {gpu_name}...", flush=True)

    df = pd.read_parquet("/root/official_train.parquet")
    texts = df["text"].fillna("").astype(str).tolist()

    tok = AutoTokenizer.from_pretrained(repo_id, trust_remote_code=False)
    mdl = AutoModelForCausalLM.from_pretrained(
        repo_id,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        trust_remote_code=False,
    ).eval()

    is_14b = "14b" in short_name.lower()
    bs = 4 if is_14b else 8
    chunk_tok = 24 if is_14b else 48

    feat_df = extract_model_trace_features(
        mdl, tok, texts, short_name,
        batch_size=bs, max_length=512, chunk_tokens=chunk_tok,
    )
    dt = float(time.time() - t0)
    print(f"[{short_name}] Done {feat_df.shape} on {gpu_name} in {dt:.1f}s", flush=True)

    buf = io.BytesIO()
    feat_df.to_parquet(buf, index=False)
    del mdl, tok
    gc.collect()
    torch.cuda.empty_cache()
    hf_vol.commit()
    return short_name, buf.getvalue(), dt, gpu_name


@app.local_entrypoint()
def main():
    import sys
    sys.path.insert(0, "I:/llm/sprint_85/modal_phase2")
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.preprocessing import StandardScaler

    from spend_ledger import check_budget, record_job
    from trace_features import FEAT_NAMES, build_cross_model_ratios

    spent_before = check_budget("phase3_14b_trace_qemb")
    print(f"Ledger before Phase 3A TRACE+QEmb: ${spent_before:.4f}")

    tr = pd.read_parquet("I:/llm/sprint_85/modal_phase2/bundle/official_train.parquet")
    emb_call = extract_qwen3_emb8b.spawn()

    dfs_new = {}
    timings = {}
    gpus = {}
    for short_name, raw_bytes, dt, gpu_name in score_14b_model.map(PHASE3_SCORERS):
        dfs_new[short_name] = pd.read_parquet(io.BytesIO(raw_bytes))
        timings[short_name] = dt
        gpus[short_name] = gpu_name
        cost, tot = record_job(f"phase3_{short_name}", gpu_name, dt)
        print(f"Downloaded {short_name}: {dfs_new[short_name].shape} ({dt:.1f}s on {gpu_name}, est=${cost:.4f}, total=${tot:.4f})")

    emb_bytes, dt_emb, gpu_emb = emb_call.get()
    emb_arr = np.load(io.BytesIO(emb_bytes))
    assert emb_arr.shape == (len(tr), 4096) and np.isfinite(emb_arr).all()
    emb_out = Path("I:/llm/sprint_85/data/qwen3_emb8b_train.npy")
    np.save(emb_out, emb_arr)
    cost_e, tot_e = record_job("phase3_qwen3_emb8b", gpu_emb, dt_emb)
    print(f"Saved Qwen3-Embedding-8B {emb_arr.shape} -> {emb_out} ({dt_emb:.1f}s on {gpu_emb}, est=${cost_e:.4f}, total=${tot_e:.4f})")

    # Merge with existing 5-LLM Track A bank into full 8-LLM bank + all 28 pairwise ratios
    prev_pq = Path("I:/llm/sprint_85/data/modal_track_a_5llm_trace.parquet")
    prev_df = pd.read_parquet(prev_pq)
    assert (prev_df["id"].values == tr["id"].values).all()

    dfs_all = {}
    prev_prefixes = sorted({c.split(":")[0] for c in prev_df.columns if ":" in c and not c.startswith("diff_")})
    for p in prev_prefixes:
        cols_p = [f"{p}:{f}" for f in FEAT_NAMES]
        dfs_all[p] = prev_df[cols_p].copy()
    dfs_all.update(dfs_new)

    ordered_keys = sorted(dfs_all.keys())
    ratios_8 = build_cross_model_ratios(dfs_all)
    full_8 = pd.concat([tr[["id"]].reset_index(drop=True)] + [dfs_all[k] for k in ordered_keys] + [ratios_8], axis=1)
    assert full_8.isna().sum().sum() == 0, "NaNs in 8-LLM TRACE bank!"

    out_8pq = Path("I:/llm/sprint_85/data/modal_phase3_8llm_trace.parquet")
    full_8.to_parquet(out_8pq, index=False)
    print(f"Saved 8-LLM TRACE+Menger bank {full_8.shape} -> {out_8pq}")

    res = {
        "scorers": ordered_keys,
        "gpus": {**gpus, "qwen3_emb8b": gpu_emb},
        "timings_s": {**timings, "qwen3_emb8b": dt_emb},
        "shape": list(full_8.shape),
        "qwen3_emb_shape": list(emb_arr.shape),
    }
    Path("I:/llm/sprint_85/results/phase3_14b_trace_meta.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
