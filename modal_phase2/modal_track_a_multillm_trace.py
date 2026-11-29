"""Modal Track A: Parallel 5-LLM TRACE + Menger Curvature Lie-Detector Bank on L4/A10G GPUs."""
import io
import json
from pathlib import Path

import modal
import numpy as np
import pandas as pd

app = modal.App("sprint85-track-a-5llm-trace")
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

SCORER_MODELS = [
    ("gemma2_9b", "unsloth/gemma-2-9b"),
    ("qwen3_4b", "Qwen/Qwen3-4B-Base"),
    ("qwen25_7b", "Qwen/Qwen2.5-7B"),
    ("llama31_8b", "unsloth/Meta-Llama-3.1-8B"),
    ("mistral_7b", "unsloth/mistral-7b-v0.3"),
]


@app.function(
    image=image,
    gpu=["L4", "A10G"],
    timeout=1200,
    max_containers=4,
    volumes={"/root/hf_cache": hf_vol},
)
def score_one_model(spec: tuple[str, str]) -> tuple[str, bytes, float, str]:
    import gc
    import os
    import sys
    import time

    os.environ["HF_HOME"] = "/root/hf_cache"
    sys.path.insert(0, "/root")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trace_features import extract_model_trace_features

    short_name, repo_id = spec
    t0 = time.time()
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[{short_name}] Loading {repo_id} on {gpu_name}...", flush=True)

    df = pd.read_parquet("/root/official_train.parquet")
    texts = df["text"].fillna("").astype(str).tolist()

    tok = AutoTokenizer.from_pretrained(repo_id, trust_remote_code=False)
    mdl = AutoModelForCausalLM.from_pretrained(
        repo_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=False,
    ).eval()

    is_gemma = "gemma" in short_name.lower()
    bs = 4 if is_gemma else 8
    chunk_tok = 32 if is_gemma else 64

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

    spent_before = check_budget("track_a_5llm_trace")
    print(f"Ledger before Track A: ${spent_before:.4f}")

    tr = pd.read_parquet("I:/llm/sprint_85/modal_phase2/bundle/official_train.parquet")
    dfs = {}
    timings = {}
    gpus = {}
    for idx_m, (short_name, raw_bytes, dt, gpu_name) in enumerate(score_one_model.map(SCORER_MODELS)):
        dfs[short_name] = pd.read_parquet(io.BytesIO(raw_bytes))
        timings[short_name] = dt
        gpus[short_name] = gpu_name
        cost, tot = record_job(f"track_a_{short_name}", gpu_name, dt, extra_usd=(0.05 if idx_m == 0 else 0.0))
        print(f"Downloaded {short_name}: {dfs[short_name].shape} ({dt:.1f}s on {gpu_name}, est=${cost:.4f}, total=${tot:.4f})")

    ratios = build_cross_model_ratios(dfs)
    full_df = pd.concat([tr[["id"]].reset_index(drop=True)] + [dfs[k] for k, _ in SCORER_MODELS] + [ratios], axis=1)
    assert full_df.isna().sum().sum() == 0, "NaNs found in 5-LLM TRACE features!"

    out_pq = Path("I:/llm/sprint_85/data/modal_track_a_5llm_trace.parquet")
    full_df.to_parquet(out_pq, index=False)
    print(f"Saved 5-LLM TRACE bank {full_df.shape} -> {out_pq}")

    labels = sorted(tr["model"].unique())
    lbl2i = {l: i for i, l in enumerate(labels)}
    y = tr["model"].map(lbl2i).to_numpy(dtype=np.int64)
    folds = tr["fold"].to_numpy(dtype=np.int64)

    basic_cols = [f"{k}:{c}" for k, _ in SCORER_MODELS for c in FEAT_NAMES[:19]]
    all_cols = [c for c in full_df.columns if c != "id"]

    res = {"models": [r for _, r in SCORER_MODELS], "gpus": gpus, "timings_s": timings, "shape": list(full_df.shape)}
    for tag, cols in [("basic19", basic_cols), ("trace_menger_ratios", all_cols)]:
        X = np.nan_to_num(full_df[cols].to_numpy(np.float32), 0.0, 0.0, 0.0)
        oof = np.zeros((len(tr), 18), dtype=np.float64)
        for k in range(5):
            tr_m, va_m = folds != k, folds == k
            sc = StandardScaler().fit(X[tr_m])
            clf = LogisticRegression(C=0.05, class_weight="balanced", max_iter=600, random_state=42 + k)
            clf.fit(np.clip(sc.transform(X[tr_m]), -8, 8), y[tr_m])
            oof[va_m] = np.log(np.clip(clf.predict_proba(np.clip(sc.transform(X[va_m]), -8, 8)), 1e-8, 1.0))
        ba = float(balanced_accuracy_score(y, oof.argmax(1)))
        res[f"standalone_lr_{tag}_ba"] = ba
        print(f"5-LLM {tag:20s} 5-fold LR BA: {ba:.5f}")

    Path("I:/llm/sprint_85/results/phase2_modal_track_a_cv.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
