"""Modal Track D: Parallel 5-Fold Multi-Resolution Prompt-Centered Backbones with $12 Budget Circuit Breaker."""
import io
import json
import tarfile
from pathlib import Path

import modal
import numpy as np
import pandas as pd

app = modal.App("sprint85-track-d-multires-5fold")
hf_vol = modal.Volume.from_name("sprint85-hf-cache", create_if_missing=True)
ckpt_vol = modal.Volume.from_name("sprint85-checkpoints", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.5.0",
        "transformers>=4.48.0",
        "peft>=0.14.0",
        "accelerate",
        "safetensors",
        "sentencepiece",
        "protobuf",
        "scikit-learn",
        "pandas",
        "pyarrow",
        "numpy",
    )
    .add_local_file("I:/llm/sprint_85/modal_phase2/bundle/official_train.parquet", "/root/official_train.parquet")
    .add_local_file("I:/llm/sprint_85/modal_phase2/bundle/strict_clean_35k.parquet", "/root/strict_clean_35k.parquet")
)


def _pack_safetensors_tar(tensors_dict, meta_dict):
    from safetensors.torch import save
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        st_bytes = save(tensors_dict)
        ti = tarfile.TarInfo("adapter_and_heads.safetensors")
        ti.size = len(st_bytes)
        tf.addfile(ti, io.BytesIO(st_bytes))
        mb = json.dumps(meta_dict, indent=2).encode("utf-8")
        mi = tarfile.TarInfo("meta.json")
        mi.size = len(mb)
        tf.addfile(mi, io.BytesIO(mb))
    return buf.getvalue()


@app.function(image=image, gpu=["L4", "A10G"], timeout=1200, volumes={"/root/hf_cache": hf_vol, "/root/ckpts": ckpt_vol})
def deberta_stage1_warmup() -> tuple[str, float, str]:
    import os
    import time
    os.environ["HF_HOME"] = "/root/hf_cache"
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from safetensors.torch import save_file
    from transformers import AutoModel, AutoTokenizer

    t0 = time.time()
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    tr = pd.read_parquet("/root/official_train.parquet")
    ext = pd.read_parquet("/root/strict_clean_35k.parquet")
    labels = sorted(tr["model"].unique())
    lbl2i = {l: i for i, l in enumerate(labels)}

    repo = "microsoft/deberta-v3-large"
    tok = AutoTokenizer.from_pretrained(repo)
    base = AutoModel.from_pretrained(repo, torch_dtype=torch.bfloat16).to(device)
    lcfg = LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05, bias="none", target_modules=["query_proj", "key_proj", "value_proj", "dense"])
    peft_m = get_peft_model(base, lcfg)
    hid = base.config.hidden_size

    norm = nn.LayerNorm(hid * 2).to(device)
    head_plain = nn.Linear(hid * 2, 18).to(device)
    head_cent = nn.Linear(hid * 2, 18).to(device)

    ext_sub = ext.groupby("model", group_keys=False).head(700).reset_index(drop=True)
    ext_ids = tok(ext_sub["text"].fillna("").astype(str).tolist(), truncation=True, max_length=384)["input_ids"]
    ext_y = ext_sub["model"].map(lbl2i).to_numpy(dtype=np.int64)

    def make_batch(seqs, ys):
        w = max(len(s) for s in seqs)
        ii = torch.full((len(seqs), w), tok.pad_token_id, dtype=torch.long, device=device)
        am = torch.zeros((len(seqs), w), dtype=torch.long, device=device)
        for i, s in enumerate(seqs):
            ii[i, :len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            am[i, :len(s)] = 1
        return ii, am, torch.tensor(ys, dtype=torch.long, device=device)

    params = [p for p in peft_m.parameters() if p.requires_grad] + list(norm.parameters()) + list(head_plain.parameters()) + list(head_cent.parameters())
    opt = torch.optim.AdamW(params, lr=2e-4, weight_decay=0.01)
    rng = np.random.default_rng(42)
    ord_i = np.arange(len(ext_ids))
    rng.shuffle(ord_i)

    peft_m.train()
    for s in range(0, len(ord_i), 16):
        b = ord_i[s:s + 16]
        ii, am, yy = make_batch([ext_ids[j] for j in b], ext_y[b])
        opt.zero_grad()
        out = peft_m(input_ids=ii, attention_mask=am).last_hidden_state.float()
        m = am.unsqueeze(-1).float()
        mean_p = (out * m).sum(1) / m.sum(1).clamp(min=1.0)
        max_p = out.masked_fill(m == 0, -1e4).max(1).values
        feat = norm(torch.cat([mean_p, max_p], dim=-1))
        loss = F.cross_entropy(head_plain(feat), yy, label_smoothing=0.05)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

    out_dir = Path("/root/ckpts/deberta_v3_multires")
    out_dir.mkdir(parents=True, exist_ok=True)
    sd = {k: v.detach().cpu().contiguous() for k, v in peft_m.state_dict().items() if "lora_" in k}
    for k, v in norm.state_dict().items():
        sd[f"norm.{k}"] = v.detach().cpu().contiguous()
    for k, v in head_plain.state_dict().items():
        sd[f"head_plain.{k}"] = v.detach().cpu().contiguous()
    for k, v in head_cent.state_dict().items():
        sd[f"head_cent.{k}"] = v.detach().cpu().contiguous()
    save_file(sd, str(out_dir / "warmup.safetensors"))
    ckpt_vol.commit()
    hf_vol.commit()
    dt = float(time.time() - t0)
    print(f"[DeBERTa] Warmup done in {dt:.1f}s on {gpu_name}", flush=True)
    return str(out_dir / "warmup.safetensors"), dt, gpu_name


@app.function(image=image, gpu=["L4", "A10G"], timeout=1200, max_containers=3, volumes={"/root/hf_cache": hf_vol, "/root/ckpts": ckpt_vol})
def train_deberta_fold(fold: int) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, bytes, float, str]:
    import os
    import time
    os.environ["HF_HOME"] = "/root/hf_cache"
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from safetensors.torch import load_file
    from sklearn.metrics import balanced_accuracy_score
    from transformers import AutoModel, AutoTokenizer

    t0 = time.time()
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    ckpt_vol.reload()
    tr = pd.read_parquet("/root/official_train.parquet")
    labels = sorted(tr["model"].unique())
    lbl2i = {l: i for i, l in enumerate(labels)}

    repo = "microsoft/deberta-v3-large"
    tok = AutoTokenizer.from_pretrained(repo)
    base = AutoModel.from_pretrained(repo, torch_dtype=torch.bfloat16).to(device)
    lcfg = LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05, bias="none", target_modules=["query_proj", "key_proj", "value_proj", "dense"])
    peft_m = get_peft_model(base, lcfg)
    hid = base.config.hidden_size
    norm = nn.LayerNorm(hid * 2).to(device)
    head_plain = nn.Linear(hid * 2, 18).to(device)
    head_cent = nn.Linear(hid * 2, 18).to(device)

    warm = load_file("/root/ckpts/deberta_v3_multires/warmup.safetensors")
    sd_p = peft_m.state_dict()
    for k, v in warm.items():
        if k in sd_p:
            sd_p[k].copy_(v.to(device))
    norm.load_state_dict({k.split("norm.", 1)[1]: v.to(device) for k, v in warm.items() if k.startswith("norm.")})
    head_plain.load_state_dict({k.split("head_plain.", 1)[1]: v.to(device) for k, v in warm.items() if k.startswith("head_plain.")})
    head_cent.load_state_dict({k.split("head_cent.", 1)[1]: v.to(device) for k, v in warm.items() if k.startswith("head_cent.")})

    tr_ids_all = tok(tr["text"].fillna("").astype(str).tolist(), truncation=True, max_length=384)["input_ids"]
    tr_y_all = tr["model"].map(lbl2i).to_numpy(dtype=np.int64)
    folds = tr["fold"].to_numpy(dtype=np.int64)
    tr_idx = np.where(folds != fold)[0]
    va_idx = np.where(folds == fold)[0]

    p_map = {}
    for r, pid in zip(tr_idx, tr["prompt_id"].iloc[tr_idx].values):
        p_map.setdefault(pid, []).append(int(r))
    p_keys = list(p_map.keys())
    vp_map = {}
    for pos, r in enumerate(va_idx):
        vp_map.setdefault(tr["prompt_id"].iat[r], []).append(pos)

    def make_batch(seqs, ys=None):
        w = max(len(s) for s in seqs)
        ii = torch.full((len(seqs), w), tok.pad_token_id, dtype=torch.long, device=device)
        am = torch.zeros((len(seqs), w), dtype=torch.long, device=device)
        for i, s in enumerate(seqs):
            ii[i, :len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            am[i, :len(s)] = 1
        if ys is None:
            return ii, am
        return ii, am, torch.tensor(ys, dtype=torch.long, device=device)

    def extract_feat(ii, am):
        out = peft_m(input_ids=ii, attention_mask=am).last_hidden_state.float()
        m = am.unsqueeze(-1).float()
        mean_p = (out * m).sum(1) / m.sum(1).clamp(min=1.0)
        max_p = out.masked_fill(m == 0, -1e4).max(1).values
        return norm(torch.cat([mean_p, max_p], dim=-1))

    lora_params = [p for p in peft_m.parameters() if p.requires_grad]
    head_params = list(norm.parameters()) + list(head_plain.parameters()) + list(head_cent.parameters())
    all_params = lora_params + head_params
    epochs = 5
    opt = torch.optim.AdamW([{"params": lora_params, "lr": 6e-5}, {"params": head_params, "lr": 3e-4}], weight_decay=0.02)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * len(p_keys))
    rng = np.random.default_rng(42 + fold)

    best_ba = -1.0
    best_plain = None
    best_cent = None
    best_sd = None

    for ep in range(epochs):
        peft_m.train()
        norm.train()
        head_plain.train()
        head_cent.train()
        rng.shuffle(p_keys)
        for pid in p_keys:
            rows = p_map[pid]
            ii, am, yy = make_batch([tr_ids_all[r] for r in rows], tr_y_all[rows])
            opt.zero_grad()
            feat = extract_feat(ii, am)
            feat_c = feat - feat.mean(0, keepdim=True)
            lg_p = head_plain(feat)
            lg_c = head_cent(feat_c)
            fn = F.normalize(feat_c, dim=-1)
            sim = fn @ fn.T
            eye = torch.eye(len(rows), device=device, dtype=torch.bool)
            loss_sib = torch.clamp(sim[~eye] - 0.10, min=0.0).pow(2).mean() if len(rows) >= 2 else 0.0
            loss = F.cross_entropy(lg_p, yy, label_smoothing=0.05) + 0.5 * F.cross_entropy(lg_c, yy, label_smoothing=0.05) + 0.35 * loss_sib
            loss.backward()
            torch.nn.utils.clip_grad_norm_(all_params, 1.0)
            opt.step()
            sched.step()

        peft_m.eval()
        norm.eval()
        head_plain.eval()
        head_cent.eval()
        va_feats = np.zeros((len(va_idx), hid * 2), dtype=np.float32)
        va_p = np.zeros((len(va_idx), 18), dtype=np.float32)
        with torch.no_grad():
            for s in range(0, len(va_idx), 32):
                sub = va_idx[s:s + 32]
                ii, am = make_batch([tr_ids_all[r] for r in sub])
                f = extract_feat(ii, am)
                va_feats[s:s + len(sub)] = f.cpu().numpy()
                va_p[s:s + len(sub)] = head_plain(f).cpu().numpy()
            va_feats_c = va_feats.copy()
            for pos_list in vp_map.values():
                if len(pos_list) >= 2:
                    va_feats_c[pos_list] -= va_feats_c[pos_list].mean(0, keepdims=True)
            va_c = head_cent(torch.tensor(va_feats_c, device=device)).cpu().numpy()

        ba = float(balanced_accuracy_score(tr_y_all[va_idx], (0.65 * va_p + 0.35 * va_c).argmax(1)))
        if ba > best_ba:
            best_ba = ba
            best_plain = va_p
            best_cent = va_c
            best_sd = {k: v.detach().cpu().contiguous() for k, v in peft_m.state_dict().items() if "lora_" in k}
            for k, v in norm.state_dict().items():
                best_sd[f"norm.{k}"] = v.detach().cpu().contiguous()
            for k, v in head_plain.state_dict().items():
                best_sd[f"head_plain.{k}"] = v.detach().cpu().contiguous()
            for k, v in head_cent.state_dict().items():
                best_sd[f"head_cent.{k}"] = v.detach().cpu().contiguous()

    dt = float(time.time() - t0)
    print(f"[DeBERTa fold {fold}] best BA={best_ba:.5f} in {dt:.1f}s on {gpu_name}", flush=True)
    tar_bytes = _pack_safetensors_tar(best_sd, {"model": repo, "fold": fold, "best_ba": best_ba, "labels": labels, "max_len": 384})
    return fold, va_idx, best_plain, best_cent, tar_bytes, dt, gpu_name


LLM_CFGS = {
    "llama31_8b": {
        "repo": "unsloth/Meta-Llama-3.1-8B",
        "taps": [4, 8, 12, 16, 20, 24, 28, 32],
        "bs_warm": 16,
        "lora_lr": 4e-5,
        "head_lr": 3e-4,
    },
    "gemma2_9b": {
        "repo": "unsloth/gemma-2-9b",
        "taps": [6, 12, 18, 24, 30, 36, 42],
        "bs_warm": 12,
        "lora_lr": 4e-5,
        "head_lr": 3e-4,
    },
}


@app.function(image=image, gpu=["A100-40GB", "A100-80GB"], timeout=1200, volumes={"/root/hf_cache": hf_vol, "/root/ckpts": ckpt_vol})
def llm_stage1_warmup(arch_key: str) -> tuple[str, float, str]:
    import os
    import time
    os.environ["HF_HOME"] = "/root/hf_cache"
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from safetensors.torch import save_file
    from transformers import AutoModel, AutoTokenizer

    cfg = LLM_CFGS[arch_key]
    repo, taps = cfg["repo"], cfg["taps"]
    t0 = time.time()
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    tr = pd.read_parquet("/root/official_train.parquet")
    ext = pd.read_parquet("/root/strict_clean_35k.parquet")
    labels = sorted(tr["model"].unique())
    lbl2i = {l: i for i, l in enumerate(labels)}

    tok = AutoTokenizer.from_pretrained(repo)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    base = AutoModel.from_pretrained(repo, torch_dtype=torch.bfloat16).to(device)
    lcfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    peft_m = get_peft_model(base, lcfg)
    hid = base.config.hidden_size
    norms = nn.ModuleList([nn.LayerNorm(hid) for _ in taps]).to(device)
    head_plain = nn.Linear(hid * len(taps), 18).to(device)
    head_cent = nn.Linear(hid * len(taps), 18).to(device)

    ext_sub = ext.groupby("model", group_keys=False).head(500).reset_index(drop=True)
    ext_ids = tok(ext_sub["text"].fillna("").astype(str).tolist(), truncation=True, max_length=384)["input_ids"]
    ext_y = ext_sub["model"].map(lbl2i).to_numpy(dtype=np.int64)

    def make_batch(seqs, ys):
        w = max(len(s) for s in seqs)
        ii = torch.full((len(seqs), w), tok.pad_token_id, dtype=torch.long, device=device)
        am = torch.zeros((len(seqs), w), dtype=torch.long, device=device)
        for i, s in enumerate(seqs):
            ii[i, :len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            am[i, :len(s)] = 1
        return ii, am, torch.tensor(ys, dtype=torch.long, device=device)

    def extract_taps(ii, am):
        hs = peft_m(input_ids=ii, attention_mask=am, output_hidden_states=True, use_cache=False).hidden_states
        m = am.unsqueeze(-1).float()
        m[:, 0] = 0
        denom = m.sum(1).clamp(min=1.0)
        return torch.cat([nm((hs[l].float() * m).sum(1) / denom) for l, nm in zip(taps, norms)], dim=-1)

    lora_params = [p for p in peft_m.parameters() if p.requires_grad]
    head_params = list(norms.parameters()) + list(head_plain.parameters()) + list(head_cent.parameters())
    all_params = lora_params + head_params
    opt = torch.optim.AdamW(all_params, lr=1e-4, weight_decay=0.01)

    rng = np.random.default_rng(42)
    ord_i = np.arange(len(ext_ids))
    rng.shuffle(ord_i)
    peft_m.train()
    for s in range(0, len(ord_i), cfg["bs_warm"]):
        b = ord_i[s:s + cfg["bs_warm"]]
        ii, am, yy = make_batch([ext_ids[j] for j in b], ext_y[b])
        opt.zero_grad()
        feats = extract_taps(ii, am)
        loss = F.cross_entropy(head_plain(feats), yy, label_smoothing=0.05)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(all_params, 1.0)
        opt.step()

    out_dir = Path(f"/root/ckpts/{arch_key}_multires")
    out_dir.mkdir(parents=True, exist_ok=True)
    sd = {k: v.detach().cpu().contiguous() for k, v in peft_m.state_dict().items() if "lora_" in k}
    for k, v in norms.state_dict().items():
        sd[f"norms.{k}"] = v.detach().cpu().contiguous()
    for k, v in head_plain.state_dict().items():
        sd[f"head_plain.{k}"] = v.detach().cpu().contiguous()
    for k, v in head_cent.state_dict().items():
        sd[f"head_cent.{k}"] = v.detach().cpu().contiguous()
    save_file(sd, str(out_dir / "warmup.safetensors"))
    ckpt_vol.commit()
    hf_vol.commit()
    dt = float(time.time() - t0)
    print(f"[{arch_key}] Warmup complete in {dt:.1f}s on {gpu_name}", flush=True)
    return str(out_dir / "warmup.safetensors"), dt, gpu_name


@app.function(image=image, gpu=["A100-40GB", "A100-80GB"], timeout=1200, max_containers=3, volumes={"/root/hf_cache": hf_vol, "/root/ckpts": ckpt_vol})
def train_llm_fold(args: tuple[str, int]) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, bytes, float, str]:
    import os
    import time
    arch_key, fold = args
    os.environ["HF_HOME"] = "/root/hf_cache"
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from safetensors.torch import load_file
    from sklearn.metrics import balanced_accuracy_score
    from transformers import AutoModel, AutoTokenizer

    cfg = LLM_CFGS[arch_key]
    repo, taps = cfg["repo"], cfg["taps"]
    t0 = time.time()
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    ckpt_vol.reload()

    tr = pd.read_parquet("/root/official_train.parquet")
    labels = sorted(tr["model"].unique())
    lbl2i = {l: i for i, l in enumerate(labels)}

    tok = AutoTokenizer.from_pretrained(repo)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    base = AutoModel.from_pretrained(repo, torch_dtype=torch.bfloat16).to(device)
    lcfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    peft_m = get_peft_model(base, lcfg)
    hid = base.config.hidden_size
    norms = nn.ModuleList([nn.LayerNorm(hid) for _ in taps]).to(device)
    head_plain = nn.Linear(hid * len(taps), 18).to(device)
    head_cent = nn.Linear(hid * len(taps), 18).to(device)

    warm = load_file(f"/root/ckpts/{arch_key}_multires/warmup.safetensors")
    sd_p = peft_m.state_dict()
    for k, v in warm.items():
        if k in sd_p:
            sd_p[k].copy_(v.to(device))
    norms.load_state_dict({k.split("norms.", 1)[1]: v.to(device) for k, v in warm.items() if k.startswith("norms.")})
    head_plain.load_state_dict({k.split("head_plain.", 1)[1]: v.to(device) for k, v in warm.items() if k.startswith("head_plain.")})
    head_cent.load_state_dict({k.split("head_cent.", 1)[1]: v.to(device) for k, v in warm.items() if k.startswith("head_cent.")})

    tr_ids_all = tok(tr["text"].fillna("").astype(str).tolist(), truncation=True, max_length=384)["input_ids"]
    tr_y_all = tr["model"].map(lbl2i).to_numpy(dtype=np.int64)
    folds = tr["fold"].to_numpy(dtype=np.int64)
    tr_idx = np.where(folds != fold)[0]
    va_idx = np.where(folds == fold)[0]

    p_map = {}
    for r, pid in zip(tr_idx, tr["prompt_id"].iloc[tr_idx].values):
        p_map.setdefault(pid, []).append(int(r))
    p_keys = list(p_map.keys())
    vp_map = {}
    for pos, r in enumerate(va_idx):
        vp_map.setdefault(tr["prompt_id"].iat[r], []).append(pos)

    def make_batch(seqs, ys=None):
        w = max(len(s) for s in seqs)
        ii = torch.full((len(seqs), w), tok.pad_token_id, dtype=torch.long, device=device)
        am = torch.zeros((len(seqs), w), dtype=torch.long, device=device)
        for i, s in enumerate(seqs):
            ii[i, :len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            am[i, :len(s)] = 1
        if ys is None:
            return ii, am
        return ii, am, torch.tensor(ys, dtype=torch.long, device=device)

    def extract_taps(ii, am):
        hs = peft_m(input_ids=ii, attention_mask=am, output_hidden_states=True, use_cache=False).hidden_states
        m = am.unsqueeze(-1).float()
        m[:, 0] = 0
        denom = m.sum(1).clamp(min=1.0)
        return torch.cat([nm((hs[l].float() * m).sum(1) / denom) for l, nm in zip(taps, norms)], dim=-1)

    lora_params = [p for p in peft_m.parameters() if p.requires_grad]
    head_params = list(norms.parameters()) + list(head_plain.parameters()) + list(head_cent.parameters())
    all_params = lora_params + head_params
    epochs = 3
    opt = torch.optim.AdamW([{"params": lora_params, "lr": cfg["lora_lr"]}, {"params": head_params, "lr": cfg["head_lr"]}], weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * len(p_keys))
    rng = np.random.default_rng(42 + fold)

    best_ba = -1.0
    best_plain = None
    best_cent = None
    best_sd = None

    for ep in range(epochs):
        peft_m.train()
        norms.train()
        head_plain.train()
        head_cent.train()
        rng.shuffle(p_keys)
        for pid in p_keys:
            rows = p_map[pid]
            ii, am, yy = make_batch([tr_ids_all[r] for r in rows], tr_y_all[rows])
            opt.zero_grad()
            feats = extract_taps(ii, am)
            feats_c = feats - feats.mean(0, keepdim=True)
            lg_p = head_plain(feats)
            lg_c = head_cent(feats_c)
            fn = F.normalize(feats_c, dim=-1)
            sim = fn @ fn.T
            eye = torch.eye(len(rows), device=device, dtype=torch.bool)
            loss_sib = torch.clamp(sim[~eye] - 0.10, min=0.0).pow(2).mean() if len(rows) >= 2 else 0.0
            loss = F.cross_entropy(lg_p, yy, label_smoothing=0.05) + 0.5 * F.cross_entropy(lg_c, yy, label_smoothing=0.05) + 0.35 * loss_sib
            loss.backward()
            torch.nn.utils.clip_grad_norm_(all_params, 1.0)
            opt.step()
            sched.step()

        peft_m.eval()
        norms.eval()
        head_plain.eval()
        head_cent.eval()
        va_feats = np.zeros((len(va_idx), hid * len(taps)), dtype=np.float32)
        va_p = np.zeros((len(va_idx), 18), dtype=np.float32)
        with torch.no_grad():
            for s in range(0, len(va_idx), 16):
                sub = va_idx[s:s + 16]
                ii, am = make_batch([tr_ids_all[r] for r in sub])
                f = extract_taps(ii, am)
                va_feats[s:s + len(sub)] = f.cpu().numpy()
                va_p[s:s + len(sub)] = head_plain(f).cpu().numpy()
            va_feats_c = va_feats.copy()
            for pos_list in vp_map.values():
                if len(pos_list) >= 2:
                    va_feats_c[pos_list] -= va_feats_c[pos_list].mean(0, keepdims=True)
            va_c = head_cent(torch.tensor(va_feats_c, device=device)).cpu().numpy()

        ba = float(balanced_accuracy_score(tr_y_all[va_idx], (0.65 * va_p + 0.35 * va_c).argmax(1)))
        if ba > best_ba:
            best_ba = ba
            best_plain = va_p
            best_cent = va_c
            best_sd = {k: v.detach().cpu().contiguous() for k, v in peft_m.state_dict().items() if "lora_" in k}
            for k, v in norms.state_dict().items():
                best_sd[f"norms.{k}"] = v.detach().cpu().contiguous()
            for k, v in head_plain.state_dict().items():
                best_sd[f"head_plain.{k}"] = v.detach().cpu().contiguous()
            for k, v in head_cent.state_dict().items():
                best_sd[f"head_cent.{k}"] = v.detach().cpu().contiguous()

    dt = float(time.time() - t0)
    print(f"[{arch_key} fold {fold}] best BA={best_ba:.5f} in {dt:.1f}s on {gpu_name}", flush=True)
    tar_bytes = _pack_safetensors_tar(best_sd, {"model": repo, "taps": taps, "fold": fold, "best_ba": best_ba, "labels": labels, "max_len": 384})
    return fold, va_idx, best_plain, best_cent, tar_bytes, dt, gpu_name


def _save_5fold_outputs(name, results, tr):
    import sys
    sys.path.insert(0, "I:/llm/sprint_85/modal_phase2")
    from spend_ledger import record_job
    from sklearn.metrics import balanced_accuracy_score
    labels = sorted(tr["model"].unique())
    lbl2i = {l: i for i, l in enumerate(labels)}
    y = tr["model"].map(lbl2i).to_numpy(dtype=np.int64)

    out_dir = Path(f"I:/llm/sprint_85/checkpoints/{name}")
    out_dir.mkdir(parents=True, exist_ok=True)
    oof_p = np.zeros((len(tr), 18), dtype=np.float32)
    oof_c = np.zeros((len(tr), 18), dtype=np.float32)

    for fold, va_idx, vp, vc, tar_bytes, dt, gpu_name in results:
        oof_p[va_idx] = vp
        oof_c[va_idx] = vc
        fdir = out_dir / f"fold{fold}"
        fdir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:gz") as tf:
            tf.extractall(fdir)
        cost, tot = record_job(f"{name}_fold{fold}", gpu_name, dt)
        print(f"  saved {name}/fold{fold} ({dt:.1f}s on {gpu_name}, est=${cost:.4f}, total=${tot:.4f})")

    np.savez(out_dir / "oof.npz", plain=oof_p, centered=oof_c, labels=np.array(labels), ids=tr["id"].to_numpy(dtype=str))
    ba_p = float(balanced_accuracy_score(y, oof_p.argmax(1)))
    ba_c = float(balanced_accuracy_score(y, oof_c.argmax(1)))
    ba_mix = float(balanced_accuracy_score(y, (0.65 * oof_p + 0.35 * oof_c).argmax(1)))
    print(f"=== {name} Full 5-Fold OOF: plain={ba_p:.5f} | cent={ba_c:.5f} | mix={ba_mix:.5f} -> {out_dir} ===")


@app.local_entrypoint()
def main(mode: str = "deberta"):
    import sys
    sys.path.insert(0, "I:/llm/sprint_85/modal_phase2")
    from spend_ledger import check_budget, record_job
    tr = pd.read_parquet("I:/llm/sprint_85/modal_phase2/bundle/official_train.parquet")
    if mode in ("deberta", "all"):
        check_budget("deberta")
        _, dt_w, gpu_w = deberta_stage1_warmup.remote()
        cost, tot = record_job("deberta_warmup", gpu_w, dt_w, extra_usd=0.05)
        print(f"DeBERTa warmup: {dt_w:.1f}s on {gpu_w} (est=${cost:.4f}, total=${tot:.4f})")
        res = list(train_deberta_fold.map(range(5)))
        _save_5fold_outputs("deberta_v3_multires", res, tr)

    if mode in ("llama31", "all"):
        check_budget("llama31")
        _, dt_w, gpu_w = llm_stage1_warmup.remote("llama31_8b")
        cost, tot = record_job("llama31_warmup", gpu_w, dt_w)
        print(f"Llama3.1 warmup: {dt_w:.1f}s on {gpu_w} (est=${cost:.4f}, total=${tot:.4f})")
        res = list(train_llm_fold.map([("llama31_8b", f) for f in range(5)]))
        _save_5fold_outputs("llama31_8b_multires", res, tr)

    if mode in ("gemma2", "all"):
        check_budget("gemma2")
        _, dt_w, gpu_w = llm_stage1_warmup.remote("gemma2_9b")
        cost, tot = record_job("gemma2_warmup", gpu_w, dt_w)
        print(f"Gemma2 warmup: {dt_w:.1f}s on {gpu_w} (est=${cost:.4f}, total=${tot:.4f})")
        res = list(train_llm_fold.map([("gemma2_9b", f) for f in range(5)]))
        _save_5fold_outputs("gemma2_9b_multires", res, tr)
