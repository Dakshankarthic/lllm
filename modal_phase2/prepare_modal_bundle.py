"""Build compact (~9 MB) training bundle for Modal cloud Phase 2 jobs."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

BUNDLE_DIR = Path("I:/llm/sprint_85/modal_phase2/bundle")
TRAIN_PATH = Path("I:/llm/workspace/work/kaggle_official_train_mirror.csv")
SPLIT_DIR = Path("I:/llm/workspace/work/public_oof/ntl-native-q8-multidepth-fivefold-0679")
POOL_PATH = Path("I:/llm/workspace/work/original_external_assets/ntl_open_pool.parquet")
MANIFEST_PATH = Path("I:/llm/sprint_85/data/clean_pool_manifest.parquet")


def main():
    BUNDLE_DIR.mkdir(parents=True, exist_ok=True)
    tr = pd.read_csv(TRAIN_PATH, dtype={"id": str})
    fold_id = np.full(len(tr), -1, dtype=np.int32)
    for k in range(5):
        sp = json.loads((SPLIT_DIR / f"fold{k}/split.json").read_text())
        fold_id[sp["validation_rows"]] = k
    assert (fold_id >= 0).all()
    tr["fold"] = fold_id
    out_tr = BUNDLE_DIR / "official_train.parquet"
    tr.to_parquet(out_tr, index=False, compression="zstd")

    manifest = pd.read_parquet(MANIFEST_PATH)
    pool = pd.read_parquet(POOL_PATH, columns=["id", "text", "model", "lab", "prompt_group"])
    assert (manifest["id"].values == pool["id"].values).all()
    clean = pool.loc[manifest["strict_clean"].values].copy()
    clean["host_likeness"] = manifest.loc[manifest["strict_clean"].values, "host_likeness"].values
    out_ext = BUNDLE_DIR / "strict_clean_35k.parquet"
    clean.to_parquet(out_ext, index=False, compression="zstd")

    print(f"official_train.parquet: {len(tr)} rows ({out_tr.stat().st_size / 1e6:.2f} MB)")
    print(f"strict_clean_35k.parquet: {len(clean)} rows ({out_ext.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
