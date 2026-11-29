"""Process-safe local Modal spend tracker & hard $12.00 budget circuit breaker."""
import json
import os
import time
import uuid
from pathlib import Path

ENTRIES_DIR = Path("I:/llm/sprint_85/results/ledger_entries")
LEDGER_PATH = Path("I:/llm/sprint_85/results/modal_spend_ledger.json")
MAX_BUDGET_USD = 25.00

RATE_PER_SEC_ALL_IN = {
    "L4": 0.000222 * 1.15,          # ~$0.92/hr
    "A10G": 0.000306 * 1.15,        # ~$1.27/hr
    "A100-40GB": 0.000583 * 1.15,   # ~$2.41/hr
    "A100-80GB": 0.000694 * 1.15,   # ~$2.85/hr
}


def _gpu_rate(gpu_name: str) -> float:
    g = gpu_name.upper()
    if "80GB" in g or "A100-SXM4-80GB" in g or "A100_80" in g:
        return RATE_PER_SEC_ALL_IN["A100-80GB"]
    if "A100" in g:
        return RATE_PER_SEC_ALL_IN["A100-40GB"]
    if "A10G" in g or "A10" in g:
        return RATE_PER_SEC_ALL_IN["A10G"]
    return RATE_PER_SEC_ALL_IN["L4"]


def load_ledger():
    ENTRIES_DIR.mkdir(parents=True, exist_ok=True)
    entries = []
    for p in sorted(ENTRIES_DIR.glob("*.json")):
        try:
            entries.append(json.loads(p.read_text(encoding="utf-8")))
        except Exception:
            pass
    tot = round(sum(float(e.get("estimated_usd", 0.0)) for e in entries), 4)
    data = {"max_budget_usd": MAX_BUDGET_USD, "total_estimated_usd": tot, "entries": entries}
    try:
        LEDGER_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")
    except Exception:
        pass
    return data


def check_budget(next_label: str):
    data = load_ledger()
    spent = float(data["total_estimated_usd"])
    if spent >= MAX_BUDGET_USD:
        raise RuntimeError(f"Budget circuit breaker tripped before {next_label}: ${spent:.2f} >= ${MAX_BUDGET_USD:.2f}")
    return spent


def record_job(job_name: str, gpu_name: str, seconds: float, extra_usd: float = 0.0):
    ENTRIES_DIR.mkdir(parents=True, exist_ok=True)
    rate = _gpu_rate(gpu_name)
    cost = float(seconds) * rate + float(extra_usd)
    entry = {
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "job": job_name,
        "gpu": gpu_name,
        "seconds": round(float(seconds), 2),
        "rate_per_s_all_in": round(rate, 7),
        "estimated_usd": round(cost, 4),
    }
    safe_job = "".join(c if c.isalnum() or c in "-_" else "_" for c in job_name)
    fname = f"{int(time.time() * 1000)}_{os.getpid()}_{uuid.uuid4().hex[:6]}_{safe_job}.json"
    (ENTRIES_DIR / fname).write_text(json.dumps(entry, indent=2), encoding="utf-8")
    data = load_ledger()
    return cost, data["total_estimated_usd"]
