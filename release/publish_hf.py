"""Publish the ONNX model and the static Space to the Hugging Face Hub (needs HF_TOKEN).

    python release/publish_hf.py --dry-run
    HF_TOKEN=... python release/publish_hf.py
"""
import argparse
import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GITHUB = "https://github.com/sanjana-singamsetty/drive-failure-predictor"


def card() -> str:
    r = json.loads((ROOT / "results" / "results.json").read_text())
    t, b = r["drive_level"]["lightgbm"]["test"], r["drive_level"]["smart_threshold"]["test"]
    rl = r["row_level"]
    return f"""---
license: mit
library_name: onnx
tags: [tabular-classification, predictive-maintenance, lightgbm, onnx, backblaze]
---

# Drive failure risk (LightGBM, ONNX)

Scores a drive-day from Backblaze SMART telemetry for failure in the next 30 days. Code and full report: {GITHUB}
Input: float32 [N, {len(r['model']['features'])}] in the order of `model_meta.json` `features`; output column 1 is the score.

Test quarter (Q3 2026, trained on Q4 2025 + Q1 2026, threshold from Q2 2026), 5% drive sample:

| System | PR-AUC | alerted drives | precision@14 | recall@14 |
|---|---|---|---|---|
| SMART-threshold rule | {rl['smart_threshold']['test']:.3f} | {b['alerts']} | {b['precision@14']:.3f} | {b['recall@14']:.3f} |
| LightGBM | {rl['lightgbm']['test']:.3f} | {t['alerts']} | {t['precision@14']:.3f} | {t['recall@14']:.3f} |

The TODO targets (precision ≥ 0.40, recall ≥ 0.50 at a 14-day lead) are **not** met.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    st = ROOT / "release" / "_staging"
    st.mkdir(parents=True, exist_ok=True)
    for p in (ROOT / "artifacts").iterdir():
        shutil.copy(p, st / p.name)
    (st / "README.md").write_text(card())
    print("model:", sorted(p.name for p in st.iterdir()), "space:", sorted(p.name for p in (ROOT / "space").iterdir()))
    if a.dry_run:
        return
    from huggingface_hub import HfApi

    api = HfApi(token=os.environ["HF_TOKEN"])
    user = api.whoami()["name"]
    for kind, name, folder, extra in [("model", "drive-failure-risk", st, {}),
                                      ("space", "drive-failure-risk-demo", ROOT / "space", {"space_sdk": "static"})]:
        api.create_repo(f"{user}/{name}", repo_type=kind, exist_ok=True, **extra)
        api.upload_folder(repo_id=f"{user}/{name}", repo_type=kind, folder_path=str(folder))
        print("published", kind, f"{user}/{name}")


if __name__ == "__main__":
    main()
