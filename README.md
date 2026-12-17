# drive-failure-predictor: which drives fail in the next 30 days?

Predicts hard-drive failure from SMART telemetry on real Backblaze drive stats, compared against the
classic SMART-threshold rule, with a time-based split and a 14-day lead-time metric. CPU only.

- **Data:** Backblaze drive stats Q4 2025 to Q3 2026, streamed straight from the public zips
  (`curl | bsdtar`, nothing big written to disk) and sampled to 5% of drives by a hash of the
  serial number: 6,304,509 drive-days, 19,039 drives.
- **Split:** train Q4 2025 + Q1 2026, validation Q2 2026 (model choice and alert threshold), test Q3 2026.
- **Model:** LightGBM (100 trees, 15 leaves) on past-only features: SMART raw values, 7- and 30-day
  deltas, 30-day max, drive age. Exported to ONNX (104 KB), parity with Python to 1e-7.
- **Demo:** static Hugging Face Space in `space/` (type SMART values, get the model's alert decision in the browser).

## Results (test quarter Q3 2026, from `reports/REPORT.md`)

| System | PR-AUC (30-day label) | alerted drives | precision@14 | recall@14 |
|---|---|---|---|---|
| SMART-threshold rule (any of 5/187/188/197/198 > 0) | 0.051 | 1654 | 0.006 | 0.213 |
| LightGBM | 0.055 | 74 | 0.054 | 0.085 |

Honest reading: LightGBM ranks drive-days slightly better than the rule (PR-AUC 0.055 vs
0.051, prevalence 0.0009) and its alerts are about 9× more precise, but it
catches fewer failing drives 14+ days ahead. The TODO targets (precision ≥ 0.40 and recall ≥ 0.50 at a 14-day
lead) are **not** met. On 4 of the 7 large drive models with failures the rule beats the model. 13 of
47 test failures had no critical SMART signal at all in their last 30 days. Class weights,
suggested in the TODO, lowered validation PR-AUC, so the chosen model has none. Full tables, per-model
results, calibration and the model-selection grid: [reports/REPORT.md](reports/REPORT.md).

## Install and run

Needs Python 3.10+, `curl` and `bsdtar` (macOS has both; Linux: `apt install libarchive-tools`).

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.lock.txt
.venv/bin/pip install -e . --no-deps
.venv/bin/python -m pytest -q            # leakage, labels and censoring tests
.venv/bin/drive-failure all              # ingest (~6.4 GB streamed, ~10 min) -> evaluate -> ONNX -> report
```

Single steps: `drive-failure ingest Q3_2026`, `drive-failure evaluate`, `drive-failure report`.
Preview the demo: `cd space && python3 -m http.server`.

## Release

`notebooks/kaggle.ipynb` reruns everything on Kaggle and, with the secret `HF_TOKEN`, publishes the
model (`drive-failure-risk`) and the static Space (`drive-failure-risk-demo`) via `release/publish_hf.py`.

## Layout

`src/drive_failure/ingest.py` streaming sampler · `features.py` labels, censoring, past-only features ·
`evaluate.py` split, model grid, drive-level 14-day metrics · `export.py` ONNX + parity · `report.py`.

