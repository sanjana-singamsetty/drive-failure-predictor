"""ONNX export of the LightGBM model with a parity check, plus demo data for the static Space."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

from .features import FEATURES


def run(root: Path, clf, X, res, log=print) -> dict:
    import onnxruntime as ort
    from onnxmltools import convert_lightgbm
    from onnxmltools.convert.common.data_types import FloatTensorType

    art, space = root / "artifacts", root / "space"
    art.mkdir(exist_ok=True)
    space.mkdir(exist_ok=True)
    onx = convert_lightgbm(clf, initial_types=[("X", FloatTensorType([None, len(FEATURES)]))], zipmap=False, target_opset=15)
    p = art / "drive_risk.onnx"
    p.write_bytes(onx.SerializeToString())
    rnd = np.random.default_rng(0)
    idx = rnd.choice(len(X), min(200000, len(X)), replace=False)
    Xs = X.to_numpy(np.float32)[idx]
    s = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
    po = s.run(None, {"X": Xs})[1][:, 1]
    diff = float(np.max(np.abs(po - clf.predict_proba(Xs)[:, 1])))
    meta = {"features": FEATURES, "threshold": res["model"]["threshold"], "horizon_days": 30, "lead_days": 14,
            "test_drive_level": res["drive_level"]["lightgbm"]["test"],
            "baseline_drive_level": res["drive_level"]["smart_threshold"]["test"],
            "pr_auc_test": {k: res["row_level"][k]["test"] for k in ("lightgbm", "smart_threshold")}}
    (art / "model_meta.json").write_text(json.dumps(meta, indent=1, default=float))
    shutil.copy(p, space / "drive_risk.onnx")
    shutil.copy(art / "model_meta.json", space / "model_meta.json")
    out = {"bytes": p.stat().st_size, "max_abs_diff": diff, "rows": int(len(idx)), "parity_ok": diff < 1e-4}
    (root / "results" / "export.json").write_text(json.dumps(out, indent=1))
    log(f"export: {out}")
    return out
