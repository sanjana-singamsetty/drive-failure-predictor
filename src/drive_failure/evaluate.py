"""Time-based split, LightGBM vs SMART-threshold baseline, drive-level 14-day-lead metrics.

Split by quarter: train = Q4 2025 + Q1 2026, validation = Q2 2026, test = Q3 2026.
Rows enter a split only if their whole 30-day label window lies inside that split, so no label
reaches across a boundary. The validation quarter picks the alert threshold and the number of
trees; the test quarter is scored once.

Drive-level alert metrics (per split window W = [start, end - 30 days]):
  the drive's alert day is the first day in W whose score >= threshold.
  precision@14  = alerted drives that fail 14..30 days after their alert / alerted drives
  precision     = alerted drives that fail 1..30 days after their alert / alerted drives
  recall@14     = drives failing in [start + 14, end] that were alerted 14..30 days before failing
                  / those failing drives
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from .features import CRITICAL, FEATURES, HORIZON, add_features, add_labels, baseline_score, load

SPLITS = {"train": ("2025-10-01", "2026-03-31"), "val": ("2026-04-01", "2026-06-30"), "test": ("2026-07-01", "2026-09-30")}
LEAD = 14
LGBM = dict(learning_rate=0.05, num_leaves=15, min_child_samples=200, subsample=0.8,
            subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, random_state=0, verbose=-1)
# Picked on the validation quarter (row-level PR-AUC). "balanced" = negatives/positives (class weights).
GRID = [{"pos_weight": w, "n_estimators": n} for w in ("1", "10", "sqrt", "balanced") for n in (100, 300)]


def window(df, split):
    a, b = (pd.Timestamp(x) for x in SPLITS[split])
    m = (df["date"] >= a) & (df["date"] <= b - pd.Timedelta(days=HORIZON)) & ~df["censored"]
    return m.to_numpy(), a, b


def drive_metrics(df, score, th, split):
    m, a, b = window(df, split)
    d = df.loc[m, ["serial_number", "date", "fail_date"]].assign(s=score[m])
    al = d[d["s"] >= th].groupby("serial_number").agg(t=("date", "min"), f=("fail_date", "first"))
    lead = (al["f"] - al["t"]).dt.days
    n_alert = len(al)
    tp_any = int(((lead >= 1) & (lead <= HORIZON)).sum())
    tp14 = int(((lead >= LEAD) & (lead <= HORIZON)).sum())
    fails = df[(df["fail_date"] >= a + pd.Timedelta(days=LEAD)) & (df["fail_date"] <= b)].groupby("serial_number")["fail_date"].first()
    caught = 0
    for s, f in fails.items():
        if s in al.index:
            l = (f - al.loc[s, "t"]).days
            caught += int(LEAD <= l <= HORIZON)
    return {"alerts": n_alert, "precision": tp_any / n_alert if n_alert else None,
            "precision@14": tp14 / n_alert if n_alert else None, "failing_drives": int(len(fails)),
            "recall@14": caught / len(fails) if len(fails) else None, "caught@14": caught}


def pick_threshold(df, score, split="val"):
    """Threshold maximising drive-level F1 of precision@14 and recall@14 on the validation quarter."""
    m, _, _ = window(df, split)
    qs = np.unique(np.quantile(score[m], 1 - np.logspace(-5, -1.3, 40)))
    best, grid = None, []
    for th in qs:
        r = drive_metrics(df, score, th, split)
        p, rc = r["precision@14"] or 0, r["recall@14"] or 0
        f1 = 2 * p * rc / (p + rc) if p + rc else 0
        grid.append({"th": float(th), "f1": f1, **r})
        if best is None or f1 > best[0]:
            best = (f1, float(th))
    return best[1], grid


def calibration(y, p, bins=10):
    q = np.quantile(p, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(q, p, side="right") - 1, 0, bins - 1)
    return [{"mean_pred": float(p[idx == i].mean()), "observed": float(y[idx == i].mean()), "n": int((idx == i).sum())}
            for i in range(bins) if (idx == i).any()]


def run(raw: Path, results: Path, log=print):
    from lightgbm import LGBMClassifier

    t0 = time.time()
    df = load(sorted(raw.glob("*.csv.gz")))
    data_end = df["date"].max()
    df = add_labels(df, data_end)
    X = add_features(df)
    log(f"rows {len(df)}, drives {df['serial_number'].nunique()}, failures {int(df['fail_date'].notna().groupby(df['serial_number']).any().sum())}, {time.time()-t0:.0f}s")
    mtr, _, _ = window(df, "train")
    mva, _, _ = window(df, "val")
    mte, _, _ = window(df, "test")
    ytr, yva, yte = (df["y"].to_numpy()[m] for m in (mtr, mva, mte))
    ratio = float((ytr == 0).sum() / max(1, (ytr == 1).sum()))
    weights = {"1": 1.0, "10": 10.0, "sqrt": ratio ** 0.5, "balanced": ratio}
    grid, best = [], None
    for g in GRID:
        c = LGBMClassifier(**LGBM, n_estimators=g["n_estimators"], scale_pos_weight=weights[g["pos_weight"]]).fit(X[mtr], ytr)
        a = float(average_precision_score(yva, c.predict_proba(X[mva])[:, 1]))
        grid.append({**g, "val_pr_auc": a})
        log(f"  grid {g} val PR-AUC {a:.4f}")
        if best is None or a > best[0]:
            best = (a, g, c)
    _, g_best, clf = best
    pos_w = weights[g_best["pos_weight"]]
    p = clf.predict_proba(X)[:, 1]
    b = baseline_score(df)
    th_model, th_grid = pick_threshold(df, p)
    res = {"data": {"quarters": sorted(x.name for x in raw.glob('*.csv.gz')), "rows": int(len(df)),
                    "drives": int(df["serial_number"].nunique()),
                    "sample": "5% of drives by crc32(serial) % 1000 < 50",
                    "rows_per_split": {s: int(m.sum()) for s, m in (("train", mtr), ("val", mva), ("test", mte))},
                    "positives_per_split": {s: int(y.sum()) for s, y in (("train", ytr), ("val", yva), ("test", yte))}},
           "model": {"chosen": g_best, "grid_val": grid, "scale_pos_weight": pos_w,
                     "threshold": th_model, "features": FEATURES,
                     "importance": dict(zip(FEATURES, map(int, clf.feature_importances_)))},
           "row_level": {}, "drive_level": {}, "per_model": [], "threshold_grid_val": th_grid}
    for name, s in (("lightgbm", p), ("smart_threshold", b)):
        res["row_level"][name] = {sp: float(average_precision_score(y, s[m])) for sp, m, y in
                                  (("val", mva, yva), ("test", mte, yte))}
    res["row_level"]["prevalence"] = {"val": float(yva.mean()), "test": float(yte.mean())}
    res["drive_level"]["lightgbm"] = {sp: drive_metrics(df, p, th_model, sp) for sp in ("val", "test")}
    res["drive_level"]["smart_threshold"] = {sp: drive_metrics(df, b, 1.0, sp) for sp in ("val", "test")}
    # per drive model on test
    dte = df.loc[mte]
    top = dte.groupby("model")["serial_number"].nunique().sort_values(ascending=False)
    for mdl in top.index[:8]:
        mm = mte & (df["model"] == mdl).to_numpy()
        y = df["y"].to_numpy()[mm]
        row = {"model": mdl, "drives": int(top[mdl]), "positive_rows": int(y.sum())}
        if y.sum() >= 1 and (y == 0).any():
            row["pr_auc_lightgbm"] = float(average_precision_score(y, p[mm]))
            row["pr_auc_smart_threshold"] = float(average_precision_score(y, b[mm]))
            row["prevalence"] = float(y.mean())
        res["per_model"].append(row)
    res["calibration_test"] = calibration(yte, p[mte])
    # what the model misses: test failures with no critical SMART signal in their last 30 days
    _, a, bb = window(df, "test")
    fails = df[(df["fail_date"] >= a + pd.Timedelta(days=LEAD)) & (df["fail_date"] <= bb)]
    last30 = fails[(fails["days_to_fail"] >= 1) & (fails["days_to_fail"] <= HORIZON)]
    sig = last30.groupby("serial_number")[[f"smart_{i}_raw" for i in CRITICAL]].max().fillna(0).gt(0).any(axis=1)
    al = drive_metrics(df, p, th_model, "test")
    res["misses"] = {"test_failing_drives": int(sig.size), "with_critical_signal": int(sig.sum()),
                     "without_critical_signal": int((~sig).sum())}
    res["runtime_sec"] = round(time.time() - t0, 1)
    results.mkdir(parents=True, exist_ok=True)
    (results / "results.json").write_text(json.dumps(res, indent=1, default=float))
    log(json.dumps({k: res[k] for k in ("row_level", "drive_level")}, indent=1, default=float))
    return res, clf, df, X
