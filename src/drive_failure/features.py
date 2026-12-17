"""Labels and past-only features per drive-day.

Label: y = 1 if the drive fails 1..HORIZON days after the row's date. Rows logged on the failure day
itself are dropped (the drive is already gone). Rows whose 30-day future is unknown are censored:
no failure and (last day of data, or the drive's last appearance) is less than HORIZON days ahead.

Features use only the drive's own rows up to and including the row's date (tested in tests/).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

HORIZON = 30
SMART = [5, 9, 187, 188, 193, 194, 197, 198, 199, 241]
CRITICAL = [5, 187, 188, 197, 198]  # Backblaze's five attributes that track failure
TREND = [5, 187, 188, 197, 198, 199]
FEATURES = (
    [f"s{i}" for i in SMART]
    + [f"s{i}_d7" for i in TREND]
    + [f"s{i}_d30" for i in TREND]
    + [f"s{i}_max30" for i in TREND]
    + ["n_critical_nonzero", "days_observed", "capacity_tb", "age_days"]
)


def load(paths) -> pd.DataFrame:
    df = pd.concat([pd.read_csv(p, dtype={"serial_number": str, "model": str}) for p in paths], ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    df = df.drop_duplicates(["serial_number", "date"]).sort_values(["serial_number", "date"], kind="stable")
    return df.reset_index(drop=True)


def add_labels(df: pd.DataFrame, data_end: pd.Timestamp) -> pd.DataFrame:
    g = df.groupby("serial_number", sort=False)
    fail_date = df["date"].where(df["failure"] == 1).groupby(df["serial_number"]).transform("min")
    last_seen = g["date"].transform("max")
    dtf = (fail_date - df["date"]).dt.days
    df = df.assign(fail_date=fail_date, days_to_fail=dtf)
    df["y"] = ((dtf >= 1) & (dtf <= HORIZON)).astype(np.int8)
    known_until = np.where(fail_date.notna(), np.datetime64("2262-01-01"), last_seen.values)
    # a drive that is still present at the end of data is known only up to data_end
    known_until = np.where(fail_date.isna() & (last_seen >= data_end), np.datetime64(data_end), known_until)
    horizon_known = (pd.to_datetime(known_until) - df["date"]).dt.days >= HORIZON
    df["censored"] = ~(horizon_known | (df["y"] == 1))
    drop = (dtf <= 0).fillna(False).to_numpy()  # failure-day rows, and rows after a failure (serial reused)
    df = df[~drop]
    return df.reset_index(drop=True)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Past-only features. Assumes rows sorted by (serial, date)."""
    out = pd.DataFrame(index=df.index)
    g = df.groupby("serial_number", sort=False)
    for i in SMART:
        out[f"s{i}"] = df[f"smart_{i}_raw"].astype("float32")
    for i in TREND:
        c = f"smart_{i}_raw"
        v = df[c].astype("float32")
        gi = v.groupby(df["serial_number"], sort=False)
        out[f"s{i}_d7"] = (v - gi.shift(7)).fillna(0).astype("float32")
        out[f"s{i}_d30"] = (v - gi.shift(30)).fillna(0).astype("float32")
        out[f"s{i}_max30"] = gi.rolling(30, min_periods=1).max().reset_index(level=0, drop=True).astype("float32")
    crit = df[[f"smart_{i}_raw" for i in CRITICAL]].fillna(0)
    out["n_critical_nonzero"] = (crit > 0).sum(axis=1).astype("float32")
    out["days_observed"] = g.cumcount().astype("float32")
    out["capacity_tb"] = (df["capacity_bytes"].clip(lower=0) / 1e12).astype("float32")
    out["age_days"] = (df["smart_9_raw"] / 24.0).astype("float32")
    return out[FEATURES].fillna(-1.0)


def baseline_score(df: pd.DataFrame) -> np.ndarray:
    """SMART-threshold rule as a score: number of critical attributes above zero, ties broken by
    log1p of their sum. The rule 'alert if score >= 1' is the classic Backblaze threshold."""
    crit = df[[f"smart_{i}_raw" for i in CRITICAL]].fillna(0).clip(lower=0)
    return (crit > 0).sum(axis=1).to_numpy(float) + np.log1p(crit.sum(axis=1).to_numpy(float)) / 100.0
