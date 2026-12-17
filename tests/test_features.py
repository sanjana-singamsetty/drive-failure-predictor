"""Leakage, labels and censoring on a tiny synthetic fleet."""
import numpy as np
import pandas as pd

from drive_failure.features import FEATURES, HORIZON, add_features, add_labels


def fleet(days=90, n=6, fail={"d0": 70, "d1": 20}, retire={"d2": 50}):
    rows = []
    start = pd.Timestamp("2026-01-01")
    for k in range(n):
        s = f"d{k}"
        last = min(days, retire.get(s, days), fail.get(s, days))
        for t in range(last + (1 if s in fail else 0)):
            if t >= days:
                break
            r = {"date": start + pd.Timedelta(days=t), "serial_number": s, "model": "M", "capacity_bytes": 4e12,
                 "failure": int(s in fail and t == fail[s])}
            for i in (5, 9, 187, 188, 193, 194, 197, 198, 199, 241):
                r[f"smart_{i}_raw"] = float(t if i == 9 else (t // 10 if s == "d0" and i == 5 else 0))
            rows.append(r)
    return pd.DataFrame(rows).sort_values(["serial_number", "date"]).reset_index(drop=True)


def test_features_use_only_the_past():
    df = fleet()
    X1 = add_features(df)
    cut = pd.Timestamp("2026-02-15")
    df2 = df.copy()
    future = df2["date"] > cut
    for c in [c for c in df2.columns if c.startswith("smart_")]:
        df2.loc[future, c] = 1e6
    X2 = add_features(df2)
    past = (df["date"] <= cut).to_numpy()
    np.testing.assert_array_equal(X1[past].to_numpy(), X2[past].to_numpy())
    assert list(X1.columns) == FEATURES


def test_labels_and_censoring():
    df = add_labels(fleet(), data_end=pd.Timestamp("2026-03-31"))
    d0 = df[df.serial_number == "d0"]
    fail = pd.Timestamp("2026-01-01") + pd.Timedelta(days=70)
    assert (d0["date"] < fail).all()  # failure-day row dropped
    pos = d0[d0.y == 1]
    assert len(pos) == HORIZON and pos["days_to_fail"].between(1, HORIZON).all()
    d2 = df[df.serial_number == "d2"]  # retired at day 50 without failing: last 30 days unknown
    assert d2[d2.censored]["date"].min() == pd.Timestamp("2026-01-01") + pd.Timedelta(days=50 - HORIZON)
    healthy = df[df.serial_number == "d3"]  # present until the end: last 30 days unknown
    assert healthy["censored"].sum() == HORIZON
