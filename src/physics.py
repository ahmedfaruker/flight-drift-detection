"""Dead reckoning baseline: no learning, only physics.

Dead reckoning predicts the next position from the last one and the reported
velocity. Over one 10 s step the aircraft should move by the mean of the two
reported velocities times 10 s. The residual is what is left over:

    r_k = (position_k - position_k-1) - (v_k-1 + v_k) / 2 * 10 s   (east, north)

Two scores, both for the 30-point window ending at k:
    step  |r_k|                       the last step only
    sum   |r_k-29 + ... + r_k|        5 min of residuals added as vectors

The sum works like predicting 5 minutes ahead: random noise partly cancels,
a steady drift keeps adding up.

Usage (scores the test cases and saves the results):
    python src/physics.py
"""
import numpy as np
import pandas as pd

from common import PROCESSED, RESULTS, STEP_S, step_en
from evaluate import WIN, detect, summarize, threshold, to_blocks, val_cases


def residual(b):
    """Dead reckoning residual vector (east, north) in metres per point."""
    d_e, d_n = step_en(b["lat"], b["lon"], b["alt"])
    trk = np.radians(b["track"])
    v_e, v_n = b["speed"] * np.sin(trk), b["speed"] * np.cos(trk)
    pred_e = np.full_like(v_e, np.nan)
    pred_n = np.full_like(v_n, np.nan)
    pred_e[:, 1:] = (v_e[:, :-1] + v_e[:, 1:]) / 2 * STEP_S
    pred_n[:, 1:] = (v_n[:, :-1] + v_n[:, 1:]) / 2 * STEP_S
    return d_e - pred_e, d_n - pred_n


def score_step(b):
    r_e, r_n = residual(b)
    s = np.hypot(r_e, r_n)
    s[:, :WIN] = np.nan     # same scored points as the other models
    return s


def score_sum(b):
    r_e, r_n = residual(b)
    # Running sum over the last WIN residuals (points k-29..k)
    c_e = np.nancumsum(r_e, axis=1)
    c_n = np.nancumsum(r_n, axis=1)
    s = np.full_like(c_e, np.nan)
    s[:, WIN:] = np.hypot(c_e[:, WIN:] - c_e[:, :-WIN], c_n[:, WIN:] - c_n[:, :-WIN])
    return s


SCORERS = {"physics_step": score_step, "physics_sum": score_sum}


def main():
    out_dir = RESULTS / "physics"
    out_dir.mkdir(parents=True, exist_ok=True)
    val_b, _ = to_blocks(val_cases())
    test_b, test_info = to_blocks(pd.read_parquet(PROCESSED / "test_cases.parquet"))

    summaries, thresholds = [], {}
    for name, fn in SCORERS.items():
        thr = threshold(fn(val_b))
        thresholds[name] = thr
        per_case = detect(fn(test_b), test_info, thr)
        per_case.to_csv(out_dir / f"{name}_cases.csv", index=False)
        summaries.append(summarize(per_case, name))
    res = pd.concat(summaries, ignore_index=True)
    res.to_csv(out_dir / "summary.csv", index=False)
    pd.Series(thresholds, name="threshold_m").to_csv(out_dir / "thresholds.csv")
    print("thresholds (m):", {k: round(v, 1) for k, v in thresholds.items()})
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
