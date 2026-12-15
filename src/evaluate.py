"""Shared evaluation rules, used the same way for every model.

A "case" is 120 points of one flight: 30 clean points (5 min) and then 90
points (15 min) in which the attack runs (or nothing, for clean cases).
A model gives one score per point k, computed from the 30-point window that
ends at k. Scores exist for k = 30..119, so every scored window of an attacked
case contains at least one attacked step.

Threshold: taken on the validation day only. Its clean flights are cut into
120-point pieces of the same shape, and the threshold is set so that 5 % of
these pieces raise an alarm somewhere (FAR = false alarm rate per 15 min).
"""
import numpy as np
import pandas as pd

from attacks import HISTORY, HORIZON
from common import PROCESSED, STEP_S, VAL_DAYS

CASE_LEN = HISTORY + HORIZON   # 120 points
WIN = 30                       # model window, 5 min
FAR = 0.05                     # target false alarm rate per 15 min piece
COLS = ["lat", "lon", "alt", "speed", "track", "vrate"]


def to_blocks(cases):
    """Turn a long table of cases into arrays of shape (n_cases, 120).

    Cases must be stored as consecutive blocks of 120 rows (as attacks.py and
    val_cases write them). Returns the arrays and one row of info per case.
    """
    n = len(cases) // CASE_LEN
    assert n * CASE_LEN == len(cases)
    blocks = {c: cases[c].to_numpy(float).reshape(n, CASE_LEN) for c in COLS}
    info = cases.iloc[::CASE_LEN][["flight", "kind", "rate"]].reset_index(drop=True)
    return blocks, info


def val_cases():
    """Clean validation flights cut into non-overlapping 120-point pieces."""
    df = pd.concat([pd.read_parquet(PROCESSED / f"essa_{d}.parquet") for d in VAL_DAYS])
    parts = []
    for flight, seg in df.groupby("flight", sort=True):
        for i in range(len(seg) // CASE_LEN):
            piece = seg.iloc[i * CASE_LEN:(i + 1) * CASE_LEN]
            parts.append(piece.assign(flight=f"{flight}_{i}", kind="none", rate=0))
    return pd.concat(parts, ignore_index=True)


def threshold(val_scores, far=FAR):
    """Score above which `far` of the clean validation pieces would alarm."""
    piece_max = np.nanmax(val_scores[:, WIN:], axis=1)
    return float(np.quantile(piece_max, 1 - far))


def detect(scores, info, thr):
    """Per case: alarm or not, and delay of the first alarm in seconds."""
    alarm = scores[:, WIN:] > thr          # points 30..119, attack starts at 30
    hit = alarm.any(axis=1)
    first = np.where(hit, alarm.argmax(axis=1), -1)
    out = info.copy()
    out["detected"] = hit
    out["delay_s"] = np.where(hit, (first + WIN - HISTORY) * STEP_S, np.nan)
    return out


def summarize(per_case, model):
    """Detection rate, F1 and median delay per attack kind and rate.

    F1 per (kind, rate): attacked cases are positives, the clean copies of
    the same flights are negatives. FAR is the share of clean cases with an
    alarm, the same for every row.
    """
    clean = per_case[per_case.kind == "none"]
    fp = int(clean.detected.sum())
    rows = []
    for (kind, rate), g in per_case[per_case.kind != "none"].groupby(["kind", "rate"]):
        tp = int(g.detected.sum())
        fn = len(g) - tp
        rows.append({"model": model, "kind": kind, "rate": rate,
                     "n": len(g), "detection_rate": tp / len(g),
                     "far": fp / len(clean),
                     "f1": 2 * tp / (2 * tp + fp + fn),
                     "median_delay_s": g.delay_s.median()})
    return pd.DataFrame(rows)
