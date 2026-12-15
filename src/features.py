"""Model inputs: 30-point windows, in two versions.

"raw": six features per point (first model, kept as the comparison). None of
them is a raw position (design decision 2), so a model trained near Stockholm
can be used over Marmara:
    d_east, d_north   position change since the previous point, metres
    speed             reported ground speed, m/s
    sin_track, cos_track   reported direction; sin/cos so 359 and 1 deg are close
    d_alt             altitude change since the previous point, metres

"cumres": two features per point, the dead reckoning residual (physics.py)
added up from the start of the window:
    cum_along   along the flight direction, metres
    cum_cross   across it, positive = to the right, metres
The residuals are turned into these two directions using the track at the
LAST point of the window, so a window looks the same whichever way the
aircraft flies. A steady drift makes cum_cross grow in a straight line; in a
normal flight both stay close to zero. Raw features are not added here.

A window ending at point k uses points k-29..k. The first point of a track
has no previous point, so windows end at k >= 30.
"""
import numpy as np
import pandas as pd

from common import PROCESSED, RESULTS, step_en
from evaluate import WIN, to_blocks
from physics import residual

FEATURE_SETS = {
    "raw": ["d_east", "d_north", "speed", "sin_track", "cos_track", "d_alt"],
    "cumres": ["cum_along", "cum_cross"],
}
FEATURES = FEATURE_SETS["raw"]      # train.py (first model) uses this name
MAX_STEP_RESIDUAL = 1000   # metres; larger means a glitch the cleaning missed
MAX_STEP_CLIMB = 300       # metres of altitude change in 10 s; same idea
COLS = ["lat", "lon", "alt", "speed", "track"]


def window_index(ends):
    """(m, WIN) point indices of the windows ending at `ends`."""
    return np.asarray(ends)[:, None] + np.arange(-WIN + 1, 1)[None, :]


def raw_windows(b, ends):
    """(n, L) arrays per column -> (n, m, WIN, 6) raw feature windows."""
    d_e, d_n = step_en(b["lat"], b["lon"], b["alt"])
    d_alt = np.full_like(b["alt"], np.nan)
    d_alt[:, 1:] = np.diff(b["alt"], axis=1)
    trk = np.radians(b["track"])
    f = np.stack([d_e, d_n, b["speed"], np.sin(trk), np.cos(trk), d_alt], axis=-1)
    return f[:, window_index(ends)]


def cumres_windows(b, ends):
    """(n, L) arrays per column -> (n, m, WIN, 2) accumulated residuals."""
    r_e, r_n = residual(b)                         # (n, L), metres per step
    idx = window_index(ends)
    e, n = r_e[:, idx], r_n[:, idx]                # (n, m, WIN)
    trk = np.radians(b["track"][:, ends])[:, :, None]   # last point's track
    along = e * np.sin(trk) + n * np.cos(trk)
    cross = e * np.cos(trk) - n * np.sin(trk)
    return np.cumsum(np.stack([along, cross], axis=-1), axis=2)


WINDOW_FNS = {"raw": raw_windows, "cumres": cumres_windows}


def is_glitchy(b):
    """True if a segment has a glitch longer than one point that the
    cleaning missed: a step residual above 1 km or a climb above 300 m."""
    r_e, r_n = residual(b)
    climb = np.abs(np.diff(b["alt"][0]))
    return np.nanmax(np.hypot(r_e, r_n)) > MAX_STEP_RESIDUAL or climb.max() > MAX_STEP_CLIMB


def segment_windows(days, stride, drop_glitches, kind="raw"):
    """Windows from all clean segments of some days, ending at 30, 30+stride...

    drop_glitches: skip glitchy segments. Used for training only: validation
    and test keep them for the error analysis.
    """
    df = pd.concat([pd.read_parquet(PROCESSED / f"essa_{d}.parquet") for d in days])
    wins, dropped = [], 0
    for _, seg in df.groupby("flight", sort=True):
        b = {c: seg[c].to_numpy(float)[None, :] for c in COLS}
        if drop_glitches and is_glitchy(b):
            dropped += 1
            continue
        ends = np.arange(WIN, len(seg), stride)
        if len(ends):
            wins.append(WINDOW_FNS[kind](b, ends)[0])
    return np.concatenate(wins).astype(np.float32), dropped


def case_windows(b, kind="raw"):
    """For cases of 120 points: the 90 windows ending at 30..119.

    Returns (n, 90, WIN, F). Window j ends at point 30 + j.
    """
    length = b["lat"].shape[1]
    return WINDOW_FNS[kind](b, np.arange(WIN, length)).astype(np.float32)


def main():
    """Check of the new input on the validation day: the value of cum_cross
    at the end of the window, for clean flights and for attacks."""
    cases = pd.read_parquet(PROCESSED / "val_attack_cases.parquet")
    b, info = to_blocks(cases)
    w = case_windows(b, "cumres")                  # (n, 90, WIN, 2)
    last = w[:, -1, -1, :]                         # end of the last window
    rows = []
    for (kind, rate), g in info.groupby(["kind", "rate"]):
        v = last[g.index.to_numpy()]
        rows.append({"kind": kind, "rate": rate, "n": len(g),
                     "cum_along_median_m": np.median(v[:, 0]),
                     "cum_cross_median_m": np.median(v[:, 1]),
                     "cum_cross_p95_abs_m": np.quantile(np.abs(v[:, 1]), 0.95)})
    out = pd.DataFrame(rows)
    (RESULTS / "features").mkdir(parents=True, exist_ok=True)
    out.to_csv(RESULTS / "features" / "cumres_check.csv", index=False)
    print("accumulated residual at the end of the last window (09-06):")
    print(out.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
