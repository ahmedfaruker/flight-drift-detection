"""Clean the ESSA and Marmara tracks and resample both to a 10 s grid.

Both sources are first mapped to the same columns and SI units:
    flight, t (unix seconds), lat, lon, alt (m), speed (m/s), track (deg),
    vrate (m/s)
Then the same cleaning runs on both. Output, in data/processed/:
    essa_YYYYMMDD.parquet   one file per ESSA day
    marmara.parquet         all recorded Marmara data
Each file has a `flight` column (one segment) and a `base` column (the whole
flight the segment comes from).
How many rows each step removed is saved to results/preprocess/summary.csv,
with a quick track map per dataset next to it.

Usage:
    python src/preprocess.py
"""
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import (PROCESSED, RAW_ESSA, RAW_MARMARA, RESULTS, STEP_S,
                    TEST_DAYS, TRAIN_DAYS, VAL_DAYS, step_en)

FT = 0.3048           # feet -> metres
KT = 0.514444         # knots -> m/s
FPM = 0.3048 / 60     # feet per minute -> m/s

MAX_GAP_S = 60        # a longer gap without a position splits a flight
MIN_POINTS = 30       # drop segments shorter than 5 min (30 x 10 s)
ALT_RANGE = (-500, 15_000)   # metres
MAX_SPEED = 350       # m/s (about 680 kt), above any airliner
MAX_JUMP = 400        # m/s implied by two positions: a position glitch
ALT_MEDIAN_POINTS = 5     # rolling median over about 50 s
MAX_ALT_OFF = 300         # metres from that median: an altitude glitch
COLS = ["lat", "lon", "alt", "speed", "track", "vrate"]


def load_essa(day):
    """One ESSA day, mapped to the common columns and SI units."""
    df = pd.read_feather(RAW_ESSA / f"ESSA_{day}.feather")
    epoch = pd.Timestamp(0, tz="UTC")
    # A flight is icao24 + callsign + firstseen: the same aircraft can fly the
    # same callsign twice a day
    first = ((df.firstseen - epoch).dt.total_seconds()).astype("int64").astype(str)
    return pd.DataFrame({
        "flight": df.icao24 + "_" + df.callsign.str.strip() + "_" + first,
        # last_position is when the position was measured, timestamp is only
        # when the row was written, so we use last_position. It is floored to
        # whole seconds because the Marmara API only gives whole seconds:
        # both sets must have the same timing noise.
        "t": np.floor((df.last_position - epoch).dt.total_seconds()),
        "lat": df.latitude, "lon": df.longitude,
        "alt": df.altitude * FT,
        "speed": df.groundspeed * KT,
        "track": df.track,
        "vrate": df.vertical_rate * FPM,
        "onground": df.onground,
    })


def load_marmara():
    """All Marmara CSVs, already in SI units (OpenSky API)."""
    files = sorted(RAW_MARMARA.glob("marmara_*.csv"))
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    return pd.DataFrame({
        # callsign is missing in some rows, so the aircraft id alone is used;
        # separate flights are split later by the time gap between them
        "flight": df.icao24,
        "t": df.time_position.astype(float),
        "lat": df.lat, "lon": df.lon,
        "alt": df.baro_altitude,
        "speed": df.velocity,
        "track": df.true_track,
        "vrate": df.vertical_rate,
        "onground": df.on_ground.astype(bool),
    })


def clean(df, log):
    """Remove bad rows. Appends the row count after each step to log."""
    log["raw"] = len(df)

    df = df[~df.onground].drop(columns="onground")
    log["airborne"] = len(df)

    df = df.dropna(subset=["t"] + COLS)
    log["no_missing"] = len(df)

    ok = df.alt.between(*ALT_RANGE) & df.speed.between(0, MAX_SPEED)
    df = df[ok]
    log["in_range"] = len(df)

    # A position that was not updated is repeated with the same time: keep one
    df = df.sort_values(["flight", "t"]).drop_duplicates(["flight", "t"])
    log["new_position"] = len(df)

    # Keep one position per 10 s, as the Marmara recorder sees it. ESSA has one
    # per second; without this its interpolated tracks would be much smoother
    # than Marmara's, and Marmara false alarms would come from the recording,
    # not from the region.
    df = df.assign(bucket=(df.t // STEP_S).astype("int64"))
    df = df.drop_duplicates(["flight", "bucket"]).drop(columns="bucket")
    log["thinned_10s"] = len(df)

    # Altitude glitch: ESSA has single points with a wildly wrong altitude
    # (e.g. 11887 -> 1768 -> 11887 m within 20 s, while the vertical rate says
    # level flight). Compare each altitude with the median of the 5 points
    # around it (about 50 s); a real climb moves far less than 300 m from it.
    med = df.groupby("flight").alt.transform(
        lambda a: a.rolling(ALT_MEDIAN_POINTS, center=True, min_periods=1).median())
    df = df[(df.alt - med).abs() <= MAX_ALT_OFF]
    log["no_alt_glitch"] = len(df)

    # Position glitch: the jump from the previous point needs > MAX_JUMP m/s.
    # This also drops the good point right after a glitch, which is harmless
    # because the resampling fills it in.
    same = df.flight.eq(df.flight.shift())
    d_e, d_n = step_en(df.lat.to_numpy(), df.lon.to_numpy(), df.alt.to_numpy())
    dt = np.maximum(df.t.diff().to_numpy(), 1.0)
    jump = np.hypot(d_e, d_n) / dt
    df = df[~(same.to_numpy() & (jump > MAX_JUMP))]
    log["no_jump"] = len(df)
    return df


def resample(df, log):
    """Split flights at long gaps and interpolate each part onto a 10 s grid."""
    new_seg = ~df.flight.eq(df.flight.shift()) | (df.t.diff() > MAX_GAP_S)
    df = df.assign(seg=new_seg.cumsum())

    parts = []
    for _, g in df.groupby("seg", sort=False):
        t = g.t.to_numpy()
        grid = np.arange(np.ceil(t[0] / STEP_S) * STEP_S, t[-1] + 1e-9, STEP_S)
        if len(grid) < MIN_POINTS:
            continue
        out = {"flight": f"{g.flight.iat[0]}_{g.seg.iat[0]}",
               "base": g.flight.iat[0], "t": grid}
        for c in ["lat", "lon", "alt", "speed", "vrate"]:
            out[c] = np.interp(grid, t, g[c].to_numpy())
        # Track is an angle: interpolating 359 and 1 directly would give 180,
        # so interpolate sin and cos and turn them back into an angle
        rad = np.radians(g.track.to_numpy())
        s, c = np.interp(grid, t, np.sin(rad)), np.interp(grid, t, np.cos(rad))
        out["track"] = np.degrees(np.arctan2(s, c)) % 360
        parts.append(pd.DataFrame(out))

    if not parts:
        return None
    res = pd.concat(parts, ignore_index=True)
    log["segments"] = res.flight.nunique()
    log["grid_points"] = len(res)
    log["hours"] = round(len(res) * STEP_S / 3600, 1)
    return res


def plot_tracks(df, name, n=150):
    """Quick map of some segments, to check the result by eye."""
    fig, ax = plt.subplots(figsize=(7, 6))
    for _, g in list(df.groupby("flight"))[:n]:
        ax.plot(g.lon, g.lat, lw=0.5)
    ax.set_xlabel("longitude")
    ax.set_ylabel("latitude")
    ax.set_title(f"{name}: {min(n, df.flight.nunique())} track segments after cleaning")
    fig.tight_layout()
    fig.savefig(RESULTS / "preprocess" / f"tracks_{name}.png", dpi=120)
    plt.close(fig)


def save(df, name, log):
    df.to_parquet(PROCESSED / f"{name}.parquet", index=False)
    plot_tracks(df, name)
    print(log, flush=True)


def main():
    PROCESSED.mkdir(parents=True, exist_ok=True)
    (RESULTS / "preprocess").mkdir(parents=True, exist_ok=True)

    split_of = {d: "train" for d in TRAIN_DAYS}
    split_of.update({d: "val" for d in VAL_DAYS})
    split_of.update({d: "test" for d in TEST_DAYS})

    logs = []
    first_split = {}   # whole flight id -> split of the first day it was seen
    for day in sorted(split_of):   # date order
        if not (RAW_ESSA / f"ESSA_{day}.feather").exists():
            print("missing, skipped:", day)
            continue
        log = {"dataset": f"essa_{day}"}
        df = resample(clean(load_essa(day), log), log)
        # Segment numbers restart every day: add the day to keep ids unique
        df["flight"] = day + "_" + df.flight

        # A flight over midnight is in two daily files. If the earlier day is
        # in another split, drop it here, so no flight is in two splits.
        split = split_of[day]
        seen_in = df.base.map(first_split)
        shared = seen_in.notna() & (seen_in != split)
        log["shared_segments_dropped"] = df[shared].flight.nunique()
        df = df[~shared]
        for b in df.base.unique():
            first_split.setdefault(b, split)
        log["segments"] = df.flight.nunique()
        log["grid_points"] = len(df)
        log["hours"] = round(len(df) * STEP_S / 3600, 1)
        save(df, f"essa_{day}", log)
        logs.append(log)

    if any(RAW_MARMARA.glob("marmara_*.csv")):
        log = {"dataset": "marmara"}
        df = resample(clean(load_marmara(), log), log)
        if df is None:
            print(f"marmara: no segment of {MIN_POINTS} points yet, skipped")
        else:
            save(df, "marmara", log)
        logs.append(log)

    pd.DataFrame(logs).to_csv(RESULTS / "preprocess" / "summary.csv", index=False)


if __name__ == "__main__":
    main()
