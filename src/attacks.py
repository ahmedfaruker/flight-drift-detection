"""Inject gradual lateral position drift into clean tracks.

Two attack types, as in CLAUDE.md:
    simple  only lat/lon drift, speed and track stay as they were
    smart   the drift velocity is also added to the reported velocity, so
            speed and track agree with the drifted position

The drift velocity points to the right of the flight path (track + 90 deg) and
has size `rate` m/s from the start index on. Positions are changed step by
step in metres: each 10 s step gets the mean drift velocity of its two ends
times 10 s added, and lat/lon are rebuilt from those steps on the WGS84
ellipsoid. That keeps the smart attack physically consistent: position change
= mean reported velocity x 10 s, exactly as in the clean flight.

Usage (builds the attacked test set and check files):
    python src/attacks.py
"""
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import (PROCESSED, RESULTS, STEP_S, TEST_DAYS, VAL_DAYS,
                    integrate_en, step_en)

RATES = [1, 2, 5, 10, 20, 50]   # drift speed in m/s
KINDS = ["simple", "smart"]
HISTORY = 30   # clean steps before the attack (5 min, one model window)
HORIZON = 90   # attacked steps kept after the start (15 min)
SEED = 0


def inject(seg, start, rate, kind):
    """Return a copy of one segment with drift from index `start` on."""
    seg = seg.copy()
    on = np.arange(len(seg)) >= start
    lat, lon, alt = seg.lat.to_numpy(), seg.lon.to_numpy(), seg.alt.to_numpy()

    # Drift velocity in m/s, to the right of the clean flight path
    side = np.radians(seg.track.to_numpy() + 90)
    drift_e = rate * np.sin(side) * on
    drift_n = rate * np.cos(side) * on

    # Clean steps in metres, plus the mean drift velocity of the step x 10 s
    d_e, d_n = step_en(lat, lon, alt)
    d_e[1:] += (drift_e[:-1] + drift_e[1:]) / 2 * STEP_S
    d_n[1:] += (drift_n[:-1] + drift_n[1:]) / 2 * STEP_S
    seg["lat"], seg["lon"] = integrate_en(lat[0], lon[0], alt, d_e, d_n)

    if kind == "smart":
        # Reported velocity = true velocity + drift velocity
        trk = np.radians(seg.track.to_numpy())
        v_e = seg.speed.to_numpy() * np.sin(trk) + drift_e
        v_n = seg.speed.to_numpy() * np.cos(trk) + drift_n
        seg["speed"] = np.hypot(v_e, v_n)
        seg["track"] = np.degrees(np.arctan2(v_e, v_n)) % 360

    seg["attacked"] = on.astype(np.int8)
    return seg


def build_test_cases(df, seed=SEED):
    """Clean and attacked copies of every long enough test segment.

    Every segment gets one random attack start; the same start is used for
    all kinds and rates, so the cases differ only in the attack. The clean
    copy (kind "none", rate 0) covers the same time span.
    """
    rng = np.random.default_rng(seed)
    out = []
    for flight, seg in df.groupby("flight", sort=True):
        if len(seg) < HISTORY + HORIZON:
            continue
        start = int(rng.integers(HISTORY, len(seg) - HORIZON + 1))
        seg = seg.iloc[start - HISTORY:start + HORIZON].reset_index(drop=True)
        clean = seg.assign(attacked=np.int8(0))
        out.append(clean.assign(kind="none", rate=0))
        for kind in KINDS:
            for rate in RATES:
                out.append(inject(seg, HISTORY, rate, kind).assign(kind=kind, rate=rate))
    return pd.concat(out, ignore_index=True)


def check(cases):
    """End offset of every attacked case, compared to rate x attack time.

    The offset is below rate x time when the aircraft turns, because the
    drift direction turns with it. Returns one row per case.
    """
    last = cases.groupby(["kind", "rate", "flight"]).tail(1)
    clean = last[last.kind == "none"].set_index("flight")
    rows = []
    for _, r in last[last.kind != "none"].iterrows():
        c = clean.loc[r.flight]
        d_e, d_n = step_en([c.lat, r.lat], [c.lon, r.lon], [c.alt, r.alt])
        expected = r.rate * STEP_S * (HORIZON - 0.5)   # first step is half
        rows.append({"kind": r.kind, "rate": r.rate, "flight": r.flight,
                     "offset_m": np.hypot(d_e[1], d_n[1]), "expected_m": expected})
    out = pd.DataFrame(rows)
    out["ratio"] = out.offset_m / out.expected_m
    return out


def plot_example(cases, path):
    flight = cases.flight.iat[0]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharex=True, sharey=True)
    for ax, kind in zip(axes, KINDS):
        g = cases[(cases.flight == flight) & (cases.kind == "none")]
        ax.plot(g.lon, g.lat, "k-", lw=2, label="clean")
        for rate in [5, 20, 50]:
            g = cases[(cases.flight == flight) & (cases.kind == kind) & (cases.rate == rate)]
            ax.plot(g.lon, g.lat, lw=1, label=f"{rate} m/s")
        ax.set_title(f"{kind} attack, start after {HISTORY * STEP_S} s")
        ax.set_xlabel("longitude")
        ax.legend()
    axes[0].set_ylabel("latitude")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    out_dir = RESULTS / "attacks"
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.concat([pd.read_parquet(PROCESSED / f"essa_{d}.parquet") for d in TEST_DAYS])
    cases = build_test_cases(df)
    cases.to_parquet(PROCESSED / "test_cases.parquet", index=False)

    n = cases[cases.kind == "none"].flight.nunique()
    print(f"test segments used: {n} of {df.flight.nunique()}, rows: {len(cases)}")
    chk = check(cases)
    chk.to_csv(out_dir / "offset_check.csv", index=False)
    summary = chk.groupby(["kind", "rate"]).ratio.agg(
        median="median", min="min", below_80pct=lambda r: int((r < 0.8).sum()))
    print("end offset / (rate x attack time):")
    print(summary.round(3).to_string())
    plot_example(cases, out_dir / "example.png")

    # The same attacks on the validation day, used only to choose a model
    # setting (never the test day). Another seed, so other start points.
    val = pd.concat([pd.read_parquet(PROCESSED / f"essa_{d}.parquet") for d in VAL_DAYS])
    val_cases = build_test_cases(val, seed=SEED + 1)
    val_cases.to_parquet(PROCESSED / "val_attack_cases.parquet", index=False)
    n = val_cases[val_cases.kind == "none"].flight.nunique()
    print(f"validation segments used: {n} of {val.flight.nunique()}, rows: {len(val_cases)}")


if __name__ == "__main__":
    main()
