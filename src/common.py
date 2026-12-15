"""Shared paths, the day split and small geometry helpers."""
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW_ESSA = ROOT / "data" / "essa"
RAW_MARMARA = ROOT / "data" / "marmara"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"

# Split by day, so one flight never lands in two splits.
# Stage 1 (5 days). Stage 2 days are listed in CLAUDE.md > Data.
TRAIN_DAYS = ["20210901", "20210902", "20210903"]
VAL_DAYS = ["20210906"]
TEST_DAYS = ["20210907"]

STEP_S = 10   # common time step in seconds (Marmara polling period)

# WGS84 ellipsoid. A plain 6371 km sphere is about 0.3 % too short north-south
# at 59 N, which shows up as a fake along-track speed error of ~0.6 m/s: as
# large as our slowest drift.
WGS84_A = 6_378_137.0            # equator radius, metres
WGS84_E2 = 6.69437999014e-3      # first eccentricity squared


def radii(lat_deg, alt_m):
    """Metres per radian north-south and east-west at a latitude and altitude.

    north: meridian radius M + altitude
    east:  (prime vertical radius N + altitude) * cos(latitude)
    """
    s2 = np.sin(np.radians(lat_deg)) ** 2
    w = np.sqrt(1 - WGS84_E2 * s2)
    m = WGS84_A * (1 - WGS84_E2) / w ** 3
    n = WGS84_A / w
    return m + alt_m, (n + alt_m) * np.cos(np.radians(lat_deg))


def step_en(lat, lon, alt):
    """East and north movement in metres between consecutive points.

    The radii are taken at the midpoint of each step. The first value is NaN.
    Works on one track (1-D) or many tracks of equal length (2-D, one per row).
    """
    lat, lon, alt = (np.asarray(x, dtype=float) for x in (lat, lon, alt))
    r_n, r_e = radii((lat[..., 1:] + lat[..., :-1]) / 2,
                     (alt[..., 1:] + alt[..., :-1]) / 2)
    d_east = np.radians(np.diff(lon, axis=-1)) * r_e
    d_north = np.radians(np.diff(lat, axis=-1)) * r_n
    pad = np.full(lat.shape[:-1] + (1,), np.nan)
    return (np.concatenate([pad, d_east], axis=-1),
            np.concatenate([pad, d_north], axis=-1))


def integrate_en(lat0, lon0, alt, d_east, d_north):
    """Inverse of step_en: build lat/lon from a start point and metre steps.

    Goes step by step, so each step uses the radii at its own (new) latitude.
    The midpoint latitude is not known before the step is made, so it is
    solved by repeating the step three times (error far below 1 mm).
    d_east[0] and d_north[0] are ignored.
    """
    n = len(alt)
    lat, lon = np.empty(n), np.empty(n)
    lat[0], lon[0] = lat0, lon0
    for k in range(1, n):
        h = (alt[k - 1] + alt[k]) / 2
        guess = lat[k - 1]
        for _ in range(3):
            r_n, r_e = radii((lat[k - 1] + guess) / 2, h)
            guess = lat[k - 1] + math.degrees(d_north[k] / r_n)
        lat[k] = guess
        lon[k] = lon[k - 1] + math.degrees(d_east[k] / r_e)
    return lat, lon
