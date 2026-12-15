"""Test on another region: Marmara, without retraining anything.

The models were trained on Stockholm (ESSA) and their alarm thresholds were
set on the ESSA validation day. Here the same models and the SAME thresholds
are used on the Marmara recording (one session on one day: a limitation).
The attacks are added exactly as on the ESSA test day.

If the false alarm rate stays near the ESSA value, the detector carries over
to a new region; the relative features (no raw lat/lon) are meant for that.

Usage:
    python src/marmara.py
Output in results/marmara/: summary.csv, <detector>_cases.csv,
detection_vs_rate.png, essa_vs_marmara.csv, far_diagnosis.csv
"""
import json

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from attacks import SEED, build_test_cases
from common import PROCESSED, RESULTS
from compare import INK, axes_style, ordered, style_of
from evaluate import detect, summarize, to_blocks
from physics import SCORERS, residual
from train import score_cases
from train_cumres import INPUTS, load_model, load_scaler

OUT = RESULTS / "marmara"


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    seg = pd.read_parquet(PROCESSED / "marmara.parquet")
    cases = build_test_cases(seg, seed=SEED + 2)
    cases.to_parquet(PROCESSED / "marmara_cases.parquet", index=False)
    n = cases[cases.kind == "none"].flight.nunique()
    print(f"Marmara segments used: {n} of {seg.flight.nunique()}, rows: {len(cases)}")
    blocks, info = to_blocks(cases)

    # Thresholds from the ESSA validation day, as saved by the ESSA runs
    phys_thr = pd.read_csv(RESULTS / "physics" / "thresholds.csv", index_col=0).iloc[:, 0]
    cum_thr = json.load(open(RESULTS / "models_cumres" / "chosen.json"))

    summaries = []
    for name, fn in SCORERS.items():
        per_case = detect(fn(blocks), info, phys_thr[name])
        per_case.to_csv(OUT / f"{name}_cases.csv", index=False)
        summaries.append(summarize(per_case, name))
    mean, std = load_scaler()
    for name, thr in cum_thr.items():
        scores = score_cases(load_model(name), blocks, mean, std, INPUTS)
        per_case = detect(scores, info, thr)
        per_case.to_csv(OUT / f"{name}_cases.csv", index=False)
        summaries.append(summarize(per_case, name))
    res = pd.concat(summaries, ignore_index=True)
    res.to_csv(OUT / "summary.csv", index=False)

    # Side by side with the ESSA test day: FAR and simple-attack detection
    essa = pd.read_csv(RESULTS / "compare" / "summary.csv")
    both = pd.concat([essa.assign(region="ESSA 09-07"), res.assign(region="Marmara")])
    both = both[both.model.isin(res.model.unique())]
    rows = []
    for (model, region), g in both.groupby(["model", "region"]):
        row = {"model": model, "region": region, "FAR": g.far.iat[0]}
        for r in g[g.kind == "simple"].itertuples():
            row[f"simple {r.rate} m/s"] = r.detection_rate
        rows.append(row)
    table = pd.DataFrame(rows).set_index(["model", "region"])
    table.to_csv(OUT / "essa_vs_marmara.csv")

    plot(res)
    print((table * 100).round(1).to_string())
    diagnose()


def diagnose():
    """Why Marmara has more false alarms: residual in straight flight and in
    turns, clean cases of both regions."""
    rows = []
    for region, file in [("ESSA 09-07", "test_cases"), ("Marmara", "marmara_cases")]:
        c = pd.read_parquet(PROCESSED / f"{file}.parquet")
        b, _ = to_blocks(c[c.kind == "none"])
        r_e, r_n = residual(b)
        trk = np.radians(b["track"])
        cross = (r_e * np.cos(trk) - r_n * np.sin(trk))[:, 1:]
        turn = (np.diff(b["track"], axis=1) + 180) % 360 - 180   # deg per 10 s
        straight, turning = np.abs(turn) < 0.5, np.abs(turn) > 3
        rows.append({
            "region": region,
            "share_steps_turning_gt3deg": turning.mean(),
            "abs_cross_median_straight_m": np.median(np.abs(cross[straight])),
            "abs_cross_median_turning_m": np.median(np.abs(cross[turning])),
            "share_points_below_3000m": (b["alt"] < 3000).mean(),
            "median_speed_ms": np.median(b["speed"]),
        })
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "far_diagnosis.csv", index=False)
    print("\nwhy the false alarm rate differs (clean cases):")
    print(out.round(3).to_string(index=False))


def plot(res):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), sharey=True)
    for ax, kind in zip(axes, ["simple", "smart"]):
        for model, g in ordered(res[res.kind == kind]):
            label, color, marker, ls, lw = style_of(model)
            ax.plot(g.rate, g.detection_rate * 100, color=color, marker=marker, ls=ls,
                    lw=lw, ms=6, label=f"{label} (FAR {g.far.iat[0] * 100:.1f} %)")
        axes_style(ax)
        ax.set_title(f"{kind} attack", color=INK)
        ax.set_xlabel("drift rate (m/s)", color=INK)
        ax.set_ylim(-3, 103)
    axes[0].set_ylabel("flights detected within 15 min (%)", color=INK)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=8, frameon=False)
    fig.suptitle("Marmara (one recording day), models and thresholds from ESSA, "
                 "no retraining", color=INK, fontsize=10)
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    fig.savefig(OUT / "detection_vs_rate.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
