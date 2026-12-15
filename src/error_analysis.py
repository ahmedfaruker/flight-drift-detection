"""Error analysis on the ESSA test day (09-07), for the LSTM autoencoder on
the accumulated residual and the physics 5 min sum. Nothing is tuned here:
same models, same thresholds as in the results.

1. False alarms: every clean test case with an alarm. The 30-point window
   of the first alarm is put in one category by simple rules, checked in
   this order:
       glitch          a step residual > 1 km or a climb > 300 m in 10 s
       turn            the track changes > 3 deg in one 10 s step
       climb/descent   vertical rate above 10 m/s (about 2000 ft/min)
       speed change    ground speed changes > 30 m/s within the window
       other
   One figure per detector shows up to four of them: map, score with the
   threshold, track and altitude over time.
2. Missed attacks:
   - histogram of the highest score per case for clean, simple 1 m/s and
     simple 2 m/s: shows how far the slow drift overlaps with clean flights;
   - the missed simple 2 m/s cases, drawn one by one;
   - detection rate for flights that turn during the attack (end offset
     below 80 % of rate x time, results/attacks/offset_check.csv) against
     the others.

Usage:
    python src/error_analysis.py
Output in results/error_analysis/.
"""
import json

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from attacks import HISTORY
from common import PROCESSED, RESULTS, STEP_S
from compare import GRID, INK, MUTED
from evaluate import WIN, to_blocks
from physics import residual, score_sum
from train import score_cases
from train_cumres import INPUTS, load_model, load_scaler

OUT = RESULTS / "error_analysis"
LSTM = "cumres_lstm_h64_z8"
LABELS = {LSTM: "LSTM AE, accumulated residual", "physics_sum": "Physics, 5 min sum"}
CLEAN_C, ATTACK_C, ALARM_C = "#666666", "#f47230", "#ec4647"
RATE_C = {0: "#9c9c9c", 1: "#257de0", 2: "#f47230"}
MAX_SHOWN = 4


def load_scores():
    """Test cases, and score + threshold per detector."""
    cases = pd.read_parquet(PROCESSED / "test_cases.parquet")
    b, info = to_blocks(cases)
    mean, std = load_scaler()
    thr_lstm = json.load(open(RESULTS / "models_cumres" / "chosen.json"))[LSTM]
    thr_phys = pd.read_csv(RESULTS / "physics" / "thresholds.csv", index_col=0).iloc[:, 0]
    det = {
        LSTM: (score_cases(load_model(LSTM), b, mean, std, INPUTS), thr_lstm),
        "physics_sum": (score_sum(b), thr_phys["physics_sum"]),
    }
    return b, info, det


def first_alarm(scores, thr):
    """Index of the first alarm per case (points 30..119), -1 if none."""
    alarm = scores[:, WIN:] > thr
    return np.where(alarm.any(axis=1), alarm.argmax(axis=1) + WIN, -1)


def window_facts(b, i, k):
    """Numbers about the 30-point window of case i that ends at point k."""
    sl = slice(k - WIN + 1, k + 1)
    r_e, r_n = residual({c: v[i:i + 1] for c, v in b.items()})
    step = np.hypot(r_e, r_n)[0, sl]
    alt = b["alt"][i, sl]
    turn = (np.diff(b["track"][i, k - WIN:k + 1]) + 180) % 360 - 180
    return {"max_step_residual_m": np.nanmax(step),
            "max_climb_m_per_step": np.abs(np.diff(b["alt"][i, k - WIN:k + 1])).max(),
            "max_turn_deg_per_step": np.abs(turn).max(),
            "max_abs_vrate_ms": np.abs(b["vrate"][i, sl]).max(),
            "speed_change_ms": b["speed"][i, sl].max() - b["speed"][i, sl].min(),
            "median_alt_m": np.median(alt)}


def category(f):
    if f["max_step_residual_m"] > 1000 or f["max_climb_m_per_step"] > 300:
        return "glitch"
    if f["max_turn_deg_per_step"] > 3:
        return "turn"
    if f["max_abs_vrate_ms"] > 10:
        return "climb/descent"
    if f["speed_change_ms"] > 30:
        return "speed change"
    return "other"


def style(ax):
    ax.grid(True, color=GRID, lw=0.8)
    ax.tick_params(colors=MUTED, labelsize=7)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(GRID)


def draw_cases(b, rows, scores, thr, title, path, clean_b=None):
    """One row per case: map, score, track, altitude. Time in minutes from
    the case start; the attack (if any) starts at 5 min."""
    fig, axes = plt.subplots(len(rows), 4, figsize=(13, 2.6 * len(rows)), squeeze=False)
    minutes = np.arange(b["lat"].shape[1]) * STEP_S / 60
    for ax_row, (i, k, note) in zip(axes, rows):
        a_map, a_score, a_trk, a_alt = ax_row
        if clean_b is not None:   # attacked case: clean track for reference
            a_map.plot(clean_b["lon"][i], clean_b["lat"][i], color=CLEAN_C, lw=1, label="clean")
            a_map.plot(b["lon"][i], b["lat"][i], color=ATTACK_C, lw=1.5, label="attacked")
            a_map.legend(fontsize=6, frameon=False)
        else:
            a_map.plot(b["lon"][i], b["lat"][i], color=CLEAN_C, lw=1.5)
        if k >= 0:
            a_map.plot(b["lon"][i, k], b["lat"][i, k], "o", color=ALARM_C, ms=6)
        a_map.set_title(note, fontsize=7, color=INK, loc="left")
        a_score.plot(minutes, scores[i], color=INK, lw=1.2)
        a_score.axhline(thr, color=ALARM_C, lw=1, ls="--")
        a_score.text(minutes[-1], thr, " threshold", fontsize=6, color=ALARM_C, va="bottom", ha="right")
        a_score.set_title("score", fontsize=7, color=INK, loc="left")
        a_trk.plot(minutes, b["track"][i], color=INK, lw=1.2)
        a_trk.set_title("track (deg)", fontsize=7, color=INK, loc="left")
        a_alt.plot(minutes, b["alt"][i], color=INK, lw=1.2)
        a_alt.set_title("altitude (m)", fontsize=7, color=INK, loc="left")
        for ax in ax_row:
            style(ax)
        for ax in ax_row[1:]:
            if clean_b is not None:
                ax.axvline(HISTORY * STEP_S / 60, color=MUTED, lw=0.8, ls=":")
            if k >= 0:
                ax.axvline(minutes[k], color=ALARM_C, lw=0.8)
            ax.set_xlabel("minutes", fontsize=7, color=MUTED)
    fig.suptitle(title, color=INK, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def false_alarms(b, info, det):
    clean = info.index[info.kind == "none"].to_numpy()
    rows, summary = [], []
    for name, (scores, thr) in det.items():
        first = first_alarm(scores, thr)
        shown = []
        for i in clean[first[clean] >= 0]:
            f = window_facts(b, i, first[i])
            cat = category(f)
            rows.append({"detector": name, "flight": info.flight[i],
                         "first_alarm_min": first[i] * STEP_S / 60, "category": cat, **f})
            if len(shown) < MAX_SHOWN:
                shown.append((i, first[i], f"{info.flight[i]}: {cat}"))
        if shown:
            draw_cases(b, shown, scores, thr,
                       f"False alarms on clean test flights, {LABELS[name]} (first {len(shown)})",
                       OUT / f"false_alarms_{name}.png")
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "false_alarms.csv", index=False)
    counts = out.groupby(["detector", "category"]).size().unstack(fill_value=0)
    counts["total"] = counts.sum(axis=1)
    counts["clean_cases"] = len(clean)
    counts.to_csv(OUT / "false_alarm_categories.csv")
    print("false alarms on clean test cases, by category:")
    print(counts.to_string())


def histogram(info, det):
    """Highest score per case: clean against slow simple drift."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, (name, (scores, thr)) in zip(axes, det.items()):
        top = np.nanmax(scores[:, WIN:], axis=1)
        groups = [(0, info.kind == "none", "clean")]
        groups += [(r, (info.kind == "simple") & (info.rate == r), f"simple {r} m/s") for r in (1, 2)]
        bins = np.geomspace(top.min(), top.max(), 40)
        for rate, mask, label in groups:
            v = top[mask.to_numpy()]
            share = (v > thr).mean() * 100
            ax.hist(v, bins=bins, color=RATE_C[rate], alpha=0.55,
                    label=f"{label}: {share:.1f} % above threshold")
        ax.axvline(thr, color=ALARM_C, lw=1.2, ls="--")
        ax.set_xscale("log")
        ax.set_xlabel("highest score in the case (log scale)", color=INK)
        ax.set_ylabel("test cases", color=INK)
        ax.set_title(LABELS[name], color=INK, fontsize=10)
        ax.legend(fontsize=7, frameon=False)
        style(ax)
    fig.suptitle("Why 1 m/s is missed: its scores overlap with clean flights "
                 "(test day 09-07, dashed = threshold)", color=INK, fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "score_histogram.png", dpi=140)
    plt.close(fig)


def missed(b, info, det):
    clean_idx = info[info.kind == "none"].reset_index().set_index("flight")["index"]
    clean_b = {c: v[clean_idx.loc[info.flight].to_numpy()] for c, v in b.items()}
    offsets = pd.read_csv(RESULTS / "attacks" / "offset_check.csv")
    rows = []
    for name, (scores, thr) in det.items():
        first = first_alarm(scores, thr)
        hit = pd.Series(first >= 0, index=info.index)

        # Missed simple 2 m/s cases, drawn
        miss = info.index[(info.kind == "simple") & (info.rate == 2) & ~hit].to_numpy()
        if len(miss):
            shown = []
            for i in miss[:MAX_SHOWN]:
                f = window_facts(b, i, b["lat"].shape[1] - 1)
                shown.append((i, -1, f"{info.flight[i]}: max turn "
                                     f"{f['max_turn_deg_per_step']:.1f} deg/step"))
            draw_cases(b, shown, scores, thr,
                       f"Missed simple 2 m/s attacks, {LABELS[name]} ({len(miss)} of "
                       f"{((info.kind == 'simple') & (info.rate == 2)).sum()})",
                       OUT / f"missed_2ms_{name}.png", clean_b=clean_b)

        # Turning flights (drift turns with the aircraft) against the others
        att = info[info.kind == "simple"].assign(detected=hit)
        att = att.merge(offsets[offsets.kind == "simple"][["flight", "rate", "ratio"]],
                        on=["flight", "rate"])
        att["turning"] = att.ratio < 0.8
        for (rate, turning), g in att.groupby(["rate", "turning"]):
            rows.append({"detector": name, "rate": rate,
                         "flights": "turning (offset < 80 %)" if turning else "other",
                         "n": len(g), "detection_rate": g.detected.mean()})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "turning_vs_other.csv", index=False)
    print("\nsimple attack detection, flights that turn during the attack vs others:")
    print(out.pivot_table(index=["detector", "rate"], columns="flights",
                          values="detection_rate").round(3).to_string())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    b, info, det = load_scores()
    false_alarms(b, info, det)
    histogram(info, det)
    missed(b, info, det)


if __name__ == "__main__":
    main()
