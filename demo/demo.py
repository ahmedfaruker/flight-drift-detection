"""Live demo: drift one flight and watch the detectors raise the alarm.

Pick a recorded flight, choose a drift rate and an attack type, press Play.
The aircraft moves on the map, the spoofed track slowly leaves the true one,
and both scores are computed live by the same code as in the experiments:

    LSTM autoencoder   accumulated residual input (train_cumres.py)
    physics            dead reckoning residual summed over 5 min (physics.py)

The alarm goes off when a score crosses its threshold. The thresholds are the
ones set on the validation day 09-06; nothing is tuned here.

The demo needs no internet. It reads:
    data/processed/test_cases.parquet      (python src/attacks.py)
    data/processed/marmara_cases.parquet   (python src/marmara.py, optional)
    checkpoints/<chosen LSTM>.pt           (python src/train_cumres.py select)
    results/models_cumres/, results/physics/thresholds.csv

Usage, from the project folder:
    python demo/demo.py
    python demo/demo.py --data marmara --flight 5 --rate 2 --kind simple
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

# The src modules switch matplotlib to the file-only "Agg" backend when they
# are imported. Remember the screen backend first and switch back after.
SCREEN_BACKEND = matplotlib.get_backend()
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.widgets import Button, RadioButtons, Slider

from attacks import HISTORY, inject
from common import PROCESSED, RESULTS, STEP_S, step_en
from evaluate import COLS, WIN
from features import case_windows
from physics import score_sum
from train_cumres import INPUTS, OUT, load_model, load_scaler

DATASETS = {"essa": "test_cases.parquet", "marmara": "marmara_cases.parquet"}
FRAME_MS = 80          # one frame = one 10 s step of the flight


def load_flights(name):
    """Clean 120-point cases of one dataset: 30 points before the attack
    start and 90 after it, exactly as in the evaluation."""
    path = PROCESSED / DATASETS[name]
    if not path.exists():
        return []
    cases = pd.read_parquet(path)
    clean = cases[cases.kind == "none"]
    return [seg.reset_index(drop=True) for _, seg in clean.groupby("flight", sort=True)]


class Detectors:
    """The chosen LSTM autoencoder and the physics sum, with their thresholds."""

    def __init__(self):
        chosen = json.load(open(OUT / "chosen.json"))
        self.lstm_name = next(name for name in chosen if "lstm" in name)
        self.lstm_thr = chosen[self.lstm_name]
        self.model = load_model(self.lstm_name).cpu().eval()
        self.mean, self.std = load_scaler()
        phys = pd.read_csv(RESULTS / "physics" / "thresholds.csv", index_col=0).iloc[:, 0]
        self.phys_thr = float(phys["physics_sum"])

    def scores(self, seg):
        """One score per point for both detectors (NaN for the first 30)."""
        b = {c: seg[c].to_numpy(float)[None, :] for c in COLS}
        w = (case_windows(b, INPUTS)[0] - self.mean) / self.std   # (90, WIN, 2)
        x = torch.from_numpy(w.astype(np.float32))
        with torch.no_grad():
            err = ((self.model(x) - x) ** 2).mean(dim=(1, 2)).numpy()
        lstm = np.full(len(seg), np.nan)
        lstm[WIN:] = err
        return lstm, score_sum(b)[0]


def first_alarm(scores, thr):
    """Index of the first point above the threshold, or None."""
    above = np.flatnonzero(np.nan_to_num(scores, nan=-np.inf) > thr)
    return int(above[0]) if len(above) else None


def seconds(k):
    """Time of point k relative to the attack start, in seconds."""
    return (k - HISTORY) * STEP_S


class Demo:
    def __init__(self, det, data, flight, rate, kind):
        self.det = det
        self.flights = {name: load_flights(name) for name in DATASETS}
        if not self.flights[data]:
            sys.exit(f"no cases found: {PROCESSED / DATASETS[data]}")
        self.data, self.idx, self.rate, self.kind = data, flight, rate, kind
        self.k = len(self.flights[data][0]) - 1    # start on the last frame
        self.playing = False
        self.build_figure()
        self.recompute()

    # ---------- figure ----------

    def build_figure(self):
        self.fig = plt.figure(figsize=(14, 8))
        self.fig.canvas.manager.set_window_title("Flight drift detection: live demo")
        self.ax_map = self.fig.add_axes([0.05, 0.30, 0.45, 0.58])
        self.ax_lstm = self.fig.add_axes([0.57, 0.62, 0.40, 0.26])
        self.ax_phys = self.fig.add_axes([0.57, 0.30, 0.40, 0.25])

        self.background = None
        self.true_line, = self.ax_map.plot([], [], "--", color="0.35", lw=1.5, label="true track")
        self.fake_line, = self.ax_map.plot([], [], "-", color="C0", lw=2, label="broadcast track")
        self.plane, = self.ax_map.plot([], [], "o", ms=11, color="green")
        self.start_dot, = self.ax_map.plot([], [], "x", ms=10, color="black", label="attack start")
        self.ax_map.legend(loc="upper left", fontsize=9)
        self.ax_map.set_xlabel("longitude")
        self.ax_map.set_ylabel("latitude")

        self.panels = {}
        for ax, title in [(self.ax_lstm, "LSTM autoencoder: reconstruction error"),
                          (self.ax_phys, "Physics: residual summed over 5 min (m)")]:
            line, = ax.plot([], [], color="C0", lw=1.8)
            thr = ax.axhline(0, color="red", ls="--", lw=1.2, label="threshold")
            ax.axvline(0, color="black", lw=1, label="attack start")
            alarm, = ax.plot([], [], "o", ms=10, color="red")
            ax.set_title(title, fontsize=10)
            ax.legend(loc="upper left", fontsize=8)
            self.panels[ax] = (line, thr, alarm)
        self.ax_phys.set_xlabel("seconds since attack start")

        self.status = self.fig.text(0.05, 0.975, "", fontsize=13, weight="bold", va="top")

        # Controls
        self.s_rate = Slider(self.fig.add_axes([0.13, 0.18, 0.37, 0.03]),
                             "drift (m/s)", 0, 50, valinit=self.rate, valstep=0.5)
        self.r_kind = RadioButtons(self.fig.add_axes([0.57, 0.06, 0.10, 0.15]),
                                   ["simple", "smart"], active=["simple", "smart"].index(self.kind))
        self.r_data = RadioButtons(self.fig.add_axes([0.69, 0.06, 0.12, 0.15]),
                                   list(DATASETS), active=list(DATASETS).index(self.data))
        self.b_play = Button(self.fig.add_axes([0.13, 0.08, 0.10, 0.05]), "Play")
        self.b_prev = Button(self.fig.add_axes([0.26, 0.08, 0.10, 0.05]), "< Flight")
        self.b_next = Button(self.fig.add_axes([0.39, 0.08, 0.10, 0.05]), "Flight >")
        self.s_rate.on_changed(self.on_rate)
        self.r_kind.on_clicked(self.on_kind)
        self.r_data.on_clicked(self.on_data)
        self.b_play.on_clicked(self.on_play)
        self.b_prev.on_clicked(lambda _: self.on_flight(-1))
        self.b_next.on_clicked(lambda _: self.on_flight(+1))

        self.timer = self.fig.canvas.new_timer(interval=FRAME_MS)
        self.timer.add_callback(self.tick)

    def draw_background(self):
        """All flights of the dataset in light grey, as a stand-in for a map."""
        if self.background is not None:
            self.background.remove()
        segs = [np.column_stack([s.lon, s.lat]) for s in self.flights[self.data]]
        self.background = LineCollection(segs, colors="0.88", lw=0.8)
        self.ax_map.add_collection(self.background)

    # ---------- model ----------

    def recompute(self):
        """Inject the attack into the chosen flight and score it."""
        flights = self.flights[self.data]
        self.idx %= len(flights)
        self.clean = flights[self.idx]
        self.fake = inject(self.clean, HISTORY, self.rate, self.kind)
        self.lstm, self.phys = self.det.scores(self.fake)
        self.alarm_lstm = first_alarm(self.lstm, self.det.lstm_thr)
        self.alarm_phys = first_alarm(self.phys, self.det.phys_thr)

        # Map view around this flight, with room for the largest drift
        lat, lon = self.clean.lat.to_numpy(), self.clean.lon.to_numpy()
        pad = max(lat.max() - lat.min(), lon.max() - lon.min()) * 0.15 + 0.02
        self.ax_map.set_xlim(lon.min() - pad, lon.max() + pad)
        self.ax_map.set_ylim(lat.min() - pad, lat.max() + pad)
        self.ax_map.set_aspect(1 / np.cos(np.radians(lat.mean())))
        self.ax_map.set_title(f"{self.data.upper()}  flight {self.idx + 1}/{len(flights)}: "
                              f"{self.clean.flight.iat[0]}", fontsize=10)

        t = seconds(np.arange(len(self.clean)))
        for ax, s, thr in [(self.ax_lstm, self.lstm, self.det.lstm_thr),
                           (self.ax_phys, self.phys, self.det.phys_thr)]:
            ax.set_xlim(t[0], t[-1])
            # Cut the y axis at 4x the threshold: the crossing is what matters,
            # and a 50 m/s drift would otherwise squash the threshold to zero.
            ax.set_ylim(0, min(np.nanmax(s) * 1.15, 4 * thr))
            self.panels[ax][1].set_ydata([thr, thr])
        self.draw_frame()

    # ---------- drawing ----------

    def offset_m(self, k):
        """Distance between the true and the broadcast position at point k."""
        c, f = self.clean.iloc[k], self.fake.iloc[k]
        d_e, d_n = step_en([c.lat, f.lat], [c.lon, f.lon], [c.alt, f.alt])
        return float(np.hypot(d_e[1], d_n[1]))

    def draw_frame(self):
        k = self.k
        self.true_line.set_data(self.clean.lon[:k + 1], self.clean.lat[:k + 1])
        self.fake_line.set_data(self.fake.lon[:k + 1], self.fake.lat[:k + 1])
        self.plane.set_data([self.fake.lon[k]], [self.fake.lat[k]])
        self.start_dot.set_data([self.clean.lon[HISTORY]], [self.clean.lat[HISTORY]])

        t = seconds(np.arange(k + 1))
        for ax, s, first in [(self.ax_lstm, self.lstm, self.alarm_lstm),
                             (self.ax_phys, self.phys, self.alarm_phys)]:
            line, _, alarm = self.panels[ax]
            line.set_data(t, s[:k + 1])
            shown = first is not None and first <= k
            alarm.set_data([seconds(first)] if shown else [], [s[first]] if shown else [])

        lstm_on = self.alarm_lstm is not None and self.alarm_lstm <= k
        self.plane.set_color("red" if lstm_on else "green")
        attack = f"{self.kind} drift {self.rate:g} m/s" if self.rate > 0 else "no attack"
        if k < HISTORY:
            when = f"{-seconds(k)} s before the attack"
        else:
            when = f"attack running {seconds(k)} s, offset {self.offset_m(k):,.0f} m"
        verdict = (f"LSTM ALARM after {seconds(self.alarm_lstm)} s" if lstm_on
                   else "LSTM: no alarm")
        phys_on = self.alarm_phys is not None and self.alarm_phys <= k
        verdict += (f"   |   physics alarm after {seconds(self.alarm_phys)} s" if phys_on
                    else "   |   physics: no alarm")
        self.status.set_text(f"{attack}   |   {when}\n{verdict}")
        self.status.set_color("red" if lstm_on else "black")
        self.fig.canvas.draw_idle()

    # ---------- controls ----------

    def tick(self):
        if self.k >= len(self.clean) - 1:
            self.stop()
            return
        self.k += 1
        self.draw_frame()

    def stop(self):
        self.playing = False
        self.timer.stop()
        self.b_play.label.set_text("Play")

    def on_play(self, _):
        if self.playing:
            self.stop()
            return
        if self.k >= len(self.clean) - 1:
            self.k = 0                             # replay from the start
        self.playing = True
        self.b_play.label.set_text("Pause")
        self.timer.start()

    def on_rate(self, value):
        self.rate = float(value)
        self.recompute()

    def on_kind(self, label):
        self.kind = label
        self.recompute()

    def on_data(self, label):
        if not self.flights[label]:
            print(f"no cases for {label}: {PROCESSED / DATASETS[label]} is missing")
            return
        self.stop()
        self.data, self.idx = label, 0
        self.draw_background()
        self.k = len(self.flights[label][0]) - 1
        self.recompute()

    def on_flight(self, step):
        self.stop()
        self.idx += step
        self.k = len(self.clean) - 1
        self.recompute()


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data", choices=list(DATASETS), default="essa")
    p.add_argument("--flight", type=int, default=0, help="flight number, starting at 0")
    p.add_argument("--rate", type=float, default=2.0, help="drift rate in m/s")
    p.add_argument("--kind", choices=["simple", "smart"], default="simple")
    p.add_argument("--save", help="save one picture to this file instead of opening a window")
    args = p.parse_args()

    if not args.save:
        plt.switch_backend(SCREEN_BACKEND)
    demo = Demo(Detectors(), args.data, args.flight, args.rate, args.kind)
    demo.draw_background()
    if args.save:
        demo.fig.savefig(args.save, dpi=90)
    else:
        plt.show()


if __name__ == "__main__":
    main()
