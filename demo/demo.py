"""Live demo: drift one flight and watch the detectors raise the alarm.

Pick a recorded flight, choose a drift rate and an attack type. The flight
plays from the start: 5 minutes of normal flight, then the attack starts and
the broadcast position slowly leaves the real one. Both scores are computed
by the same code as in the experiments:

    LSTM autoencoder   accumulated residual input (train_cumres.py)
    physics            dead reckoning residual summed over 5 min (physics.py)

A score above its threshold is an alarm. The thresholds are the ones set on
the validation day 09-06; nothing is tuned here. The score plot shows each
score divided by its threshold, so for both detectors 1.0 is the alarm line.
Each detector card also shows the result over all test flights for the same
attack and rate, read from results/compare and results/marmara, so the one
flight on screen is not mistaken for the result.

The screen text is in Turkish, for the presentation.

The demo needs no internet. It reads:
    data/processed/test_cases.parquet      (python src/attacks.py)
    data/processed/marmara_cases.parquet   (python src/marmara.py, optional)
    checkpoints/<chosen LSTM>.pt           (python src/train_cumres.py select)
    results/models_cumres/, results/physics/thresholds.csv

Usage, from the project folder:
    python demo/demo.py
    python demo/demo.py --data marmara --rate 5 --kind smart
    python demo/demo.py --save demo.png --frame 60     (one frame as a picture)
    python demo/demo.py --movie demo.gif               (whole run as a GIF)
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
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import FuncFormatter
from matplotlib.widgets import Button

from attacks import HISTORY, inject
from common import PROCESSED, RESULTS, STEP_S, radii
from evaluate import COLS, WIN
from features import case_windows
from physics import score_sum
from train_cumres import INPUTS, OUT, load_model, load_scaler

DATASETS = {"essa": "test_cases.parquet", "marmara": "marmara_cases.parquet"}
DATA_LABEL = {"essa": "Stockholm (ESSA test günü 09-07)",
              "marmara": "İstanbul (Marmara kaydı)"}
SUMMARY = {"essa": RESULTS / "compare" / "summary.csv",      # all test flights
           "marmara": RESULTS / "marmara" / "summary.csv"}
AIRPORTS = {"essa": [("Arlanda", 59.6519, 17.9186), ("Bromma", 59.3544, 17.9417)],
            "marmara": [("IST", 41.2753, 28.7519), ("SAW", 40.8986, 29.3092)]}
RATES = [0, 1, 2, 5, 10, 20, 50]
FRAME_MS = 100                     # one frame = one 10 s step of the flight

# Flight shown first for each dataset (index in the sorted case list). Picked
# for the presentation: near the airport, with a turn, no alarm without an
# attack or with smart 50 m/s, LSTM alarm at 2 m/s. An illustration, not a
# result: the rates over all flights are in results/compare and results/marmara.
#   essa 286     SAS080 near Arlanda: 2 m/s alarm LSTM 270 s, physics 260 s
#   marmara 20   39de54: 2 m/s alarm LSTM 200 s, physics 210 s
START_FLIGHT = {"essa": 286, "marmara": 20}

# Colours: detector colours as in the result figures (src/compare.py)
LSTM_C, PHYS_C = "#008a17", "#f47230"
TRUE_C, FAKE_C = "#555555", "#257de0"
INK, MUTED, BG = "#191919", "#666666", "#f7f7f7"
STATE_C = {"normal": "#37474f", "running": "#b26b00", "alarm": "#c62828"}
CARD_C = {False: "#f1f3f4", True: "#fdecea"}        # detector card: quiet / alarm
FLOOR = 0.03                       # lowest score ratio drawn on the log axis
plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]   # DejaVu for symbols
KIND_TEXT = {"simple": "sadece konum kaydırılıyor;\nhız ve yön gerçek kalıyor",
             "smart": "konum kaydırılıyor, hız ve yön de\nsahte konuma uyduruluyor"}
KIND_TR = {"simple": "basit", "smart": "akıllı"}    # as on the slides
LSTM_CARD, PHYS_CARD = "LSTM autoencoder", "Fizik, 5 dk artık toplamı"


def tr_int(x):
    """1234.5 -> "1.235" (Turkish thousands separator)."""
    return f"{x:,.0f}".replace(",", ".")


def tr_pct(p):
    """0.9968 -> "%99,7"."""
    return "%" + f"{100 * p:.1f}".replace(".", ",")


def overall(data, model, kind, rate):
    """Result over all test flights of a dataset: (detection text, false
    alarm text), or empty texts if this rate was not evaluated."""
    path = SUMMARY[data]
    if not path.exists():
        return "", ""
    df = pd.read_csv(path)
    df = df[df.model == model]
    if df.empty:
        return "", ""
    far = f"yanlış alarm {tr_pct(df.far.iat[0])}"
    if rate == 0:
        return (f"tüm {df.n.iat[0]} test uçuşunda saldırı yokken "
                f"{tr_pct(df.far.iat[0])} alarm"), far
    row = df[(df.kind == kind) & (df.rate == rate)]
    if row.empty:
        return "", far
    r = row.iloc[0]
    text = f"tüm {r.n} test uçuşunda {tr_pct(r.detection_rate)} yakalandı"
    if r.detection_rate >= 0.5:
        text += f", medyan {r.median_delay_s:.0f} s"
    return text, far


def load_flights(name):
    """Clean 120-point cases of one dataset: 30 points before the attack
    start and 90 after it, exactly as in the evaluation."""
    path = PROCESSED / DATASETS[name]
    if not path.exists():
        return []
    cases = pd.read_parquet(path)
    clean = cases[cases.kind == "none"]
    return [seg.reset_index(drop=True) for _, seg in clean.groupby("flight", sort=True)]


def flight_name(fid):
    """Callsign for ESSA ids (day_icao_callsign_firstseen_seg), icao24 for Marmara."""
    parts = fid.split("_")
    return parts[2] if len(parts) >= 5 else parts[0]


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


def to_metres(lat, lon, alt, lat0, lon0):
    """East and north distance in metres from (lat0, lon0), flat locally."""
    north_r, east_r = radii(lat0, alt)
    return np.radians(lon - lon0) * east_r, np.radians(lat - lat0) * north_r


def panel_ratio(fig, ax):
    """Height / width of an axes on screen, to keep metres equal on both axes."""
    box = ax.get_position()
    fig_w, fig_h = fig.get_size_inches()
    return (box.height * fig_h) / (box.width * fig_w)


class Demo:
    def __init__(self, det, data, flight, rate, kind):
        self.det = det
        self.flights = {name: load_flights(name) for name in DATASETS}
        if not self.flights[data]:
            sys.exit(f"no cases found: {PROCESSED / DATASETS[data]}")
        self.data, self.idx, self.rate, self.kind = data, flight, rate, kind
        self.k = 0
        self.playing = False
        self.build_figure()
        self.draw_background()
        self.recompute()

    # ---------- figure ----------

    def build_figure(self):
        self.fig = plt.figure(figsize=(16, 9), facecolor="white")
        self.fig.canvas.manager.set_window_title("Uçuş kayması tespiti: canlı demo")

        # Status banner across the top
        self.ax_banner = self.fig.add_axes([0.03, 0.895, 0.94, 0.08])
        for side in self.ax_banner.spines.values():
            side.set_visible(False)
        self.ax_banner.set_xticks([])
        self.ax_banner.set_yticks([])
        self.banner = self.ax_banner.text(0.015, 0.5, "", color="white", fontsize=20,
                                          weight="bold", va="center")
        self.banner_sub = self.ax_banner.text(0.985, 0.5, "", color="white", fontsize=13,
                                              va="center", ha="right")

        # Overview map
        self.ax_map = self.fig.add_axes([0.03, 0.40, 0.37, 0.45])
        self.ax_map.set_facecolor(BG)
        self.ax_map.tick_params(labelsize=8, colors=MUTED)
        self.true_line, = self.ax_map.plot([], [], "--", color=TRUE_C, lw=1.6,
                                           label="gerçek iz")
        self.fake_line, = self.ax_map.plot([], [], "-", color=FAKE_C, lw=2.4,
                                           label="yayınlanan iz (yerdekilerin gördüğü)")
        self.start_dot, = self.ax_map.plot([], [], "X", ms=11, color=INK, mec="white",
                                           label="saldırı burada başlıyor")
        self.plane, = self.ax_map.plot([], [], "o", ms=13, mec="white", mew=2)
        self.ax_map.legend(loc="lower left", fontsize=9, framealpha=0.9)
        self.background = []

        # Close-up around the aircraft, in metres
        self.ax_zoom = self.fig.add_axes([0.43, 0.40, 0.24, 0.45])
        self.ax_zoom.set_facecolor(BG)
        self.ax_zoom.set_xticks([])
        self.ax_zoom.set_yticks([])
        self.ax_zoom.set_title("Yakın plan: gerçek ve yayınlanan konum", fontsize=12,
                               color=INK, loc="left")
        self.z_true, = self.ax_zoom.plot([], [], "--", color=TRUE_C, lw=1.6)
        self.z_fake, = self.ax_zoom.plot([], [], "-", color=FAKE_C, lw=2.4)
        self.z_gap, = self.ax_zoom.plot([], [], ":", color=INK, lw=1.4)
        self.z_true_dot, = self.ax_zoom.plot([], [], "o", ms=14, color=TRUE_C, mec="white",
                                             mew=2, label="gerçek uçak")
        self.z_fake_dot, = self.ax_zoom.plot([], [], "o", ms=14, color=FAKE_C, mec="white",
                                             mew=2, label="yayınlanan konum")
        self.z_text = self.ax_zoom.text(0, 0, "", fontsize=13, weight="bold", color=INK,
                                        ha="center", va="center",
                                        bbox=dict(facecolor="white", edgecolor="none",
                                                  alpha=0.85, pad=2))
        self.z_scale = self.ax_zoom.text(0.02, 0.02, "", fontsize=9, color=MUTED,
                                         transform=self.ax_zoom.transAxes,
                                         bbox=dict(facecolor=BG, edgecolor="none", pad=1))
        self.ax_zoom.legend(loc="upper left", fontsize=9, framealpha=0.9)

        # Information panel: three facts, then one card per detector
        self.ax_info = self.fig.add_axes([0.70, 0.40, 0.27, 0.45])
        self.ax_info.axis("off")
        self.ax_info.set_xlim(0, 1)
        self.ax_info.set_ylim(0, 1)
        self.info = {}
        for name, y in [("SALDIRI", 0.98), ("SALDIRI BAŞLAYALI", 0.73),
                        ("GERÇEK ↔ YAYINLANAN MESAFE", 0.575)]:
            self.ax_info.text(0, y, name, fontsize=9, color=MUTED, weight="bold", va="top")
            self.info[name] = self.ax_info.text(0, y - 0.05, "", fontsize=17, color=INK,
                                                weight="bold", va="top")
        self.info_kind = self.ax_info.text(0, 0.855, "", fontsize=10, color=MUTED, va="top")
        self.cards = {}
        for name, colour, y in [(LSTM_CARD, LSTM_C, 0.215), (PHYS_CARD, PHYS_C, 0.0)]:
            h = 0.195
            box = FancyBboxPatch((0.0, y), 1.0, h, boxstyle="round,pad=0,rounding_size=0.02",
                                 linewidth=1.5, transform=self.ax_info.transAxes)
            self.ax_info.add_patch(box)
            self.ax_info.add_patch(FancyBboxPatch((0.0, y), 0.025, h, boxstyle="square,pad=0",
                                                  color=colour, transform=self.ax_info.transAxes))
            self.ax_info.text(0.06, y + 0.16, "BU UÇUŞ  ·  " + name.upper(), fontsize=9,
                              color=MUTED, weight="bold", va="center")
            value = self.ax_info.text(0.06, y + 0.095, "", fontsize=17, weight="bold",
                                      va="center")
            total = self.ax_info.text(0.06, y + 0.03, "", fontsize=9.5, color=MUTED,
                                      va="center")
            far = self.ax_info.text(0.97, y + 0.16, "", fontsize=9, color=MUTED,
                                    va="center", ha="right")
            self.cards[name] = (box, value, total, far)

        # Score timeline: score / threshold, 1 = alarm. Log axis, because the
        # LSTM error grows with the square of the drift (about 33x the
        # threshold at 5 m/s, over 10,000x at 50 m/s).
        self.ax_score = self.fig.add_axes([0.06, 0.15, 0.91, 0.19])
        ax = self.ax_score
        ax.set_title("Rota ne kadar şüpheli?   skor ÷ eşik, log ölçek:"
                     "  kırmızı çizginin üstü = ALARM", fontsize=12, color=INK, loc="left")
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}×".replace(".", ",")))
        ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
        ax.grid(axis="y", which="major", color="#eeeeee", lw=1)
        ax.axhspan(1, 1e9, color=STATE_C["alarm"], alpha=0.06)
        ax.axhline(1, color=STATE_C["alarm"], ls="--", lw=1.6)
        ax.text(1.0, 1.0, "eşik ", transform=ax.get_yaxis_transform(),
                color=STATE_C["alarm"], fontsize=9, ha="right", va="bottom")
        ax.axvspan(seconds(0), 0, color="#ececec")
        ax.text(seconds(0) + 10, 0.93, "normal uçuş: 5 dakikalık pencere doluyor",
                transform=ax.get_xaxis_transform(), fontsize=9, color=MUTED, va="top")
        ax.axvline(0, color=INK, lw=1.2)
        ax.text(10, 0.93, "saldırı başlıyor", transform=ax.get_xaxis_transform(),
                fontsize=9, color=INK, va="top")
        self.l_lstm, = ax.plot([], [], color=LSTM_C, lw=2.6, label="LSTM autoencoder")
        self.l_phys, = ax.plot([], [], color=PHYS_C, lw=2.0, label="Fizik, 5 dk toplam")
        self.m_lstm, = ax.plot([], [], "o", ms=11, color=LSTM_C, mec="white", mew=1.5,
                               zorder=5)
        self.m_phys, = ax.plot([], [], "s", ms=10, color=PHYS_C, mec="white", mew=1.5,
                               zorder=5)
        self.cursor = ax.axvline(seconds(0), color=MUTED, lw=1)
        ax.set_xlim(seconds(0), seconds(119))
        ax.set_xlabel("saldırı başladıktan sonra geçen süre (s)", fontsize=10, color=MUTED)
        ax.tick_params(labelsize=9, colors=MUTED)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), fontsize=10, ncol=2,
                  frameon=False)

        # Controls, one row
        def button(x, w, label):
            b = Button(self.fig.add_axes([x, 0.025, w, 0.05]), label,
                       color="#eeeeee", hovercolor="#dddddd")
            b.label.set_fontsize(11)
            return b

        self.b_play = button(0.03, 0.07, "▶ Oynat")
        self.b_prev = button(0.11, 0.06, "◀ Uçuş")
        self.b_next = button(0.18, 0.06, "Uçuş ▶")
        self.fig.text(0.255, 0.05, "Kayma (m/s):", fontsize=11, color=INK, va="center")
        self.b_rate = {r: button(0.32 + i * 0.037, 0.033, str(r)) for i, r in enumerate(RATES)}
        self.b_kind = {"simple": button(0.60, 0.07, "Basit saldırı"),
                       "smart": button(0.675, 0.07, "Akıllı saldırı")}
        self.b_data = {"essa": button(0.765, 0.10, "Stockholm"),
                       "marmara": button(0.87, 0.10, "İstanbul")}

        self.b_play.on_clicked(self.on_play)
        self.b_prev.on_clicked(lambda _: self.on_flight(-1))
        self.b_next.on_clicked(lambda _: self.on_flight(+1))
        for r, b in self.b_rate.items():
            b.on_clicked(lambda _, r=r: self.on_rate(r))
        for kind, b in self.b_kind.items():
            b.on_clicked(lambda _, kind=kind: self.on_kind(kind))
        for name, b in self.b_data.items():
            b.on_clicked(lambda _, name=name: self.on_data(name))

        self.timer = self.fig.canvas.new_timer(interval=FRAME_MS)
        self.timer.add_callback(self.tick)

    def mark_selected(self):
        """Dark background on the chosen rate, attack type and dataset."""
        for group, value in [(self.b_rate, self.rate), (self.b_kind, self.kind),
                             (self.b_data, self.data)]:
            for key, b in group.items():
                on = key == value
                b.color = INK if on else "#eeeeee"
                b.hovercolor = "#444444" if on else "#dddddd"
                b.ax.set_facecolor(b.color)
                b.label.set_color("white" if on else INK)

    def draw_background(self):
        """All flights of the dataset in light grey, as a stand-in for a map,
        and the airports for orientation."""
        for artist in self.background:
            artist.remove()
        segs = [np.column_stack([s.lon, s.lat]) for s in self.flights[self.data]]
        self.background = [self.ax_map.add_collection(
            LineCollection(segs, colors="#dcdcdc", lw=0.7, zorder=0))]
        for name, lat, lon in AIRPORTS[self.data]:
            self.background += self.ax_map.plot(lon, lat, "^", ms=9, color=MUTED, zorder=1)
            self.background.append(self.ax_map.text(
                lon, lat, f"  {name}", fontsize=9, color=MUTED, clip_on=True, zorder=1))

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
        self.totals = {LSTM_CARD: overall(self.data, self.det.lstm_name, self.kind, self.rate),
                       PHYS_CARD: overall(self.data, "physics_sum", self.kind, self.rate)}
        self.t = seconds(np.arange(len(self.clean)))
        self.r_lstm = np.maximum(self.lstm / self.det.lstm_thr, FLOOR)
        self.r_phys = np.maximum(self.phys / self.det.phys_thr, FLOOR)
        top = max(np.nanmax(self.r_lstm), np.nanmax(self.r_phys))
        self.ax_score.set_ylim(FLOOR, max(5.0, 3 * top))

        # Real and broadcast position in metres from the start of the real track
        lat0, lon0 = self.clean.lat.iat[0], self.clean.lon.iat[0]
        alt = self.clean.alt.to_numpy()
        self.true_xy = to_metres(self.clean.lat.to_numpy(), self.clean.lon.to_numpy(),
                                 alt, lat0, lon0)
        self.fake_xy = to_metres(self.fake.lat.to_numpy(), self.fake.lon.to_numpy(),
                                 alt, lat0, lon0)
        self.offset = np.hypot(self.fake_xy[0] - self.true_xy[0],
                               self.fake_xy[1] - self.true_xy[1])

        self.set_map_view()
        self.ax_map.set_title(f"{DATA_LABEL[self.data]}  ·  uçuş "
                              f"{flight_name(self.clean.flight.iat[0])}  "
                              f"({self.idx + 1}/{len(flights)})",
                              fontsize=12, color=INK, loc="left")
        self.mark_selected()
        self.draw_frame()

    def set_map_view(self):
        """Map view around the real and the broadcast track. Equal metres on
        both axes: widen the shorter side to the panel's height/width ratio."""
        lat = np.r_[self.clean.lat, self.fake.lat]
        lon = np.r_[self.clean.lon, self.fake.lon]
        cos = np.cos(np.radians(lat.mean()))
        ratio = panel_ratio(self.fig, self.ax_map)
        half_x = max((lon.max() - lon.min()) * cos / 2, (lat.max() - lat.min()) / 2 / ratio)
        half_x = half_x * 1.15 + 0.01            # margin, in degrees of latitude
        lon_mid, lat_mid = (lon.max() + lon.min()) / 2, (lat.max() + lat.min()) / 2
        self.ax_map.set_xlim(lon_mid - half_x / cos, lon_mid + half_x / cos)
        self.ax_map.set_ylim(lat_mid - half_x * ratio, lat_mid + half_x * ratio)
        self.ax_map.set_aspect(1 / cos)

    # ---------- drawing ----------

    def state(self, k):
        """Banner colour, title and subtitle for frame k."""
        lstm_on = self.alarm_lstm is not None and self.alarm_lstm <= k
        if lstm_on and self.rate == 0:
            return "alarm", "YANLIŞ ALARM", "saldırı olmadığı halde LSTM alarm verdi"
        if lstm_on:
            at = self.alarm_lstm
            return ("alarm", f"SAHTE KONUM TESPİT EDİLDİ: {seconds(at)} s sonra",
                    f"alarm çaldığında yayınlanan konum {tr_int(self.offset[at])} m kaymıştı")
        if k < HISTORY:
            when = "bu çalıştırmada saldırı yok" if self.rate == 0 else \
                f"saldırı {-seconds(k)} s sonra başlıyor"
            return "normal", "NORMAL UÇUŞ", when
        if self.rate == 0:
            return "normal", "SALDIRI YOK, ALARM YOK", "doğru: uçuş gerçek"
        if k >= len(self.clean) - 1:
            return ("running", "SALDIRI FARK EDİLMEDİ",
                    f"{seconds(k)} s sonunda yayınlanan konum {tr_int(self.offset[k])} m kaymış")
        return ("running", "SALDIRI SÜRÜYOR, henüz fark edilmedi",
                f"yayınlanan konum {tr_int(self.offset[k])} m kaymış")

    def draw_frame(self):
        k = self.k

        # Banner
        colour_key, title, sub = self.state(k)
        self.ax_banner.set_facecolor(STATE_C[colour_key])
        self.banner.set_text(title)
        self.banner_sub.set_text(sub)
        lstm_on = self.alarm_lstm is not None and self.alarm_lstm <= k
        plane_c = STATE_C["alarm"] if lstm_on else FAKE_C

        # Overview map
        self.true_line.set_data(self.clean.lon[:k + 1], self.clean.lat[:k + 1])
        self.fake_line.set_data(self.fake.lon[:k + 1], self.fake.lat[:k + 1])
        self.plane.set_data([self.fake.lon[k]], [self.fake.lat[k]])
        self.plane.set_color(plane_c)
        self.plane.set_markeredgecolor("white")
        show_start = k >= HISTORY and self.rate > 0
        self.start_dot.set_data([self.clean.lon[HISTORY]] if show_start else [],
                                [self.clean.lat[HISTORY]] if show_start else [])

        # Close-up, centred between the real and the broadcast position
        tx, ty = self.true_xy
        fx, fy = self.fake_xy
        cx, cy = (tx[k] + fx[k]) / 2, (ty[k] + fy[k]) / 2
        half = max(0.8 * self.offset[k], 1000.0)
        ratio = panel_ratio(self.fig, self.ax_zoom)
        self.ax_zoom.set_xlim(cx - half, cx + half)
        self.ax_zoom.set_ylim(cy - half * ratio, cy + half * ratio)
        self.ax_zoom.set_aspect("equal")
        j = max(0, k - 15)
        self.z_true.set_data(tx[j:k + 1], ty[j:k + 1])
        self.z_fake.set_data(fx[j:k + 1], fy[j:k + 1])
        self.z_true_dot.set_data([tx[k]], [ty[k]])
        self.z_fake_dot.set_data([fx[k]], [fy[k]])
        self.z_fake_dot.set_color(plane_c)
        self.z_fake_dot.set_markeredgecolor("white")
        if self.offset[k] >= 1:
            self.z_gap.set_data([tx[k], fx[k]], [ty[k], fy[k]])
            self.z_text.set_position((cx, cy))
            self.z_text.set_text(f"{tr_int(self.offset[k])} m")
        else:
            self.z_gap.set_data([], [])
            self.z_text.set_text("")
        self.z_scale.set_text("görüntü genişliği " + f"{2 * half / 1000:.1f} km".replace(".", ","))

        # Information panel
        attack = "yok (gerçek uçuş)" if self.rate == 0 else \
            f"{KIND_TR[self.kind]} kayma, {self.rate:g} m/s".replace(".", ",")
        self.info["SALDIRI"].set_text(attack)
        self.info_kind.set_text("" if self.rate == 0 else KIND_TEXT[self.kind])
        self.info["SALDIRI BAŞLAYALI"].set_text(
            f"{seconds(k)} s" if k >= HISTORY else f"{-seconds(k)} s sonra başlıyor")
        self.info["GERÇEK ↔ YAYINLANAN MESAFE"].set_text(f"{tr_int(self.offset[k])} m")
        for name, first in [(LSTM_CARD, self.alarm_lstm), (PHYS_CARD, self.alarm_phys)]:
            on = first is not None and first <= k
            box, value, total, far = self.cards[name]
            box.set_facecolor(CARD_C[on])
            box.set_edgecolor(STATE_C["alarm"] if on else CARD_C[False])
            value.set_text(f"ALARM: {seconds(first)} s sonra" if on else "alarm yok")
            value.set_color(STATE_C["alarm"] if on else INK)
            total.set_text(self.totals[name][0])
            far.set_text(self.totals[name][1])

        # Score timeline
        t = self.t[:k + 1]
        self.l_lstm.set_data(t, self.r_lstm[:k + 1])
        self.l_phys.set_data(t, self.r_phys[:k + 1])
        for marker, first, r in [(self.m_lstm, self.alarm_lstm, self.r_lstm),
                                 (self.m_phys, self.alarm_phys, self.r_phys)]:
            on = first is not None and first <= k
            marker.set_data([seconds(first)] if on else [], [r[first]] if on else [])
        self.cursor.set_xdata([seconds(k), seconds(k)])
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
        self.b_play.label.set_text("▶ Oynat")

    def start(self):
        self.playing = True
        self.b_play.label.set_text("❚❚ Duraklat")
        self.timer.start()

    def play_from_start(self):
        self.stop()
        self.k = 0
        self.draw_frame()
        self.start()

    def on_play(self, _):
        if self.playing:
            self.stop()
        elif self.k >= len(self.clean) - 1:
            self.play_from_start()                 # replay
        else:
            self.start()

    def on_rate(self, rate):
        self.rate = float(rate)
        self.stop()
        self.recompute()
        self.play_from_start()

    def on_kind(self, kind):
        self.kind = kind
        self.stop()
        self.recompute()
        self.play_from_start()

    def on_data(self, name):
        if not self.flights[name]:
            print(f"no cases for {name}: {PROCESSED / DATASETS[name]} is missing")
            return
        self.stop()
        self.data, self.idx = name, START_FLIGHT[name]
        self.draw_background()
        self.recompute()
        self.play_from_start()

    def on_flight(self, step):
        self.stop()
        self.idx += step
        self.recompute()
        self.play_from_start()


def save_movie(demo, path, fps=8):
    """Whole run as an animated GIF, a backup for the presentation."""
    from matplotlib.animation import FuncAnimation, PillowWriter

    def frame(k):
        demo.k = k
        demo.draw_frame()

    anim = FuncAnimation(demo.fig, frame, frames=len(demo.clean), repeat=False)
    anim.save(path, writer=PillowWriter(fps=fps), dpi=60)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data", choices=list(DATASETS), default="essa")
    p.add_argument("--flight", type=int, help="flight index, starting at 0 "
                   "(default: the presentation flight in START_FLIGHT)")
    p.add_argument("--rate", type=float, default=2.0, help="drift rate in m/s")
    p.add_argument("--kind", choices=["simple", "smart"], default="simple")
    p.add_argument("--save", help="save one frame to this file instead of opening a window")
    p.add_argument("--movie", help="save the whole run as a GIF instead of opening a window")
    p.add_argument("--frame", type=int, help="with --save: frame to draw, 0-119 (default last)")
    args = p.parse_args()

    if not (args.save or args.movie):
        plt.switch_backend(SCREEN_BACKEND)
    flight = START_FLIGHT[args.data] if args.flight is None else args.flight
    demo = Demo(Detectors(), args.data, flight, args.rate, args.kind)
    if args.movie:
        save_movie(demo, args.movie)
    elif args.save:
        demo.k = len(demo.clean) - 1 if args.frame is None else args.frame
        demo.draw_frame()
        demo.fig.savefig(args.save, dpi=120)          # 1920 x 1080
    else:
        plt.show()


if __name__ == "__main__":
    main()
