# Findings for the report and slides

Everything the technical report and the slides need: what we did, every
number, which figure goes where, and what we must say honestly. All numbers
come from files in `results/`; the file is named next to each number.

**All results are stage 1** (5 ESSA days: train 09-01, 02, 03; validation
09-06; test 09-07) plus one Marmara recording day. Stage 2 (28 days) has not
been run. Say "stage 1" next to every number in the report and on the slides.

More detail and the history of every step, including failed attempts, is in
`PROGRESS.md` (newest entry on top).

---

## 1. Research question and short answer

**Question.** What is the slowest position drift an LSTM autoencoder can
detect, and how many seconds does it need to raise the alarm?

**Short answer (stage 1, test day 09-07):**

- *Simple attack* (only the position drifts): the LSTM autoencoder on the
  accumulated dead-reckoning residual detects **2 m/s in 99.7 % of flights,
  median 280 s after the attack starts**, at a false alarm rate of 3.2 %.
  1 m/s is not reliably detected (10.5 %).
- The physics baseline (5 min residual sum) reaches **the same limit**:
  2 m/s in 99.4 % of flights, median 270 s, false alarm rate 1.3 %. The LSTM
  matches it; it does not beat it.
- *Smart attack* (position, speed and track all consistent): **no detector
  finds it at any rate up to 50 m/s.** Detection equals the false alarm rate.
- The LSTM autoencoder on raw motion features detected nothing above its
  false alarm rate, not even 50 m/s.
  **How the input is built mattered more than the choice of network.**
- On Marmara (another region, no retraining, same thresholds) the false alarm
  rate rises to 19.5 % (physics sum) and 38.1 % (LSTM), mostly, as far as we
  can tell, because Marmara traffic turns three times as often.

---

## 2. Related work (from the planning notes)

- arXiv 2510.08333: xLSTM vs. transformer on OpenSky data. Injects gradual
  attacks at one fixed rate only (82 ft, 1.9 kt or 1 deg per message). We
  instead sweep the drift rate and measure where detection breaks down.
- Habler et al.: LSTM autoencoder on flight tracking data.
- Chevrot et al. 2021, arXiv 2109.04247: denoising autoencoder.
- **Do not write "first" or "never done before".** The literature scan was
  quick. Write "unlike [2510.08333], which uses one fixed rate, we sweep...".
- These descriptions come from our planning notes. Check each paper (authors,
  year, the exact attack rates) before citing it.

---

## 3. Data

### Sources

| Set | Use | Source |
|---|---|---|
| ESSA | train / validation / test | Zenodo 6379014 (Spinielli, CC BY 4.0), OpenSky state vectors, flights to/from Stockholm Arlanda, Sept 2021, one file per day |
| Marmara | test on another region | recorded live by us from the OpenSky API (40-42 N, 27-31 E), polled every ~10 s, one continuous session on 2026-12-15, 06:27-12:10 UTC (5.7 h, 2,003 polls, longest gap 27 s), 113,561 rows |

### What we found when inspecting ESSA (`results/inspect/`)

- One row per second per aircraft. 09-01: 2.05 M rows, 310 flights; the five
  stage 1 days have 1.76-2.11 M rows each.
- Units are aviation units: altitude ft, speed kt, vertical rate ft/min. The
  API (Marmara) gives metres and m/s, so ESSA is converted to SI.
- Flight id must be icao24 + callsign + firstseen (icao24 + callsign alone
  merges some flights: 295 instead of 310 on 09-01).
- 18 % of all rows (ground included) repeat the previous position (no new
  message received).
- Whole flights, not only the airport area: median 457 km from Arlanda,
  99th percentile ~3900 km. 14 % of rows are on the ground.
- Altitude glitches: single points such as 11,887 -> 1,768 -> 11,887 m within
  20 s while the vertical rate says level flight (found after the first
  training failed, see section 7).

### Cleaning steps (`src/preprocess.py`, table: `results/preprocess/summary.csv`)

Same steps for both sources, after mapping them to common columns and SI units.

| Step | Why | 09-01 rows left |
|---|---|---|
| raw | | 2,054,693 |
| drop on-ground rows | we model flight, not taxiing | 1,767,970 |
| drop missing values | | 1,760,237 |
| drop altitude outside -500..15,000 m, speed > 350 m/s | physically impossible | 1,759,877 |
| drop repeated positions (same position time; ESSA time is floored to whole seconds when loading, as the API gives) | no new message | 1,558,657 |
| keep one position per 10 s | same timing noise as Marmara (polled every ~10 s) | 168,506 |
| drop altitude glitches (> 300 m from the median of 5 points) | single wrong altitudes | 168,341 |
| drop position jumps (> 400 m/s implied) | single wrong positions | 168,335 |
| split flights at gaps > 60 s, interpolate to a 10 s grid, drop parts < 5 min | regular input for the models | 397 segments, 466.8 h |
| drop flights shared with an earlier split (over midnight) | no flight in two splits | 4 test segments dropped |

Track is interpolated through sin/cos (359 deg and 1 deg must average to 0,
not 180). Distances use the WGS84 ellipsoid plus altitude: with a 6371 km
sphere the mean along-track residual on 09-01 is -0.60 m/s (-0.35 m/s near
Arlanda, where flights are lower), close to our slowest drift of 1 m/s; with
WGS84 it is 0.01 m/s.

**Result per split:**

| Split | Days | Segments | Hours |
|---|---|---|---|
| Train | 09-01, 02, 03 | 1,253 | 1,419.7 |
| Validation | 09-06 | 400 | 465.7 |
| Test | 09-07 | 370 | 404.8 |
| Marmara | 2026-12-15 | 825 | 237.2 |

**Check that the units are right** (cleaned data, 09-01): speed computed
from positions / reported speed, median 1.000 (1-99 %: 0.92-1.08); heading
from positions vs. reported track, median difference 0.06 deg.

**Figures:** `results/preprocess/tracks_essa_20210901.png` (and one per day,
`tracks_marmara.png`): maps of cleaned flights.

---

## 4. Method

### 4.1 Split by day

Train, validation and test are different days, so one flight never lands in
two splits (a window split would leak). The scaler is fitted on training
days only. Thresholds and model choice use the validation day only.

### 4.2 Attacks (`src/attacks.py`)

- Lateral drift, to the right of the flight path, at 1, 2, 5, 10, 20 and
  50 m/s. Each 10 s step adds rate x 10 m, so the offset grows linearly.
- **Simple:** only latitude/longitude change; reported speed and track stay
  true. Position and velocity disagree.
- **Smart:** the drift velocity is also added to the reported velocity, so
  position, speed and track are fully consistent (a physically valid flight).
- Implementation: positions are changed step by step in metres (mean drift
  velocity of the step x 10 s) and rebuilt on the WGS84 ellipsoid. A first
  version was not self-consistent and leaked the smart attack to the physics
  check; the code review caught it (see section 7).
- Each test case: 30 clean points (5 min) + 90 attacked points (15 min) from
  one flight, random start (seed 0), same start for every rate and kind, plus
  an unattacked copy of the same 20 min. 313 test cases (flights >= 20 min).
- Check: end offset / (rate x attack time) median 0.985. In 21 of 313 flights
  it is below 0.8 (minimum 0.10) because the drift turns with the aircraft.
  Figure: `results/attacks/example.png`.

### 4.3 Detectors

All give one score per point, computed from the 30-point (5 min) window that
ends there.

| Detector | Learns? | Input | Score |
|---|---|---|---|
| Physics, 1 step | no | position + reported velocity | dead reckoning residual of the last step: \|position change - mean reported velocity x 10 s\| |
| Physics, 5 min sum | no | same | the 30 step residuals added as vectors over 5 min, then the length |
| Dense AE, raw features | yes | 6 features per point: d_east, d_north, speed, sin/cos track, d_alt | reconstruction MSE of the window |
| LSTM AE, raw features | yes | same | same |
| Dense AE, accumulated residual | yes | 2 features per point: dead reckoning residual turned into along/across track (using the track at the last point of the window), cumulative sum from the window start | same |
| LSTM AE, accumulated residual | yes | same | same |

No raw latitude/longitude is ever a model input, so a model trained near
Stockholm can be applied to Marmara.

**Why an LSTM:** the drift is something that builds up over time. In the
accumulated residual a drift is a straight rising line across 30 points; the
LSTM reads the window in time order and can recognise that shape, while the
Dense AE sees 60 numbers without order. The results confirm it: at 2 m/s the
LSTM finds 99.7 % and the Dense AE 9.6 % (same input, test day).

**Architectures (`src/models.py`):**

- Dense AE: flatten window -> Linear(hidden) -> ReLU -> Linear(latent) ->
  Linear(hidden) -> ReLU -> Linear(window x features).
- LSTM AE: LSTM encoder(hidden) -> last hidden state -> Linear(latent) ->
  repeated 30 times -> LSTM decoder(hidden) -> Linear(features).

### 4.4 Hyperparameters and training

| | Raw-feature round (`src/train.py`) | Accumulated-residual round (`src/train_cumres.py`) |
|---|---|---|
| Window | 30 points (5 min) | 30 points (5 min) |
| Training window stride | 5 (87,883 windows) | 10 (44,229 windows) |
| Validation windows (loss) | 31,294 | 15,745 |
| Loss / optimiser | MSE / Adam, lr 1e-3 | MSE / Adam, lr 1e-3 |
| Batch | 512 | 256 |
| Epochs | max 40, early stop patience 5 | 12 |
| Weights kept | best validation loss | best validation loss |
| Settings tried | dense h128/z16, h256/z32; lstm h64/z16, h128/z32 | dense h64/z8, h128/z16; lstm h64/z8, h128/z16 |
| Choice rule (validation only) | lowest validation loss | highest mean detection rate on attacks added to 09-06 |
| Chosen | dense h256/z32, lstm h128/z32 | dense h64/z8, lstm h64/z8 |
| Seed | 0 | 0 |

68 training segments with a glitch the cleaning missed (step residual
> 1 km or climb > 300 m in 10 s) are left out of training only; validation
and test keep them.

Settings and losses: `results/models/settings.csv`,
`results/models_cumres/settings.csv`.

Validation attack cases for the choice: the same attacks added to 09-06
(seed 1), 353 of 400 segments long enough.

Hardware and time: one NVIDIA RTX 3060 Laptop GPU (6 GB). Training time per
setting: raw round dense 13-14 s, LSTM 28-86 s; accumulated-residual round
4-12 s.

**Choice on 09-06, accumulated residual** (`results/models_cumres/settings.csv`, `val_summary.csv`):

| Setting | Params | Val loss | Val FAR | Mean detection | Simple 2 m/s |
|---|---|---|---|---|---|
| dense h64/z8 | 8,900 | 0.181 | 3.1 % | 0.365 | 12.7 % |
| dense h128/z16 | 19,788 | 0.126 | 3.7 % | 0.364 | 7.4 % |
| **lstm h64/z8** | 37,002 | 0.556 | 4.0 % | **0.444** | **99.2 %** |
| lstm h128/z16 | 144,658 | 0.563 | 3.4 % | 0.428 | 87.0 % |

**Loss curves:** `results/models/loss_curves.png` (raw),
`results/models_cumres/loss_curves.png` (accumulated residual). Note: the
LSTM losses were still falling at the last epoch in both rounds (not fully
converged). The accumulated-residual LSTM has validation loss 0.556 against
training loss 0.20 because validation keeps the 20 glitchy segments of 09-06:
without them its validation loss is 0.244 (training days, same rule: 0.199;
the medians are 0.137 and 0.128).

### 4.5 Evaluation protocol (`src/evaluate.py`)

- **Threshold:** set on the validation day only. Its clean flights are cut
  into 20 min pieces like the test cases; the threshold is the score at which
  5 % of the pieces raise an alarm. The same threshold is then used on the
  test day and on Marmara.
- **Detected:** any alarm in the 15 min after the attack starts.
- **Delay:** seconds from the first spoofed position to the first alarm.
- **False alarm rate (FAR):** share of the unattacked copies with any alarm
  in the same 15 min.
- **F1** per attack kind and rate: attacked cases are positives, the clean
  copies of the same flights are negatives.
- Thresholds (`results/physics/thresholds.csv`, `results/models/thresholds.csv`,
  `results/models_cumres/chosen.json`): physics step 289.2 m, physics sum
  533.6 m, dense raw 0.0238, LSTM raw 0.1306, dense cumres 0.729, LSTM cumres
  1.153 (MSE on scaled features).

---

## 5. Results (stage 1, test day 09-07)

### Main figure

**`results/compare/detection_vs_rate.png`**: detection rate against drift
rate, simple and smart attack, all six detectors. This is the figure that
answers the research question.

Second figure: `results/compare/delay_vs_rate.png` (median delay, simple
attack, where >= 50 % are detected).

### Main table (`results/compare/table_simple.csv`)

Simple attack: % of flights detected within 15 min / median delay (delay
shown where at least half are detected).

| Rate | Physics 1 step | Physics 5 min sum | Dense raw | LSTM raw | Dense cumres | LSTM cumres |
|---|---|---|---|---|---|---|
| 1 m/s | 4.5 % | 5.8 % | 3.8 % | 4.2 % | 3.8 % | 10.5 % |
| 2 m/s | 4.5 % | 99.4 % / 270 s | 3.8 % | 4.2 % | 9.6 % | **99.7 % / 280 s** |
| 5 m/s | 4.8 % | 100 % / 110 s | 3.8 % | 4.2 % | 100 % / 200 s | 100 % / 140 s |
| 10 m/s | 5.8 % | 100 % / 50 s | 3.8 % | 4.2 % | 100 % / 50 s | 100 % / 50 s |
| 20 m/s | 27.8 % | 100 % / 30 s | 3.8 % | 4.2 % | 100 % / 20 s | 100 % / 20 s |
| 50 m/s | 100 % / 10 s | 100 % / 10 s | 23.0 % | 4.5 % | 100 % / 10 s | 100 % / 10 s |
| **FAR** | 4.5 % | 1.3 % | 3.8 % | 4.2 % | 2.9 % | 3.2 % |

F1 for every row: `results/compare/summary.csv`. Example: LSTM cumres F1
0.983 at 2 m/s, 0.185 at 1 m/s; physics sum 0.990 at 2 m/s.

**Smart attack:** every detector stays at its false alarm rate for every
rate, within one case (physics sum 1.3 %, LSTM cumres 2.9-3.2 %, dense raw
3.8-4.2 %, ...). The "delays" in the table
for smart attacks are the times of false alarms, not detections.

### How to read it

1. The slowest drift the LSTM detects reliably is 2 m/s, after a median
   of 280 s (4 min 40 s). At 5 m/s it needs 140 s, at 10 m/s 50 s.
2. The physics 5 min sum gets the same limit and similar delays, at a lower
   false alarm rate. **The LSTM does not beat it.** The LSTM's edge at 1 m/s
   (10.5 vs 5.8 %) comes with a higher FAR (3.2 vs 1.3 %), so it is not a
   real advantage.
3. Raw motion features fail: the attack is a 10-20 m change in a ~2000 m
   step, below the autoencoder's reconstruction error (RMS per step on
   09-06: dense 53 m east / 72 m north, LSTM 69 / 85 m).
   The accumulated residual makes the attack the main signal in the input.
4. LSTM vs Dense on the same input: 99.7 % vs 9.6 % at 2 m/s. Time order
   matters for a slowly building drift.
5. Smart drift is invisible to all of them: it produces a physically valid
   flight that only looks like a gentle course change (about 14 deg at
   50 m/s and 200 m/s ground speed).

---

## 6. Marmara: another region, no retraining (`results/marmara/`)

Same models, same thresholds from the ESSA validation day, same attacks
(seed 2). 307 of 825 segments long enough.

| Detector | FAR ESSA 09-07 | FAR Marmara | Simple 2 m/s Marmara |
|---|---|---|---|
| Physics 1 step | 4.5 % | 14.3 % | 13.7 % |
| Physics 5 min sum | 1.3 % | 19.5 % | 100 % |
| Dense cumres | 2.9 % | 34.5 % | 55.7 % |
| LSTM cumres | 3.2 % | 38.1 % | 100 % |

Full table: `results/marmara/essa_vs_marmara.csv`. Figure:
`results/marmara/detection_vs_rate.png`.

**The detectors do not transfer without recalibration.** With FARs of 14-38 %
the Marmara detection rates are mostly false alarms; do not present them as
better detection.

**Why** (`results/marmara/far_diagnosis.csv`, clean cases):

| | ESSA 09-07 | Marmara |
|---|---|---|
| Steps turning > 3 deg per 10 s | 4.4 % | 14.0 % |
| Points below 3000 m | 11 % | 38 % |
| Median cross-track residual, straight flight | 1.8 m | 2.3 m |
| Median cross-track residual, turning | 14.1 m | 38.0 m |

Straight flight has the same noise in both regions, so the recording is not
the cause (we made the ESSA timing match Marmara on purpose). Marmara
traffic (lower, more turns; probably Istanbul approaches) turns three times
as often,
and in a long turn the residual stays on one side and adds up like a drift.
Likely cause: position and velocity measured at slightly different moments;
we did not verify this. We did not tune thresholds on Marmara (it is test
data).

---

## 7. Error analysis

### 7.1 Failed first training (raw features)

- First run: both autoencoders stayed at the false alarm rate for every
  attack, including simple 50 m/s. LSTM validation loss 0.278 vs dense 0.009.
- Diagnosis: the LSTM's error was almost all in one feature, altitude change
  (0.184 vs <= 0.03 for the others). ESSA had single-point altitude glitches
  (up to 11.8 km in 10 s; on the three days checked 85 (09-01), 82 (09-06)
  and 67 (09-07) segments had a step over 300 m). The jump filter only
  looked at horizontal jumps.
- Fix: altitude glitch filter (section 3). Afterwards 8-19 segments per day
  still have a climb > 300 m per step; they are left out of training only.
- Second run (after the fix): still weak (table in section 5, raw columns).
  Reason: the attack signal is tiny in raw features (see 5, point 3). This
  led to the accumulated-residual input.

### 7.2 Code review fixes before training

Found by a review on the real data, fixed before any model was trained
(details in `PROGRESS.md`):

1. Smart attack was not self-consistent (first step moved twice what the
   velocity explained): physics found smart 50 m/s in 94-100 % of flights.
   After the fix: exactly the false alarm rate.
2. Sphere instead of WGS84: about -0.6 m/s fake along-track bias (section 3).
3. ESSA (1 s, sub-second timing) was smoother than Marmara (whole seconds,
   ~10 s): ESSA thinned to match.
4. Flights over midnight were in two splits: dropped from the later split.

### 7.3 False alarms on clean test flights (`results/error_analysis/`)

Category of the window of the first alarm (`false_alarm_categories.csv`):

| | LSTM cumres | Physics sum |
|---|---|---|
| turn | 7 | 1 |
| glitch | 2 | 2 |
| climb/descent | 0 | 1 |
| other | 1 | 0 |
| total (of 313) | 10 | 4 |

- The LSTM reacts to turns much more than the physics sum. 6 of its 7 turn
  alarms are in the descent towards Arlanda (1.6-5.6 km altitude, 13-26 deg
  per 10 s); one is at cruise (10 km, 10.5 deg per 10 s). Same cause as the
  Marmara FAR rise: two analyses agree.
- The 2 glitch alarms are the same two flights for both detectors (step
  residual ~1.3 km): bad data the cleaning missed, kept in test on purpose.
- LSTM "other": one flight at 12 km over the far west Atlantic (lon -65),
  probably at the edge of receiver coverage, with noisy positions.
- Figures: `false_alarms_cumres_lstm_h64_z8.png`, `false_alarms_physics_sum.png`
  (map with the alarm point, score with threshold, track, altitude).

### 7.4 Why 1 m/s is missed

**Figure: `results/error_analysis/score_histogram.png`.** The highest score
per case for simple 1 m/s overlaps the clean flights almost completely; 2 m/s
forms its own peak above the threshold. 1 m/s builds about 300 m across track
in 5 min, while clean flights already reach about 190 m (95th percentile).
The detection limit sits where the signal leaves the noise.

### 7.5 Missed 2 m/s attacks

LSTM missed 1 of 313, physics sum 2 of 313: all the same aircraft, slow
(8-59 m/s), at about 400 m altitude, circling over the Stockholm area
(about 33 km south of Arlanda, 8 km from Bromma airport; registration-style
callsign, probably a light aircraft or helicopter, not verified).
The drift is always to the right of the track, so when the aircraft circles
the drift direction turns too and partly cancels out over 5 min.
Figures: `missed_2ms_cumres_lstm_h64_z8.png`, `missed_2ms_physics_sum.png`.

Flights that turn during the attack (end offset < 80 %, n = 21): at 2 m/s
LSTM 95.2 % vs 100 % for the others, physics 90.5 % vs 100 %
(`turning_vs_other.csv`).

---

## 8. What we must say honestly

Put these in the report and keep them on the slides where relevant.

1. **The smart attack is not detected by any of our detectors.** Not a bug:
   it is a physically consistent flight. Anything that only reads the ADS-B
   messages cannot separate it from a gentle course change. It needs an
   outside reference (section 9).
2. **The LSTM does not beat the physics baseline.** It matches the physics
   5 min sum (2 m/s limit, similar delay) at a higher false alarm rate.
3. **The test day was looked at twice.** The raw-feature models were tested
   on 09-07 first; the accumulated-residual round came after seeing that
   result. Its settings were chosen on 09-06 only and it was run on 09-07
   once, without changes afterwards, but the idea for the new input came
   after the first test result.
4. **The improvement uses the physics residual as input.** The LSTM's good
   result depends on a hand-made physics feature; the raw-feature LSTM failed.
5. **Similar, not equal, false alarm rates.** All thresholds target 5 % on
   09-06, but the test FARs differ (1.3-4.5 %).
6. **No transfer to Marmara without recalibration** (FAR 14.3-38.1 %).
7. **Small data:** stage 1 only, one test day (313 cases), one Marmara day.
   With 313 cases, 1 case is 0.3 percentage points.
8. **LSTM not fully converged** (loss still falling at the last epoch);
   only 4 settings per round were tried.
9. **The unverified explanations** (timing offset between position and
   velocity in turns; the circling aircraft being a light aircraft or
   helicopter) are hypotheses.
10. **Real attacks may differ** from our synthetic ones (constant rate,
    always to the right, starting from a clean track).

---

## 9. Limitations and future work

- Run stage 2 (28 days; the data is already downloaded, only the day lists in
  `src/common.py` change). Thresholds and settings stay frozen.
- A turn-aware dead reckoning (use the turn rate when predicting the next
  position) should cut both the turn false alarms and the Marmara FAR.
- A clean calibration day per region before deployment.
- Smart attack needs information from outside the ADS-B message:
  multilateration (time differences at several receivers), radar, the wind
  (heading vs. track should match the wind), or the filed flight plan.
- Longer training, more settings, other drift shapes (changing rate,
  to the left, along track).

---

## 10. Grading checklist

| Needed for grading | Where |
|---|---|
| Data analysis and cleaning | section 3, `results/inspect/`, `results/preprocess/summary.csv`, `tracks_*.png` |
| Hyperparameters | section 4.4, `results/models*/settings.csv`, `scaler.json` |
| Loss curves | `results/models/loss_curves.png`, `results/models_cumres/loss_curves.png` |
| Error analysis | section 7, `results/error_analysis/` |
| Reason for choosing the LSTM | section 4.3 ("Why an LSTM"), LSTM vs Dense at 2 m/s |
| Reproducible repo | section 12, `README.md` |

---

## 11. Suggested slides (max 10, order fixed by the course)

| Slide | Content | Figure / table |
|---|---|---|
| 1 | Title, names, student numbers, task split | TODO: names and numbers |
| 2 | Problem: GPS spoofing, slow drift is hard to see; research question | `results/attacks/example.png` |
| 3 | Related work: 2510.08333 (one fixed rate), Habler (LSTM AE), Chevrot (DAE) | text |
| 4 | Gap: sweep of drift rates, detection delay | text |
| 5 | Our solution: data (ESSA + Marmara), cleaning, day split, attacks | cleaning table (section 3), `tracks_essa_20210901.png` |
| 6 | Detectors: physics, raw AE, accumulated residual AE; why LSTM | detector table (4.3), `results/models_cumres/loss_curves.png` |
| 7 | Main result: detection vs drift rate, delay | `results/compare/detection_vs_rate.png`, main table |
| 8 | Error analysis + Marmara: turns, 1 m/s overlap, honest limits | `score_histogram.png`, Marmara FAR table |
| 9-10 | Demo | TODO: demo not built yet |

---

## 12. Figure and table index

| File | What it shows |
|---|---|
| `results/inspect/essa_20210901.txt`, `essa_20210901_extra.txt` | first look at the raw data |
| `results/preprocess/summary.csv` | rows left after each cleaning step, per day |
| `results/preprocess/tracks_*.png` | maps of cleaned flights |
| `results/attacks/example.png` | one flight with simple and smart drift |
| `results/attacks/offset_check.csv` | end offset per attacked case |
| `results/physics/summary.csv`, `thresholds.csv` | physics results |
| `results/features/cumres_check.csv` | accumulated residual on 09-06: clean vs attacks |
| `results/models/loss_curves.png`, `settings.csv`, `summary.csv`, `train_log.txt` | raw-feature round |
| `results/models_cumres/loss_curves.png`, `settings.csv`, `val_summary.csv`, `summary.csv`, `chosen.json` | accumulated-residual round |
| `results/compare/detection_vs_rate.png` | **main figure** |
| `results/compare/delay_vs_rate.png` | detection delay |
| `results/compare/summary.csv`, `table_simple.csv` | all metrics, report table |
| `results/marmara/*` | Marmara results, figure and FAR diagnosis |
| `results/error_analysis/*` | false alarms, missed attacks, score histogram |

---

## 13. Reproduce

See `README.md` for setup. In order, from the project folder:

```
python scripts/download_essa.py          # ESSA days into data/essa/
python src/preprocess.py                 # clean, 10 s grid -> data/processed/
python src/attacks.py                    # test + validation attack cases
python src/physics.py                    # physics baseline
python src/train.py                      # raw-feature autoencoders (first round)
python src/train_cumres.py select        # accumulated residual: train, choose on 09-06
python src/train_cumres.py test          # run the chosen models once on 09-07
python src/compare.py                    # main figure and table
python src/marmara.py                    # Marmara test (needs data/marmara/)
python src/error_analysis.py             # error analysis
```

The Marmara recording is not in the repository (raw data is not committed);
`scripts/record_marmara.py` records new data with an OpenSky account.
Model weights (`checkpoints/`) are not committed; the training commands
rebuild them (seed 0; GPU results can differ slightly).
