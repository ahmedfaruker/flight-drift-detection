# flight-drift-detection
How slow can a spoofed flight path drift before an LSTM autoencoder misses it? ADS-B anomaly detection on OpenSky data.

## Research question

What is the slowest position drift an LSTM autoencoder can detect, and how many
seconds does it need to raise the alarm?

## Result so far (stage 1: 5 ESSA days, test day 2021-09-07)

![Detection rate against drift rate](results/compare/detection_vs_rate.png)

- **Simple attack** (only the position drifts): the LSTM autoencoder on the
  accumulated dead-reckoning residual detects 2 m/s in 99.7 % of flights,
  median 280 s after the start, at a 3.2 % false alarm rate. 1 m/s is not
  reliably detected (10.5 %).
- The physics baseline (dead-reckoning residual summed over 5 min) reaches the
  same limit: 2 m/s in 99.4 %, median 270 s, false alarm rate 1.3 %. The LSTM
  matches it but does not beat it.
- **Smart attack** (position, speed and track consistent): not detected by any
  detector at any rate up to 50 m/s.
- The same autoencoders on raw motion features detect almost nothing.
- On Marmara (other region, no retraining) the false alarm rate rises to
  14.3-38.1 %, mostly because the traffic there turns three times as often.

All numbers, figures, the error analysis and the limitations are in
[`report/findings.md`](report/findings.md) (Turkish:
[`report/findings_tr.md`](report/findings_tr.md)). The step-by-step history,
including failed attempts, is in [`PROGRESS.md`](PROGRESS.md).

## Layout

| Path | Content |
|---|---|
| `data/` | Datasets, not committed (see `data/README.md`) |
| `scripts/download_essa.py` | Download the ESSA days from Zenodo |
| `scripts/inspect_essa.py`, `inspect_essa_extra.py` | First look at one ESSA day |
| `scripts/record_marmara.py` | Record live traffic over Marmara (OpenSky API) |
| `src/common.py` | Paths, day split, WGS84 distance helpers |
| `src/preprocess.py` | Cleaning, SI units, 10 s grid |
| `src/attacks.py` | Simple and smart drift injection |
| `src/evaluate.py` | Shared rules: thresholds, detection, delay, F1 |
| `src/physics.py` | Dead reckoning baseline (1 step and 5 min sum) |
| `src/features.py` | Model inputs: raw features and accumulated residual |
| `src/models.py` | Dense and LSTM autoencoders |
| `src/train.py` | First round: raw features |
| `src/train_cumres.py` | Second round: accumulated residual (`select`, then `test`) |
| `src/compare.py` | Main figure and table |
| `src/marmara.py` | Test on Marmara without retraining |
| `src/error_analysis.py` | False alarms, missed attacks, score histogram |
| `results/` | Metrics (CSV, JSON) and plots (PNG) |
| `report/findings.md`, `findings_tr.md` | Everything the report and slides need (English, Turkish) |
| `demo/demo.py` | Live demo: drift a flight, watch the alarm |

## Setup

Windows, Python 3.12:

```
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

The first install line is the CUDA build of PyTorch. Skip it on a machine
without an NVIDIA GPU (training also runs on the CPU, more slowly).

## Run

From the project folder, in this order:

```
python scripts/download_essa.py          # ESSA days into data/essa/ (2.4 GB, all 28 days)
python src/preprocess.py                 # clean, 10 s grid -> data/processed/
python src/attacks.py                    # attacked test and validation cases
python src/physics.py                    # physics baseline
python src/train.py                      # raw-feature autoencoders (first round)
python src/train_cumres.py select        # accumulated residual: train, choose on 09-06
python src/train_cumres.py test          # chosen models, once, on 09-07
python src/compare.py                    # main figure and table
python src/marmara.py                    # Marmara test (needs data/marmara/)
python src/error_analysis.py             # error analysis
```

Stage 1 uses only 2021-09-01, 02, 03 (train), 06 (validation) and 07 (test);
the day lists are at the top of `src/common.py`.

The Marmara recording is not in the repository. To record new data, set
`OPENSKY_ID` and `OPENSKY_SECRET` (an OpenSky API client), then run
`python scripts/record_marmara.py`. Model weights (`checkpoints/`) are not
committed either; the training commands rebuild them (seed 0).

## Live demo

```
python demo/demo.py
python demo/demo.py --data marmara --rate 5 --kind smart
python demo/demo.py --save demo.png --frame 60      (one frame as a picture)
python demo/demo.py --movie demo.gif                (whole run as a GIF)
```

The screen text is in Turkish (for the presentation). Each detector card also
shows the result over all test flights for the same attack and rate (from
`results/compare/summary.csv` or `results/marmara/summary.csv`), so the one
flight on screen is not taken as the result. Backup pictures and GIFs, in
case the demo cannot run during the presentation, are in `results/demo/`.

Opens a 16:9 window. A coloured banner gives the state (grey: normal flight,
amber: attack running but not detected, red: alarm). Below it: the map, a
close-up of the real and the broadcast position with the distance in metres,
an information panel, and a score timeline where each score is divided by its
threshold on a log axis (above 1 = alarm). Buttons choose the drift rate (0, 1, 2, 5, 10,
20, 50 m/s), simple or smart attack, Stockholm or Istanbul, and the flight;
every change replays the flight from the start. Runs without internet, on the
recorded test flights.

It starts on a flight picked for the presentation (`START_FLIGHT` in
`demo/demo.py`: no alarm without an attack, LSTM alarm at 2 m/s). This is an
illustration; the rates over all flights are in `results/compare/` and
`results/marmara/`.

Needs `data/processed/test_cases.parquet` (`src/attacks.py`), optionally
`marmara_cases.parquet` (`src/marmara.py`), and the LSTM weights in
`checkpoints/` (`src/train_cumres.py select`).

## Data

- ESSA: Zenodo record 6379014 (Enrico Spinielli, CC BY 4.0), flights to and
  from Stockholm Arlanda, September 2021.
- Marmara: OpenSky Network live API, 40-42 N, 27-31 E, one session on
  2026-12-15.
