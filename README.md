# flight-drift-detection
How slow can a spoofed flight path drift before an LSTM autoencoder misses it? ADS-B anomaly detection on OpenSky data.

## Research question

What is the slowest position drift an LSTM autoencoder can detect, and how many
seconds does it need to raise the alarm?

## Layout

| Folder | Content |
|---|---|
| `data/` | Datasets, not committed (see `data/README.md`) |
| `scripts/` | Data inspection and live recording |
| `src/` | Preprocessing, attack injection, models, training |
| `results/` | Metrics and plots |
| `demo/` | Live demo |
| `report/` | Technical report and slides |

## Setup

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

For GPU training, install the CUDA build of PyTorch from https://pytorch.org first.

Download the dataset as described in `data/README.md`, then check one file:

```
python scripts/inspect_essa.py data/essa/ESSA_20210901.feather
```

To record live traffic over Marmara, set `OPENSKY_ID` and `OPENSKY_SECRET`, then run:

```
python scripts/record_marmara.py
```
