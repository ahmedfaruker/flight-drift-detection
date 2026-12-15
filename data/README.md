# Data

Nothing in this folder except this file is committed.

## essa/

Arrivals and departures at Stockholm Arlanda (ESSA), September 2021.

- Source: https://zenodo.org/records/6379014 (Enrico Spinielli, CC BY 4.0)
- Put the `ESSA_2021MMDD.feather` files directly in `data/essa/`
- 29 daily files, about 2.5 GB in total
- Download with `python scripts/download_essa.py`
- Needed first: 2021-09-01, 02, 03 (train), 06 (validation), 07 (test)
- Optional, for the full run: 08 to 20 (train), 05 (validation), 22 to 30 (test)
- There is no file for 2021-09-21, and 2021-09-04 is only 676 kB

## marmara/

Live state vectors over the Marmara region (40-42 N, 27-31 E), recorded every
10 seconds from the OpenSky Network API with `scripts/record_marmara.py`.
One CSV file per UTC day.

## processed/

Cleaned flights on a 10 s grid in SI units, written by `src/preprocess.py`, and
the attacked test flights, written by `src/attacks.py`. Can be rebuilt any time.
