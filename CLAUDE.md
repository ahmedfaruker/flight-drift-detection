# Project handoff

Term project for a Deep Learning course: detecting spoofed flight paths in ADS-B
data with an LSTM autoencoder. Planning happened in another chat; this file
carries over the decisions.

## Working with the user

- Reply in Turkish, briefly. Code, comments and file content are in English.
- Windows, PowerShell, venv in `.venv`. GPU: RTX 3060 with 6 GB VRAM, 32 GB RAM.
- Claude writes the code (decided 2026-12-15). After each piece, explain in
  Turkish, in detail, what it does and why, so he can defend it in the Q&A.
- He must be able to explain every part in the Q&A, so keep the code simple.
- Never print or commit `OPENSKY_ID` / `OPENSKY_SECRET`.

## Research question

What is the slowest position drift an LSTM autoencoder can detect, and how many
seconds does it need to raise the alarm?

Why it is original enough: the closest paper found (arXiv 2510.08333, xLSTM vs.
transformer on OpenSky data) injects gradual attacks at one fixed rate only
(82 ft, 1.9 knots or 1 degree per message). We sweep the drift rate and measure
where detection breaks down. The literature scan was quick, so do not claim
"first" or "never done before" without a deeper search.

Other related work: Habler et al. (LSTM autoencoder on flight tracking data),
Chevrot et al. 2021 (DAE, arXiv 2109.04247).

## Data

| Set | Use | Source |
|---|---|---|
| `data/essa/` | train, validation, test | Zenodo 6379014, Stockholm Arlanda, Sept 2021 |
| `data/marmara/` | test on another region | recorded with `scripts/record_marmara.py` |

- ESSA format, verified on 2021-09-01 (output in `results/inspect/`):
  - OpenSky state vectors, one row per second per aircraft, 2.05 M rows, 21 cols.
  - Units: `altitude`/`geoaltitude` ft, `groundspeed` kt, `vertical_rate`
    ft/min, `track` deg. Convert to SI in preprocessing.
  - Flight id = (`icao24`, `callsign`, `firstseen`): 310 flights that day
    (icao24 + callsign alone merges some into 295). Every flight departs from
    or arrives at ESSA.
  - 18% of rows repeat the previous position (`last_position` unchanged).
    Keep only rows with a new position before resampling to 10 s.
  - Whole flights, not only the airport area: median 457 km from ESSA, up to
    ~3900 km. 14% of rows are on the ground.
- Time limit (2026-12-15): the project must finish today, so ESSA is used in two
  stages. The day assignment is fixed now and must not change later:

  | Split | Stage 1, quick (5 days) | Stage 2 adds (if time allows) |
  |---|---|---|
  | Train | 09-01, 02, 03 | 09-08 to 09-20 |
  | Validation | 09-06 | 09-05 |
  | Test | 09-07 | 09-22 to 09-30 |

  - Stage 1: write and debug everything with the 5 days. This alone is a valid
    result to hand in.
  - Stage 2: download the other days in the background, then rerun the same code
    once on all 28 days. Only the day lists in `src/common.py` and
    `scripts/download_essa.py` change.
  - Choose hyperparameters and the threshold method on validation days only, and
    freeze them before looking at stage 2 test results.
  - Always state in results, report and slides which stage a number comes from.
- Marmara is one session on one day; report that as a limitation.
- Marmara is polled about every 10 s (8-16 s seen). `src/preprocess.py` puts
  both sets on the same 10 s grid in SI units.
- The API only reaches 1 hour back, so Marmara data must be recorded live.
- `inspect_essa.py` and `record_marmara.py` both work on real data.

## Design decisions

1. **Split by day**, not by window, so one flight never lands in two splits.
2. **Relative features only**: position change in metres, speed, track (as sin
   and cos), altitude change. No raw latitude or longitude, otherwise the model
   memorises Stockholm and cannot transfer to Marmara.
3. **Train on normal flights only.** Fit the scaler on the training days. Set the
   alarm threshold on the validation days, never on the test days.
4. **Attacks**, added to test flights at a known start time, with lateral drift
   of 1, 2, 5, 10, 20 and 50 m/s:
   - *simple*: only the position drifts, speed and track stay as they were
   - *smart*: speed and track are recomputed to match the drifted position
5. **Models**: dead reckoning residual (physics baseline, no learning), dense
   autoencoder, LSTM autoencoder.
6. **Metrics**: F1, false alarm rate, detection delay in seconds, and detection
   rate against drift rate (the main figure). Compare models at the same false
   alarm rate.

Expected, and fine to report honestly: the physics baseline may beat the LSTM on
the simple attack, and very slow smart drift may never be detected. Do not tune
on the test set to hide either result.

## Deliverables

- At most 10 slides, in this order: problem (1-2), related work (3-4), our
  solution (5-6), results (7-8), demo (9-10). Names, student numbers and task
  split go on the first slide.
- Live demo: map with a drift rate control and an alarm. It must run on recorded
  flights, without internet.
- Technical report in `report/`, and a reproducible repo.
- Needed for grading: data analysis and cleaning, hyperparameters, loss curves,
  error analysis, and a reason for choosing the LSTM.
- Presentation is in week 14. Exact date and group size: ask the user.

## Status

- [x] Repo skeleton, inspection script, recording script
- [x] venv and dependencies (torch 2.11 cu128, GPU visible)
- [x] Marmara recording running
- [x] `ESSA_20210901.feather` downloaded and inspected
- [x] Remaining ESSA days downloaded (only the 5 scoped days)
- [x] Preprocessing (all 5 ESSA days; rerun for Marmara when recording ends)
- [x] Attack injection (`src/attacks.py`, test day only)
- [x] Fix review items 1-4 (`PROGRESS.md`, code review), rerun preprocessing and attacks
- [x] Marmara recording stopped, preprocessing rerun for it
- [x] Baselines, then LSTM autoencoder (stage 1 trained; AEs weak, see PROGRESS)
- [x] Evaluation and error analysis (stage 1; cumres round, Marmara, `results/error_analysis/`)
- [ ] Stage 2: remaining ESSA days downloaded (done, 28 files), one full rerun
- [x] Demo (`demo/demo.py`, matplotlib window, offline)
- [x] Report draft (Claude Doc, Turkish, from `report/findings_tr.md`)
- [x] Slides 9-10 (demo) added: `report/slides/`, 10-page PDF in `report/`
- [x] Full check of report and slides; fixes in slides 5, 7, 8 and in the corrected docx
- [x] Whole deck redesigned in one file (`report/slides/deck.html`, build with `build.py`), same text

Keep this list up to date.

## Progress log

The user also asks questions about this project in a separate Claude chat. That
chat can read this folder but not this conversation, so `PROGRESS.md` is how it
knows what happened. Read it at the start of a session. Add an entry after each
finished step, and before the session ends:

- what was done and which files changed
- results with real numbers, the command that produced them, and where the
  output is saved
- decisions and the reason for each, above all when they differ from this file
- errors that took time to solve, and the fix
- open questions and the next step

Newest entry on top, short bullets, in English. Write down failed experiments
too. Never log secrets. If a design decision changes, update this file as well.
Save metrics as CSV or JSON and plots as PNG in `results/`, not only in the
terminal.
