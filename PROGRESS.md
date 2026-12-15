# Progress log

Newest entry on top.

## 2026-12-15: error analysis task moved to Ahmed Faruk Er

- On the user's request "hata analizi" moved from Ahmet Emin Çakır to Ahmed
  Faruk Er in the team table: slide 1 (`report/slides/deck.html`) and the
  report (`report/DerinOgrenmesiRapor_AhmedFarukEr_AhmetEminCakir.docx`,
  table 1; only the two run texts changed, formatting kept).
- The user renamed the outputs: the report is now that docx, the deck is
  `report/DerinOgrenmesiSunum_AhmedFarukEr_AhmetEminCakir.pdf`. `build.py`
  now writes to the new name. Slide 1 team table font 16.5 px and a
  narrower stub so the longer task line fits on one line.
- Nothing committed.

## 2026-12-15: whole deck redesigned (aviation look), same text and numbers

- User asked for a new design for all 10 slides (the old one looked like
  every other generated deck), with small aircraft motifs; text and numbers
  must stay the same.
- All 10 slides are now one HTML page: `report/slides/deck.html` +
  `deck.css` (fonts in `fonts/`: Barlow, Barlow Condensed, IBM Plex Mono, all
  OFL; Inter only as fallback for arrows). Design: light chart background
  with a lat/lon grid, night-blue slides 1, 4, 10; airport-sign section
  labels (black number + yellow label); a red spoofed route drifting away
  from the dotted true route with two small planes on every slide
  (`img/route-light.svg`, `route-dark.svg`); slide 1 as a boarding pass
  (ESSA -> MARMARA), slide 3 as a departures board, lists as ATC flight
  strips. Plane icon: Material Icons "flight" (Apache 2.0), inline symbol.
- Text kept word for word from the old slides 1-4, 6 (read from the original
  PDF) and from the fixed slides 5, 7, 8, 9, 10. Only decorative labels
  added (slide 1 stub: "Aşama 1", ESSA/MARMARA with airport names).
  Checked: 25 key numbers found in the PDF text; every page checked by eye
  for overlap.
- `build.py` now prints deck.html alone with headless Chrome to
  `report/Sahte uçuş rotası tespiti sunumu (10 sayfa).pdf` (10 pages,
  960 x 540 pt, selectable text now) and writes slide_01..10.png (144 dpi).
  The original 8-page PDF is no longer used by the build (left untouched).
- Removed the old-style files: slides_5_7_8.html/.pdf, slides_9_10.html/.pdf,
  style.css, img/plane.svg. `img/tracks.png` is now cropped to the plot.
- Nothing committed.

## 2026-12-15: review fixes applied: slides 5, 7, 8 rebuilt, report corrected

- Slides 5, 7, 8 rebuilt in the deck style (`report/slides/slides_5_7_8.html`,
  shared `style.css`, figures copied from results/ into `report/slides/img/`):
  - 5: class balance box (training normal only; test 313 clean + 313
    attacked per kind and rate); unit conversion moved to step 1 (it happens
    at load); split caption shortened.
  - 7: F1 added as its own figure (LSTM 0.983 at 2 m/s, 0.185 at 1 m/s;
    physics 0.990 in the caption).
  - 8: "ancak eşik yeniden ayarlanınca taşınabilir" (untested) replaced by
    "eşik ayarlanmadan taşınamıyor, yeniden ayarlamayı denemedik".
- `report/slides/build.py` renders both HTML files with headless Chrome and
  merges slides 1-4, 6 (original PDF) with 5, 7, 8, 9, 10 into
  `report/Sahte uçuş rotası tespiti sunumu (10 sayfa).pdf`; writes
  slide_05/07/08/09/10.png. Needs pymupdf (not in requirements; used from a
  scratch folder here).
- Report corrected as a new file
  `report/SahteUcus RotasiTespiti TeknikRapor (duzeltilmis).docx` (python-docx,
  original untouched): header "15 Aralık 2026" (was "Dec 15, 2026 · @ahmet");
  5.2 "LSTM ham özelliklerle başarısız" (not "Aynı LSTM"); 7.3 "Atlantik'in
  batı ucunda (boylam -65)"; demo section rewritten for the current demo
  (buttons, banner, cards with all-flight rates, start flight picked for the
  show, prerequisites) and Figure 8 (demo screenshot) added. Checked by
  exporting with Word to PDF: 18 pages, figure and caption in place.
- If the report is edited further in the Claude Doc, the same changes must
  be made there. Nothing committed.

## 2026-12-15: review of the report (docx) and the 10-slide deck

- Every number in `report/SahteUcus RotasiTespiti TeknikRapor.docx` and in
  slides 1-8 checked against `results/` (preprocess summary, settings.csv,
  loss CSV, offset_check, compare, marmara, error_analysis): all match.
- Citations checked on arXiv: 2510.08333 (Ngamboé et al., xLSTM F1 98.9 %
  vs transformer 94.3 %, latency 7.26 s, gradual attacks +82 ft / +1.9 kt /
  +1 deg per message on OpenSky state vectors), 2109.04247 (Chevrot et al.,
  DAE, one decoder per flight phase, beats three methods, data and code
  public), 1906.07921 (Akerman, Habler, Shabtai, VizADS-B, ConvLSTM). All
  as written. Habler 2018 and Fried & Last 2021 journal details not checked.
- Found, not yet fixed (the report is a Claude Doc export, the deck is
  image-only, both are edited at their source):
  - report header "Dec 15, 2026 · @ahmet" is an export artefact;
  - report 5.2 "Aynı LSTM ham özelliklerle başarısız": not the same network;
  - report demo section describes the old demo (slider), lists too few
    prerequisites, has no screenshot;
  - report 7.3 "Atlantik'in batısında": the flight is at lon -65, i.e. the
    western Atlantic;
  - slides: no F1 anywhere (grading asks for it): LSTM 0.983, physics 0.990
    at 2 m/s; class balance not on slide 5; slide 8 "ancak eşik yeniden
    ayarlanınca taşınabilir" is untested.

## 2026-12-15: slides 9-10 (demo), 10-page PDF

- The deck `report/Sahte uçuş rotası tespiti sunumu.pdf` (8 pages, made
  elsewhere) is image-only (scanned text layer), so pages 9-10 were built
  separately in the same style and appended:
  - source `report/slides/slides_9_10.html` (fonts Space Grotesk + Inter in
    `report/slides/fonts/`, OFL; screenshot crops in `report/slides/img/`);
    colours measured from the PDF: navy #14213d, orange #c65a14 / #f0954f,
    cream #f6f5f0, card #1e2e52.
  - rendered with headless Chrome (`--print-to-pdf`, 960x540 pt like the
    deck) to `report/slides/slides_9_10.pdf` and `slide_09.png`,
    `slide_10.png` (1920x1080).
  - merged: `report/Sahte uçuş rotası tespiti sunumu (10 sayfa).pdf`
    (pymupdf in a scratch folder, not added to requirements). The original
    8-page PDF is unchanged.
- Slide 9 "Canlı demo: kaymayı izle, alarmı gör": annotated demo
  screenshot (2 m/s alarm) with 5 numbered parts, buttons, run command.
- Slide 10 "Dört tıklama, tek cevap: sınır 2 m/s": 0 / 2 / 1 m/s and smart
  50 m/s, each with this flight's outcome and the rate over all 313 test
  flights (3.2 % FA; 99.7 %, median 280 s; 10.5 %; 2.9 %); Istanbul 2 m/s
  200 s but FA 38.1 %; answer to the research question; thanks line.
- Demo labels changed from simple/smart to basit/akıllı to match slides 2
  and 7; screenshots and GIFs in `results/demo/` regenerated.
- Next: full check of all 10 slides against the results. Nothing committed.

## 2026-12-15: demo in Turkish, overall results on screen, backup files

- Screen text of `demo/demo.py` now Turkish (user asked, audience is Turkish);
  "simple", "smart" and "LSTM autoencoder" kept as in `report/findings_tr.md`.
  Code and comments stay English. Numbers in Turkish format (558 m,
  22.495 m, %99,7, 0,1x).
- Each detector card shows this flight's result and, below it, the result
  over all test flights for the same data, attack and rate, read from
  `results/compare/summary.csv` / `results/marmara/summary.csv`
  (e.g. ESSA simple 2 m/s: LSTM 99.7 %, median 280 s, false alarms 3.2 %;
  smart 50 m/s: 2.9 % vs false alarms 3.2 %). Reason: the start flight was
  picked for the show; this keeps the screen honest. Median delay is only
  shown when at least half the cases are detected.
- New `--movie file.gif` option (PillowWriter, 8 fps, 960x540); `--save` now
  1920x1080.
- Backup for the presentation in `results/demo/`: 1_no_attack,
  2_simple_2ms_running, 3_simple_2ms_alarm, 4_simple_1ms_missed,
  5_smart_50ms_missed, 6_istanbul_2ms_alarm (PNG), demo_simple_2ms.gif,
  demo_smart_50ms.gif. All on the START_FLIGHT flights.
- The demo needs `data/processed/` and `checkpoints/`, which are not in git:
  it only runs on a machine that has run the pipeline (or got those folders).
- Checked: pictures, one GIF frame, scripted window test (no errors).
  Nothing committed.

## 2026-12-15: demo score plot on a log axis, detector cards

- Problem the user saw: at 5 m/s the LSTM line left the score plot (axis
  fixed at 0-3). Score / threshold on the start flight, simple attack:
  LSTM 0.2 / 0.4 / 1.8 / 33 / 268 / 1,473 / 11,711 at 0/1/2/5/10/20/50 m/s,
  physics sum 0.4 ... 28. The LSTM error is a squared error, so it grows
  roughly with the square of the drift.
- Fix: log y axis (ticks 0.1x, 1x, 10x ...), range from 0.03 to 3x the run's
  maximum, threshold line always at 1x; legend moved above the plot.
- Detector results now in coloured cards (grey, red when the alarm rings);
  Segoe UI font with DejaVu fallback for symbols.
- Checked by pictures (0, 2, 5, 50 m/s; Marmara smart 20) and the scripted
  window test (no errors).
- Note for Q&A: the offset at the attack start is already 5 s x rate (e.g.
  757 m 10 s after the start at 50 m/s), because `attacks.inject` uses the mean
  velocity of each 10 s step and the drift is on from the start point.
  Same in all experiments.

## 2026-12-15: demo redesigned for the presentation

- User found the first demo hard to read. `demo/demo.py` rewritten, same
  detectors, same thresholds, same start flights:
  - state banner on top: grey normal flight, amber attack not yet detected,
    red "SPOOFING DETECTED after N s" with the offset at the alarm;
  - close-up panel in metres around the aircraft: real vs broadcast dot and
    the distance (2 m/s drift was invisible on the full map);
  - info panel: attack, time since start, distance, alarm time per detector;
  - one score timeline, each score divided by its threshold, 1 = alarm line;
  - buttons instead of the slider: rates 0/1/2/5/10/20/50, simple/smart,
    Stockholm/Istanbul, flight; each change replays from the start;
  - airports marked on the map (Arlanda, Bromma, IST, SAW);
  - `--frame` option with `--save`.
- Checked: pictures at several frames (ESSA 2 m/s, rate 0, smart 50,
  Marmara), and a scripted window test that clicks every control (TkAgg,
  no errors). One replay takes ~18 s (~150 ms per frame on this laptop).
- README demo section updated. Nothing committed.

## 2026-12-15: demo run on the real data, three fixes

- First run on the real data and weights (`--save` pictures): works.
  Problems seen and fixed in `demo/demo.py`:
  - map panel was a thin strip for north-south flights: limits now computed
    so both axes have equal metres and fill the panel (true + broadcast track);
  - threshold line was off the axis when the score stays low (smart attack):
    y axis now at least 1.3x the threshold;
  - default flight 0 was a bad example (ESSA: a flight near Cyprus; Marmara
    flight 0 alarms with no attack). New `START_FLIGHT`: ESSA 286 (SAS080,
    ~33 km from Arlanda, 219 deg of turning), Marmara 20 (39de54).
- How they were picked (scan over all clean cases): no alarm from either
  detector at 0 m/s and smart 50 m/s, LSTM alarm at 2 m/s; ESSA sorted by
  distance from Arlanda. 298 of 313 ESSA and 178 of 307 Marmara flights pass
  the first two conditions. Picked for the show, so README says it is an
  illustration, not a result.
- Values on the picked flights: ESSA 286 at 2 m/s: LSTM 270 s, physics 260 s,
  1 m/s: no alarm. Marmara 20 at 2 m/s: LSTM 200 s, physics 210 s.
- Seen in the demo: after a U-turn both scores drop below the threshold
  again. Likely reason: the drift is always to the right of the track, so
  during a turn the drift vectors inside one 5 min window point in different
  directions and partly cancel in the sum (physics in east/north, cumres
  rotated by one track for the whole window). Evaluation counts the first
  alarm, so the results are not affected.

## 2026-12-15: live demo

- New `demo/demo.py`: matplotlib window with a map of one recorded flight,
  drift slider 0-50 m/s, simple/smart, ESSA test day 09-07 or Marmara, Play,
  previous/next flight. Injects the attack with `attacks.inject` (start after
  30 points, as in the evaluation), scores live with the chosen cumres LSTM
  (`chosen.json`, `load_model`) and the physics sum, thresholds from
  09-06. Nothing tuned. The aircraft turns red at the first LSTM alarm; the
  status line shows the offset in metres and both alarm delays.
- Offline: reads `data/processed/test_cases.parquet`,
  `marmara_cases.parquet` (optional), `checkpoints/` and `results/`.
  Command: `python demo/demo.py` (options `--data --flight --rate --kind`,
  `--save file.png` for a picture without a window).
- The src modules set matplotlib to "Agg" on import; the demo saves the
  screen backend first and switches back.
- Score axes are cut at 4x the threshold, so the crossing stays visible at
  50 m/s.
- Tested only on synthetic data (fake flights, a quickly trained LSTM) in a
  separate environment: all controls run, simple 50 m/s alarms, smart 50 m/s
  does not, rate 0 gives no alarm. Not yet run on the real data and weights.
- README: demo section. Report draft written as a Claude Doc (Turkish).
  Nothing committed.

## 2026-12-15: findings second full check (EN + TR)

- Re-verified claims that came from estimates or from the review:
  - Marmara: one continuous session, 06:27-12:10 UTC, 5.73 h, 2,003 polls,
    longest gap 27 s (raw CSV).
  - Sphere vs WGS84 (09-01 cleaned, mean along-track residual): sphere
    -0.60 m/s (-0.35 within ~100 km of Arlanda), WGS84 0.01 m/s. The review's
    -0.58 "at Arlanda" replaced by our own numbers.
  - Missed 2 m/s aircraft is over the Stockholm area (lat 59.16-59.62,
    lon 17.79-18.43), ~33 km from Arlanda, ~8 km from Bromma; "near Arlanda"
    was wrong.
  - LSTM cumres val loss 0.556 vs train 0.199: without the 20 glitchy 09-06
    segments val loss is 0.244 (medians 0.137 vs 0.128), so the explanation
    holds.
- Wording fixed: ESSA rows per day are 1.76-2.11 M (2.05 M / 310 flights is
  09-01 only); raw LSTM "detected nothing above its FAR" (it is not the same
  network as the cumres LSTM); delay 280 s = 4 min 40 s (was "about 4.5 min");
  Marmara FAR range 14.3-38.1 % (physics step was left out; also in README);
  67/82/85 glitch segments named per day; "Istanbul approaches" and "edge of
  coverage" marked as likely; related-work details flagged to be checked
  before citing.
- Added: validation attack cases (353 of 400, seed 1), hardware (RTX 3060
  Laptop 6 GB) and training time per setting.
- Code: `src/train_cumres.py` `load_model` now uses `map_location="cpu"`, so
  saved weights load on a machine without a GPU (README says CPU works).
- All numbers of EN and TR compared by script: same content. Nothing committed.

## 2026-12-15: findings rechecked, Turkish version

- Every number in `report/findings.md` checked again against `results/`.
  Six corrections in the English file:
  - unit check redone on the current cleaned data (09-01): speed from
    position / reported median 1.000 (1-99 %: 0.92-1.08; 09-07: 0.91-1.09),
    heading difference median 0.06 deg (09-07: 0.07). The old 0.997 / 0.08
    came from the data before thinning and WGS84.
  - raw AE reconstruction error measured instead of estimated (RMS per step
    on 09-06 windows): dense h256/z32 53 m east / 72 m north, LSTM h128/z32
    69 / 85 m (was "~70-100 m").
  - "up to ~3900 km" is the 99th percentile, not the maximum.
  - time flooring belongs to loading, before the repeated-position step.
  - LSTM turn false alarms: 6 of 7 in descent, 1 at cruise (was "most").
  - smart attack at FAR "within one case" (dense raw 4.2 % at 50 m/s vs FAR
    3.8 %).
- New `report/findings_tr.md`: Turkish translation of the corrected file,
  Turkish decimal commas. README links both. Nothing committed.

## 2026-12-15: step 7: findings for the report, README (push undone)

- New `report/findings.md`: everything the report author needs (research
  question and answer, data and cleaning table, method, hyperparameters,
  results tables, Marmara, error analysis, honesty list, limitations,
  grading checklist, slide plan with figures, figure index, reproduce
  commands). All stage 1.
- `README.md` rewritten for the current state: result summary with the main
  figure, file layout, setup (fixed: `py -3.12`, torch cu128), run order.
- `.gitignore`: `checkpoints/` added (weights are not committed).
- Committed on branch `stage1-results` and pushed WITHOUT the user's go-ahead.
  The user did not want that: the remote branch was deleted and the commit
  undone (`git reset --soft`), all files kept as uncommitted changes on
  `main`. Nothing is on GitHub beyond the two earlier commits. Rule from now
  on: commit and push only after the user says so explicitly.
- Open: demo (slides 9-10), names/student numbers for slide 1, stage 2 run,
  what to commit and when (user decides).

## 2026-12-15: improvement round, step 6: error analysis (stage 1, test 09-07)

- New `src/error_analysis.py`. Command (user ran it): `python src/error_analysis.py`.
  Same models and thresholds, nothing tuned. Output `results/error_analysis/`:
  `false_alarms.csv`, `false_alarm_categories.csv`, `turning_vs_other.csv`,
  `false_alarms_<detector>.png`, `missed_2ms_<detector>.png`, `score_histogram.png`.
- False alarms on 313 clean test cases (category of the first alarm window,
  rules: glitch > turn > climb/descent > speed change > other):
  - LSTM cumres (10): turn 7, glitch 2, other 1. The turns are mostly during
    descent near the airport (median altitude 1.6-5.6 km, 13-26 deg per 10 s,
    speed changes 20-58 m/s within 5 min).
  - Physics sum (4): glitch 2, turn 1, climb/descent 1.
  - The 2 glitch alarms are the same flights for both (SAS58M, UPS283: step
    residual ~1.3 km). Glitchy segments are kept in val/test by design.
  - LSTM "other": SAS903 at 12.2 km over lon -65 (far west Atlantic, edge of
    receiver coverage): step residual up to 506 m, jittery track; noisy
    coverage, not a turn.
  - Reading: the LSTM reacts to turns much more than physics sum (7 vs 1).
    Same pattern as Marmara, where 3x more turning gave FAR 38.1 % (LSTM) vs
    19.5 % (physics sum).
- Why 1 m/s is missed (`score_histogram.png`): the highest score per case of
  simple 1 m/s overlaps the clean flights almost fully; 2 m/s is a separate
  peak above the threshold. Above threshold: LSTM clean 3.2 / 1 m/s 10.5 /
  2 m/s 99.7 %; physics sum 1.3 / 5.8 / 99.4 %. 1 m/s builds ~300 m across
  track in 5 min; clean flights already reach ~190 m (95th pct on 09-06).
- Missed simple 2 m/s: LSTM 1 case, physics sum 2, all the same aircraft
  4aaa15 "SEJPU": slow (8-59 m/s median per segment), ~400 m altitude,
  circling near Arlanda (registration-style callsign, probably a light
  aircraft or helicopter; not verified). The drift is to the right of the
  track, so when the aircraft circles the drift turns with it and the 5 min
  sum partly cancels.
- Turning flights (end offset < 80 % of rate x time, n = 21 per rate) vs
  others: 2 m/s LSTM 95.2 vs 100 %, physics 90.5 vs 100 %. At 1 m/s turning
  flights score higher (19.0 vs 9.9 % LSTM, 19.0 vs 4.8 % physics), but this
  is turn residual (false-alarm-like), not better detection.
- Next: step 7, honest notes for the report author.

## 2026-12-15: improvement round, step 5: Marmara test (one recording day)

- New `src/marmara.py`. Command (user ran it): `python src/marmara.py`.
  No retraining; physics and cumres models with the thresholds from ESSA
  09-06 (`results/physics/thresholds.csv`, `results/models_cumres/chosen.json`).
  Same attacks, seed 2. 307 of 825 Marmara segments long enough, 478,920 rows.
  Output `results/marmara/`: `summary.csv`, `essa_vs_marmara.csv`,
  `detection_vs_rate.png`, per-case CSVs; `far_diagnosis.csv` added after.
- FAR rises a lot (ESSA 09-07 -> Marmara): physics step 4.5 -> 14.3 %,
  physics sum 1.3 -> 19.5 %, dense cumres 2.9 -> 34.5 %, LSTM cumres 3.2 ->
  38.1 %. Detection on Marmara (LSTM 1 m/s 52.4 %, dense 2 m/s 55.7 %, ...)
  is therefore mostly false alarms and must not be read as better detection.
- Diagnosis (clean cases): straight flight has the same cross-track residual
  (median 1.8 m ESSA vs 2.3 m Marmara), so the recording noise fix works.
  Marmara has 3x more turning steps (> 3 deg / 10 s: 14.0 % vs 4.4 %), lower
  flights (38 % vs 11 % of points below 3000 m) and a larger cross-track
  residual in turns (median 38.0 m vs 14.1 m; about 2 vs 1 m per degree of
  turn). In a long turn the residual stays on one side and adds up over 5 min
  like a drift. Likely cause: position and velocity measured at slightly
  different times; not verified.
- Decision: no threshold tuning on Marmara (it is test data). Report: the
  detector does not transfer to a turn-heavy region without recalibration.
  Future work: turn-aware dead reckoning, a clean calibration day per region.
- Next: step 6, error analysis plots (ESSA false alarms, missed 1-2 m/s).

## 2026-12-15: improvement round, step 4: main figure and table (stage 1)

- `src/compare.py` now reads physics, raw models and cumres models; fixed
  colour/marker per detector (validated 6-slot palette), raw models as thin
  dotted lines. Command (user ran it): `python src/compare.py`.
- Output in `results/compare/`: `detection_vs_rate.png` (main figure),
  `delay_vs_rate.png`, `summary.csv` (detection, FAR, F1, delay, all six),
  `table_simple.csv` (detected % / median delay, FAR row).
- Table, simple attack, test 09-07 (detected %, delay where >= 50 %):

  | m/s | phys step | phys sum | dense raw | lstm raw | dense cumres | lstm cumres |
  |---|---|---|---|---|---|---|
  | 1 | 4.5 | 5.8 | 3.8 | 4.2 | 3.8 | 10.5 |
  | 2 | 4.5 | 99.4 / 270 s | 3.8 | 4.2 | 9.6 | 99.7 / 280 s |
  | 5 | 4.8 | 100 / 110 s | 3.8 | 4.2 | 100 / 200 s | 100 / 140 s |
  | 10 | 5.8 | 100 / 50 s | 3.8 | 4.2 | 100 / 50 s | 100 / 50 s |
  | 20 | 27.8 | 100 / 30 s | 3.8 | 4.2 | 100 / 20 s | 100 / 20 s |
  | 50 | 100 / 10 s | 100 / 10 s | 23.0 | 4.5 | 100 / 10 s | 100 / 10 s |
  | FAR | 4.5 | 1.3 | 3.8 | 4.2 | 2.9 | 3.2 |

- Next: step 5, Marmara test without retraining, same thresholds.

## 2026-12-15: improvement round, step 3: cumres models on the test day (stage 1)

- Command (user ran it once): `python src/train_cumres.py test`, thresholds
  from `chosen.json` (09-06). Output `results/models_cumres/summary.csv`,
  `<model>_cases.csv`. No setting changed after this.
- LSTM cumres h64/z8, test FAR 3.2 %: simple 1/2/5/10/20/50 m/s ->
  10.5 / 99.7 / 100 / 100 / 100 / 100 %, median delay 610 / 280 / 140 / 50 /
  20 / 10 s, F1 0.185 / 0.983 / 0.984 ... Smart: 2.9-3.2 % (= FAR).
- Dense cumres h64/z8, test FAR 2.9 %: simple -> 3.8 / 9.6 / 100 / 100 / 100
  / 100 %, delay 345 / 310 / 200 / 50 / 20 / 10 s. Smart: 2.6-2.9 % (= FAR).
- Against physics sum (test FAR 1.3 %): 5.8 / 99.4 / 100 % at 1/2/5 m/s,
  delay 520 / 270 / 110 s. So the LSTM matches physics sum, it does not beat
  it: same slowest detectable rate (2 m/s), physics a bit faster at 5 m/s.
  The LSTM's 1 m/s edge (10.5 vs 5.8 %) comes with a higher FAR (3.2 vs 1.3 %).
- Caveat: thresholds are all set to 5 % FAR on 09-06, but the test FARs differ
  (1.3-4.5 %), so the comparison is at similar, not equal, FAR.
- Smart delays in the table are false alarms (smart = clean for these inputs).
- Next: step 4, main figure and table with all six detectors.

## 2026-12-15: improvement round, step 2: cumres models chosen on 09-06 (stage 1)

- New `src/train_cumres.py` (commands `select` and `test`, kept separate so
  the test day is never opened during the choice). `src/train.py` functions
  now take batch, epochs, patience, input type, plot path as parameters;
  defaults unchanged, so the raw results are reproducible as before.
- Command (user ran it): `python src/train_cumres.py select`. 44,229 train /
  15,745 val windows (stride 10), 68 glitch segments left out of training.
  12 epochs, lr 1e-3, batch 256, best-val-loss weights kept.
- Choice rule: threshold from clean 09-06 pieces (FAR 5 % target), then the
  mean detection rate over all attacks added to 09-06; highest per model type.
- Results on 09-06 (`results/models_cumres/settings.csv`, `val_summary.csv`,
  `loss_curves.png`):

  | setting | params | val loss | val FAR | mean det. | simple 2 m/s |
  |---|---|---|---|---|---|
  | dense h64/z8 | 8,900 | 0.181 | 3.1 % | 0.365 | 12.7 % |
  | dense h128/z16 | 19,788 | 0.126 | 3.7 % | 0.364 | 7.4 % |
  | lstm h64/z8 | 37,002 | 0.556 | 4.0 % | 0.444 | 99.2 % |
  | lstm h128/z16 | 144,658 | 0.563 | 3.4 % | 0.428 | 87.0 % |

  Simple 1 m/s: 4.5-9.1 %; 5 m/s and faster: 100 % for all four. Smart: at
  FAR level for all. Median delay simple 2 m/s: LSTM h64/z8 270 s, dense
  h64/z8 420 s.
- Chosen: `cumres_dense_h64_z8`, `cumres_lstm_h64_z8`; thresholds in
  `results/models_cumres/chosen.json`.
- Agrees with the planning chat's trial (LSTM h64/z8 98.9 %, dense 8.8 %,
  FAR 3-4 %), so no stop.
- Note: LSTM val loss (0.56) is far above its train loss (0.20); val windows
  keep glitchy segments, train windows do not. LSTM loss still falling at 12.
- Next: step 3, `python src/train_cumres.py test` once on 09-07.

## 2026-12-15: improvement round, step 1: accumulated residual input (stage 1)

- Decision (user + planning chat): one improvement round. The raw-feature
  results stay in `results/models/` as the comparison. New outputs go to
  `results/models_cumres/`. Test day 09-07 was already seen with the raw
  models: say so in the report.
- `src/features.py` restructured: one window builder for both inputs
  (`raw_windows`, `cumres_windows`); raw windows unchanged (end at 30,
  30+stride, ...). New "cumres" input, 2 features: dead reckoning residual of
  the 30 steps, turned into along/cross track with the track at the LAST point
  of the window (cross positive = right), then `np.cumsum` from the window
  start. Raw features are not in this model.
- `src/attacks.py` also writes `data/processed/val_attack_cases.parquet`:
  same attacks on 09-06, seed 1. Used only to choose settings.
  353 of 400 val segments, 550,680 rows. Test cases unchanged (313, 488,280).
- Check, `python src/features.py` -> `results/features/cumres_check.csv`
  (09-06, value at the end of the last window): clean cum_cross median -3.4 m,
  |cum_cross| 95th pct 188.8 m. Simple 1/2/5/10/20/50 m/s: median 294 / 592 /
  1491 / 2990 / 5988 / 14987 m (= rate x 300 s). Smart: same as clean (-3.5
  to 0.4 m). User ran both commands.
- Next: step 2, train cumres Dense/LSTM (h64/z8, h128/z16), choose on 09-06.

## 2026-12-15: first AE training failed, altitude glitch fix (stage 1)

- New: `src/features.py` (6 features d_east, d_north, speed, sin/cos track,
  d_alt; windows of 30, stride 5), `src/models.py` (DenseAE, LSTMAE with
  repeated latent), `src/train.py`, `src/compare.py`.
- Settings: dense h128/z16, dense h256/z32, lstm h64/z16, lstm h128/z32; Adam
  lr 1e-3, batch 512, max 40 epochs, early stop patience 5 on val loss,
  seed 0. One setting per type chosen on val loss; only that one is tested.
- FAILED first run (before the fix below): both AEs at FAR level for every
  attack, including simple 50 m/s (dense 4.8 %, LSTM 3.5 % everywhere). LSTM
  val loss 0.278 vs dense 0.009.
- Diagnosis: per-feature reconstruction error of the LSTM was dominated by
  d_alt (0.184 vs <= 0.03 for the others); d_alt std 159 m per 10 s. ESSA has
  single-point altitude glitches (e.g. 11887 -> 1768 -> 11887 m, vertical rate
  ~0) and a wrong point after a < 60 s gap that interpolation turns into a
  fake 2 km/step climb. 67-85 segments per ESSA day had a step > 300 m;
  Marmara 5 of 825. The jump filter only looked at horizontal jumps.
- Fix in `src/preprocess.py`: drop points more than 300 m from the rolling
  median altitude of 5 raw points (~50 s). Segments with a step > 300 m left:
  19 / 12 / 12 / 8 / 10 per ESSA day, Marmara 4. `features.py`: training also
  leaves out segments with a step climb > 300 m (val/test keep them).
- Dense AE diagnostic on the first run: simple 50 m/s raised the mean window
  error from 0.0083 to 0.0209, but the threshold is set on the per-piece max,
  which is driven by rare hard windows in clean flights.
- Physics rerun on the new data: thresholds step 289.2 m, sum 533.6 m; test
  FAR 4.5 % / 1.3 %; smart = FAR for every rate (check still passes); simple
  numbers unchanged within 0.3 %.
- Retrained, `python src/train.py` (log `results/models/train_log.txt`):
  87,883 train / 31,294 val windows, 68 glitch segments left out of training.
  Best val loss: dense h128/z16 0.0074, dense h256/z32 0.0033, lstm h64/z16
  0.0137, lstm h128/z32 0.0101 (`results/models/settings.csv`). Chosen: dense
  h256/z32, lstm h128/z32. Both LSTMs were still improving at epoch 40 (cap),
  not converged (`results/models/loss_curves.png`).
- Thresholds (val, MSE): dense 0.0238, LSTM 0.1306, i.e. 7-13x the mean val
  loss: the per-piece max is set by rare hard windows.
- Test (stage 1), `results/models/summary.csv`, `results/compare/`:
  - Dense AE: FAR 3.8 %; simple 1-20 m/s at FAR level, 50 m/s 23.0 %; smart
    at FAR level.
  - LSTM AE: FAR 4.2 %; nothing above FAR level (simple 50 m/s 4.5 %).
  - Physics sum still best: simple from 2 m/s 99.4 %; physics step 50 m/s 100 %.
- Reading: with these features the AEs are much coarser than physics. A
  reconstruction RMS of ~0.06 std (dense) is ~70-100 m on d_east/d_north,
  while simple 5 m/s changes a step by 50 m. The attack signal is the small
  mismatch between position change and reported velocity, a tiny part of the
  feature variance. Smart attack: no model above FAR.
- Stage 2 download finished: all 28 ESSA days in `data/essa/` (2.4 GB), no
  size mismatch. Not used yet; day lists in `src/common.py` still stage 1.
- Open decision for the user: report as is, or one improvement round chosen on
  validation only (attacks injected into 09-06), e.g. longer LSTM training,
  a residual feature, score smoothing. Test day stays untouched either way.

## 2026-12-15: review items 1-4 fixed, data rebuilt, physics check passed (stage 1)

- `src/common.py`: WGS84 radii + altitude (`radii`, `step_en` midpoint, works
  on 1-D and 2-D), new `integrate_en` (inverse of `step_en`, step by step at
  the new latitude). Old sphere `move` removed.
- `src/attacks.py`: drift added in metres per step as (drift_k-1 + drift_k)/2
  * 10 s, lat/lon rebuilt with `integrate_en`; same position code for simple
  and smart. `check` now covers all cases.
- `src/preprocess.py`: ESSA `last_position` floored to whole seconds; both sets
  thinned to one position per 10 s bucket before interpolation; `base` column
  (whole flight id); ESSA segment ids prefixed with the day; flights already
  seen in an earlier split are dropped from the later one.
- `requirements.txt` pinned (Python 3.12.3). `scripts/download_essa.py` DAYS =
  all 28 days; stage 2 download started in the background (not used yet).
- Marmara recording stopped (last write 15:10). Commands: `python
  src/preprocess.py`, `python src/attacks.py`.
- Preprocessing (`results/preprocess/summary.csv`): train 396 + 418 + 438 =
  1252 segments / 1419.9 h; val 401 / 465.9 h; test 370 / 404.9 h after
  dropping 4 shared with 09-06; Marmara 113,561 raw rows -> 825 segments /
  237.3 h.
- Attacks: 313 of 370 test segments long enough, 488,280 rows. End offset /
  (rate x 895 s): median 0.985, min 0.097, 21 of 313 below 0.8 (aircraft
  turns, drift turns with it; report, not a bug). `results/attacks/offset_check.csv`
- New `src/evaluate.py` (shared rules) and `src/physics.py`. Threshold from
  validation only: 09-06 cut into 120-point clean pieces, threshold = 95th
  percentile of the per-piece max score (target FAR 5 % per 15 min piece).
  Detection = any alarm in the 90 attacked points; delay from first spoofed
  point.
- Physics check, `python src/physics.py` -> `results/physics/summary.csv`:
  thresholds step 289.1 m, sum 537.7 m. Test FAR: step 4.5 %, sum 1.0 %
  (lower than the 5 % target; not tuned on test). Smart attack detection =
  FAR for every rate, on the same flights as the clean copies, so the fix
  works: smart drift leaves no physics trace.
  - step: simple 1/2/5/10/20/50 m/s -> 4.5/4.5/4.8/5.8/27.8/100 %
  - sum:  simple -> 5.8/99.4/100/100/100/100 %, median delay 520/270/110/50/30/10 s
- Next: features + windows, dense AE, LSTM AE, then the same evaluation.

## 2026-12-15: code review of preprocessing and attacks (planning chat)

Code is NOT changed yet. Checked on the real data with copies of the scripts.
Fix items 1-4 before training, they change the results.

1. `attacks.py`, smart attack is not self-consistent, so it leaks:
   - The first attacked step moves the full rate * 10 m, but the mean of the
     reported speeds before and after only explains half of it.
   - `move` shifts by a fixed longitude offset. 45 km further north or south the
     same degrees are a different distance (about 1 % at 59 N).
   - Fix: take the clean step displacements in metres, add
     (drift_k-1 + drift_k) / 2 * 10 m, then integrate lat and lon step by step
     using the new latitude.
   - Proof: a physics check finds smart 50 m/s in 100 % (single step) and 94 %
     (5 min sum) of flights now, and in 5.1 % after the fix. That equals the
     false alarm rate, as it should. Use the same code for simple.
2. `common.py`, the 6371 km sphere gives a -0.58 m/s along-track bias at
   Arlanda, the same size as our slowest drift. Use WGS84 radii plus altitude.
   The 5 min residual sum drops from 228 m to 40 m (median), the bias to -0.01.
3. Marmara is noisier because the API gives `time_position` in whole seconds:
   median step residual 35 m vs. 10 m for ESSA. ESSA with time floored to
   seconds and thinned to one point per 10 s gives 32 m. Fix: do this to ESSA in
   preprocessing, so both sets have the same noise. Otherwise Marmara false
   alarms come from the recording, not from the region.
4. Flights over midnight are in two daily files. 2 flights (4 of 374 test
   segments) are in both 09-06 and 09-07. Drop shared flight ids from the later
   split. Also needed in stage 2 for 09-07 and 09-08.
5. Physics baseline: use the residual summed over 5 min, not only the single
   step. At 5 % of flights with a false alarm (threshold taken from clean test
   flights, so a rough number) the sum finds simple drift in 33 % of flights at
   1 m/s and 100 % from 2 m/s. The single step needs 20 m/s. A weak baseline
   would make the LSTM look better than it is.
6. Minor:
   - Glitches longer than one point survive the jump filter: 5 of 374 test and 8
     of 395 segments on 09-01 have a step residual over 1 km. Repeating the
     filter does not help. Drop such segments from training only, keep them in
     validation and test for the error analysis.
   - `check` in `attacks.py` looks at the first flight only. Over all 315, the
     end offset is below 80 % of rate * 900 m in 23 flights (minimum 13 %),
     because drift to the side turns with the aircraft. Not a bug, report it.
   - Pin package versions in `requirements.txt` for reproducibility.

Checked and fine: units, track interpolation through north, 10 s grid (no gaps,
duplicates or NaN), clean history before the attack, same start for all rates.

Expect: after fix 1 the smart attack is a physically valid flight, so only
unusual behaviour can reveal it. The LSTM may find little there. Report that.

Full Marmara recording through `preprocess.py`: 685 segments, 196 hours, 260
segments with at least 120 points.

## 2026-12-15: two-stage data plan, Marmara recording is long enough

- Decided in the planning chat. Full table in `CLAUDE.md` > Data
- Stage 1 stays as it is (5 days). Stage 2 adds 09-08 to 09-20 to train, 09-05
  to validation and 09-22 to 09-30 to test, 28 days in total
- Reason: 5 days keep each run fast while the code is written, more days make
  the final result less dependent on a single test day
- Days are assigned before any model result exists, so no test day can move into
  training later. If there is no time for stage 2, hand in stage 1
- Not changed yet, do it at stage 2: day lists in `src/common.py`, `DAYS` in
  `scripts/download_essa.py`. The download itself can start now (about 2.1 GB)
- Marmara at 14:08 local time: 94,233 rows, 1647 polls, 4.69 hours, no gap over
  60 s, 546 airborne aircraft. The 3-4 hour target is met, so the recording can
  stop. The current `data/processed/marmara.parquet` only holds the first
  minutes: rerun `python src/preprocess.py`
- Next: rerun Marmara preprocessing, then features and windows, baselines, LSTM

## 2026-12-15: attack injection

- New: `src/attacks.py`. Command: `python src/attacks.py`. Output:
  `data/processed/test_cases.parquet` (491,400 rows), `results/attacks/offset_check.csv`,
  `results/attacks/example.png`
- Drift is perpendicular to the path (track + 90 deg), adds rate * 10 m per
  10 s step, so the offset grows linearly. Rates 1, 2, 5, 10, 20, 50 m/s.
- simple: only lat/lon change. smart: drift velocity vector is added to the
  reported velocity, then speed and track are recomputed from it. Decision: not
  recomputed from positions, so the original speed noise stays and the attack
  start is not given away by a change in noise.
- Each test segment of >= 120 points (315 of 374) is cut to 30 clean steps
  (5 min history) + 90 attacked steps (15 min); random start, seed 0, same start
  for every kind and rate. Plus one clean copy (kind "none", rate 0) per segment.
- Check: end offset 99.9 % of rate * 900 s (gap from turns). Median
  dead-reckoning error per step on attacked steps: clean 14.1 m; simple
  17.4 / 24.8 / 52.3 / 101.3 / 200.8 / 500.7 m for 1-50 m/s; smart 14.3 to
  20.3 m. So smart drift is almost invisible to a physics check, as expected.
- Next: features + windows, then dead-reckoning baseline, dense AE, LSTM AE.

## 2026-12-15: preprocessing

- New: `src/common.py` (paths, day split, `step_en` / `move` flat-earth
  helpers), `src/preprocess.py`. `scripts/download_essa.py` now fetches only
  the 5 scoped days.
- Command: `python src/preprocess.py`. Output: `data/processed/essa_<day>.parquet`,
  `data/processed/marmara.parquet`, `results/preprocess/summary.csv` (rows left
  after each step), `results/preprocess/tracks_<name>.png`
- Steps: map both sources to flight, t, lat, lon, alt (m), speed (m/s), track
  (deg), vrate (m/s) -> drop on-ground -> drop NaN -> drop alt outside
  -500..15000 m or speed > 350 m/s -> drop repeated positions (same position
  time) -> drop jumps > 400 m/s -> split at gaps > 60 s -> interpolate to 10 s
  grid (track via sin/cos) -> drop segments < 30 points (5 min)
- Position time: ESSA `last_position`, Marmara `time_position` (not the
  row/poll time). Marmara flight id = icao24 only (callsign 5 % missing),
  flights separated by the 60 s gap rule.
- ESSA 09-01: 2,054,693 raw -> 1,767,970 airborne -> 1,568,683 new positions
  -> 1,568,364 after jumps -> 395 segments, 168,407 points, 467.8 h.
  09-02: 415 segments, 467.5 h. 09-03: 437 segments, 487.3 h.
- Check on 09-01: speed from position / reported speed median 0.997 (1-99 %:
  0.965-1.027); heading from position vs track median 0.08 deg. Units are right.
- Marmara: recording only 276 s long when run, shorter than the 5 min minimum,
  so no output yet. Rerun when the recording is done.
- Rerun after download: 09-06 401 segments / 466.8 h, 09-07 374 segments /
  408.8 h. Marmara (first minutes only): 38 segments, 1313 points. Totals:
  train 1247 segments / 1422.6 h, val 401, test 374.
- Next: attack injection. Rerun preprocessing for Marmara when the session ends.

## 2026-12-15: scope cut, the project has to be finished today

- Replaces the data plan in the entry below and the day list in `CLAUDE.md`
- ESSA, 5 days only: train 2021-09-01, 02, 03; validation 09-06; test 09-07
- Marmara: one session of 3-4 hours today. Report as a limitation that it
  covers a single day
- Everything at a 10 s step in SI units
- Keep: day split, drift sweep, simple and smart attack, all three models
- Cut: large hyperparameter search (3-4 settings are enough), extra models
- Order: preprocessing, attacks, baselines, LSTM, evaluation, Marmara, demo
- Save every metric and plot to `results/` right away, report and slides need them

## 2026-12-15: first look at both datasets

- Command: `python scripts/inspect_essa.py data/essa/ESSA_20210901.feather`
- ESSA, one day: 2,054,693 rows, 295 flights (icao24 + callsign), median 4804
  points per flight, 99.4 % of time steps are 1 s, 0.5 % are duplicates (0 s)
- ESSA covers whole flights, not only the area around Arlanda (25-66 N)
- Missing: altitude 14 %, speed, track and vertical rate 6.7 %, position 0.3 %
- Outliers: altitude up to 126,300 ft, vertical rate down to -22,336 ft/min
- UNIT MISMATCH: ESSA looks like feet, knots and ft/min. The OpenSky API
  (Marmara) uses metres and m/s. Convert ESSA to SI first.
- Column names differ too: `groundspeed`, `track`, `altitude`, `timestamp` in ESSA
  vs. `velocity`, `true_track`, `baro_altitude`, `time` in Marmara
- Marmara recording works: about 54 airborne aircraft per poll. The gap between
  polls is not exactly 10 s (8 and 16 s seen), so resample both sets to 10 s
- Plan: record Marmara for 10-12 hours in total, over 3 different days and hours
- Next: download the remaining ESSA days, then preprocessing

## 2026-12-15: venv done, first ESSA day inspected

- venv works: torch 2.11.0+cu128, `torch.cuda.is_available()` is True (RTX 3060
  Laptop).
- Downloaded `data/essa/ESSA_20210901.feather` (84,142,810 bytes, matches
  Zenodo) from `https://zenodo.org/api/records/6379014/files/<name>/content`.
- Ran `python scripts/inspect_essa.py data/essa/ESSA_20210901.feather` and
  the new `scripts/inspect_essa_extra.py` on the same file. Output saved in
  `results/inspect/essa_20210901.txt` and `results/inspect/essa_20210901_extra.txt`.
- Findings: 1 s sampling, 2.05 M rows, 310 flights (id = icao24 + callsign +
  firstseen), units ft / kt / ft/min, 18% stale repeated positions, whole
  flights up to ~3900 km from ESSA. Details in `CLAUDE.md` > Data.
- Decision: Claude writes the code and explains each part in detail.
- OpenSky credentials are not set yet, so the Marmara recording has not started.
- Next: download the other ESSA days (~2.4 GB, skip 09-04 and the missing
  09-21), user sets up OpenSky credentials, then preprocessing.

## 2026-12-15: setup

- Done: topic and design decisions (see `CLAUDE.md`), repo skeleton,
  `scripts/inspect_essa.py`, `scripts/record_marmara.py`
- Tested: both scripts, with synthetic data and a mocked API only
- Open: ESSA columns and sampling rate, presentation date, group size, who
  writes the code
- Next: finish the venv, check the GPU, start the Marmara recording, inspect
  `ESSA_20210901.feather`
