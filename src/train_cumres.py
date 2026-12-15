"""Improvement round: Dense and LSTM autoencoders on the accumulated residual
input ("cumres", see features.py). The raw-feature models of train.py stay as
the comparison.

Two separate commands, so the test day cannot leak into the choice:

    python src/train_cumres.py select
        Trains every setting, then chooses one per model type on the
        validation day 09-06 only: alarm threshold from its clean pieces
        (evaluate.py), then the detection rate on the attacks added to the
        same day (val_attack_cases.parquet). Saves weights, thresholds and
        the choice in results/models_cumres/.

    python src/train_cumres.py test
        Runs the chosen models once on the test day 09-07, with the saved
        thresholds. No setting is changed after this.
"""
import json
import sys

import numpy as np
import pandas as pd
import torch

from common import PROCESSED, RESULTS, ROOT, TRAIN_DAYS, VAL_DAYS
from evaluate import WIN, detect, summarize, threshold, to_blocks, val_cases
from features import FEATURE_SETS, segment_windows
from models import MODELS
from train import plot_losses, score_cases, train_one

INPUTS = "cumres"
SETTINGS = [
    ("dense", {"hidden": 64, "latent": 8}),
    ("dense", {"hidden": 128, "latent": 16}),
    ("lstm", {"hidden": 64, "latent": 8}),
    ("lstm", {"hidden": 128, "latent": 16}),
]
EPOCHS = 12      # as in the planning chat's trial on 09-06
BATCH = 256
STRIDE = 10      # training windows every 100 s
PREFIX = "cumres_"
OUT = RESULTS / "models_cumres"
CKPT = ROOT / "checkpoints"


def load_scaler():
    sc = json.load(open(OUT / "scaler.json"))
    return np.array(sc["mean"], np.float32), np.array(sc["std"], np.float32)


def load_model(name):
    info = pd.read_csv(OUT / "settings.csv").set_index("model").loc[name]
    model = MODELS[info.kind](len(FEATURE_SETS[INPUTS]), WIN,
                              hidden=int(info.hidden), latent=int(info.latent))
    model.load_state_dict(torch.load(CKPT / f"{name}.pt", map_location="cpu"))
    return model.to("cuda" if torch.cuda.is_available() else "cpu")


def select():
    OUT.mkdir(parents=True, exist_ok=True)
    CKPT.mkdir(exist_ok=True)

    # Windows and scaler: training days only
    x_train, dropped = segment_windows(TRAIN_DAYS, STRIDE, True, INPUTS)
    x_val, _ = segment_windows(VAL_DAYS, STRIDE, False, INPUTS)
    flat = x_train.reshape(-1, x_train.shape[-1])
    mean, std = flat.mean(axis=0), flat.std(axis=0)
    x_train, x_val = (x_train - mean) / std, (x_val - mean) / std
    json.dump({"features": FEATURE_SETS[INPUTS], "mean": mean.tolist(),
               "std": std.tolist(), "train_windows": len(x_train),
               "val_windows": len(x_val), "train_segments_dropped_glitch": dropped},
              open(OUT / "scaler.json", "w"), indent=1)
    print(f"train windows {len(x_train)}, val windows {len(x_val)}, "
          f"glitch segments left out of training: {dropped}")

    val_clean, _ = to_blocks(val_cases())
    val_att, val_info = to_blocks(pd.read_parquet(PROCESSED / "val_attack_cases.parquet"))

    infos, histories, val_rows = [], {}, []
    for kind, size in SETTINGS:
        model, hist, info = train_one(kind, size, x_train, x_val, epochs=EPOCHS,
                                      batch=BATCH, patience=EPOCHS, prefix=PREFIX)
        name = info["model"]
        histories[name] = hist
        hist.to_csv(OUT / f"loss_{name}.csv", index=False)
        torch.save(model.state_dict(), CKPT / f"{name}.pt")

        # Threshold from clean 09-06 pieces, detection on attacks on 09-06
        thr = threshold(score_cases(model, val_clean, mean, std, INPUTS))
        per_case = detect(score_cases(model, val_att, mean, std, INPUTS), val_info, thr)
        res = summarize(per_case, name)
        attacked = per_case[per_case.kind != "none"]
        info["threshold"] = thr
        info["val_far"] = res.far.iat[0]
        info["val_mean_detection"] = attacked.detected.mean()
        info["val_simple_2ms"] = res.query("kind == 'simple' and rate == 2").detection_rate.iat[0]
        infos.append(info)
        val_rows.append(res)

    infos = pd.DataFrame(infos)
    infos.to_csv(OUT / "settings.csv", index=False)
    pd.concat(val_rows).to_csv(OUT / "val_summary.csv", index=False)
    plot_losses(histories, OUT / "loss_curves.png",
                "Loss curves, cumres input, stage 1 (train 09-01..03, val 09-06)")

    # One setting per model type: highest mean detection rate on 09-06
    best = infos.loc[infos.groupby("kind").val_mean_detection.idxmax()]
    chosen = {r.model: r.threshold for r in best.itertuples()}
    json.dump(chosen, open(OUT / "chosen.json", "w"), indent=1)
    cols = ["model", "params", "best_val_loss", "threshold", "val_far",
            "val_mean_detection", "val_simple_2ms"]
    print(infos[cols].round(4).to_string(index=False))
    print("chosen on 09-06:", list(chosen))


def test():
    chosen = json.load(open(OUT / "chosen.json"))
    mean, std = load_scaler()
    test_b, test_info = to_blocks(pd.read_parquet(PROCESSED / "test_cases.parquet"))
    summaries = []
    for name, thr in chosen.items():
        model = load_model(name)
        per_case = detect(score_cases(model, test_b, mean, std, INPUTS), test_info, thr)
        per_case.to_csv(OUT / f"{name}_cases.csv", index=False)
        summaries.append(summarize(per_case, name))
    res = pd.concat(summaries, ignore_index=True)
    res.to_csv(OUT / "summary.csv", index=False)
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("select", "test"):
        sys.exit(__doc__)
    select() if sys.argv[1] == "select" else test()
