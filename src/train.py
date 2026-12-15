"""Train the dense and LSTM autoencoders, pick settings on validation, test.

Steps:
 1. Windows of 30 points (stride 5) from the training days; segments with a
    glitch the cleaning missed are left out of training only.
 2. Scaler (mean, std per feature) fitted on the training windows only.
 3. Each setting in SETTINGS is trained with MSE loss and early stopping on
    the validation day's loss. Loss curves are saved.
 4. Per model type, the setting with the lowest validation loss is chosen.
    Only the chosen ones are scored on the test day: alarm threshold from the
    validation day (evaluate.py), then the same metrics as the physics model.

Usage:
    python src/train.py
"""
import json
import time

import numpy as np
import pandas as pd
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import PROCESSED, RESULTS, ROOT, TRAIN_DAYS, VAL_DAYS
from evaluate import WIN, detect, summarize, threshold, to_blocks, val_cases
from features import FEATURES, case_windows, segment_windows
from models import MODELS

SETTINGS = [   # (model type, size); a small search, as agreed for stage 1
    ("dense", {"hidden": 128, "latent": 16}),
    ("dense", {"hidden": 256, "latent": 32}),
    ("lstm", {"hidden": 64, "latent": 16}),
    ("lstm", {"hidden": 128, "latent": 32}),
]
LR = 1e-3
BATCH = 512
MAX_EPOCHS = 40
PATIENCE = 5          # stop after 5 epochs without a better validation loss
SEED = 0
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OUT = RESULTS / "models"
CKPT = ROOT / "checkpoints"


def name_of(kind, size, prefix=""):
    return f"{prefix}{kind}_h{size['hidden']}_z{size['latent']}"


def batches(x, shuffle, rng=None, batch=BATCH):
    idx = rng.permutation(len(x)) if shuffle else np.arange(len(x))
    for s in range(0, len(x), batch):
        yield torch.from_numpy(x[idx[s:s + batch]]).to(DEVICE)


def mean_loss(model, x):
    model.eval()
    total = 0.0
    with torch.no_grad():
        for xb in batches(x, shuffle=False):
            total += torch.nn.functional.mse_loss(model(xb), xb, reduction="sum").item()
    return total / x.size


def train_one(kind, size, x_train, x_val, epochs=MAX_EPOCHS, batch=BATCH,
              patience=PATIENCE, prefix=""):
    """Train one model; keep the weights of the epoch with the best
    validation loss."""
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    model = MODELS[kind](x_train.shape[-1], WIN, **size).to(DEVICE)
    name = name_of(kind, size, prefix)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    history, best, best_state, waited = [], np.inf, None, 0
    start = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for xb in batches(x_train, shuffle=True, rng=rng, batch=batch):
            loss = torch.nn.functional.mse_loss(model(xb), xb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)
        train_loss = total / len(x_train)
        val_loss = mean_loss(model, x_val)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        print(f"  {name} epoch {epoch:2d} train {train_loss:.4f} val {val_loss:.4f}",
              flush=True)
        if val_loss < best:
            best, waited = val_loss, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            waited += 1
            if waited >= patience:
                break
    model.load_state_dict(best_state)
    info = {"model": name, "kind": kind, **size,
            "params": sum(p.numel() for p in model.parameters()),
            "best_val_loss": best, "epochs": len(history),
            "best_epoch": int(np.argmin([h["val_loss"] for h in history]) + 1),
            "train_seconds": round(time.time() - start, 1)}
    return model, pd.DataFrame(history), info


def score_cases(model, blocks, mean, std, inputs="raw"):
    """Reconstruction error (MSE) of the window ending at each point."""
    w = (case_windows(blocks, inputs) - mean) / std   # (n, 90, WIN, F)
    n, m = w.shape[:2]
    flat = w.reshape(n * m, WIN, w.shape[-1])
    model.eval()
    errs = []
    with torch.no_grad():
        for xb in batches(flat, shuffle=False):
            errs.append(((model(xb) - xb) ** 2).mean(dim=(1, 2)).cpu().numpy())
    scores = np.full((n, WIN + m), np.nan)
    scores[:, WIN:] = np.concatenate(errs).reshape(n, m)
    return scores


def plot_losses(histories, path=None,
                title="Loss curves, stage 1 (train 09-01..03, val 09-06)"):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for i, (name, h) in enumerate(histories.items()):
        ax.plot(h.epoch, h.train_loss, "--", color=f"C{i}", label=f"{name} train")
        ax.plot(h.epoch, h.val_loss, "-", color=f"C{i}", label=f"{name} val")
    ax.set_yscale("log")
    ax.set_xlabel("epoch")
    ax.set_ylabel("MSE (scaled features)")
    ax.set_title(title)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(path or OUT / "loss_curves.png", dpi=130)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    CKPT.mkdir(exist_ok=True)

    x_train, dropped = segment_windows(TRAIN_DAYS, stride=5, drop_glitches=True)
    x_val, _ = segment_windows(VAL_DAYS, stride=5, drop_glitches=False)
    mean = x_train.reshape(-1, len(FEATURES)).mean(axis=0)
    std = x_train.reshape(-1, len(FEATURES)).std(axis=0)
    x_train, x_val = (x_train - mean) / std, (x_val - mean) / std
    json.dump({"features": FEATURES, "mean": mean.tolist(), "std": std.tolist(),
               "train_windows": len(x_train), "val_windows": len(x_val),
               "train_segments_dropped_glitch": dropped},
              open(OUT / "scaler.json", "w"), indent=1)
    print(f"train windows {len(x_train)}, val windows {len(x_val)}, "
          f"glitch segments left out of training: {dropped}, device {DEVICE}")

    models, infos, histories = {}, [], {}
    for kind, size in SETTINGS:
        model, hist, info = train_one(kind, size, x_train, x_val)
        name = info["model"]
        models[name], histories[name] = model, hist
        infos.append(info)
        hist.to_csv(OUT / f"loss_{name}.csv", index=False)
        torch.save(model.state_dict(), CKPT / f"{name}.pt")
    infos = pd.DataFrame(infos)
    infos.to_csv(OUT / "settings.csv", index=False)
    plot_losses(histories)
    print(infos.to_string(index=False))

    # Choose one setting per model type on validation loss, then test it
    chosen = infos.loc[infos.groupby("kind").best_val_loss.idxmin(), "model"].tolist()
    print("chosen on validation loss:", chosen)
    val_b, _ = to_blocks(val_cases())
    test_b, test_info = to_blocks(pd.read_parquet(PROCESSED / "test_cases.parquet"))
    summaries, thresholds = [], {}
    for name in chosen:
        thr = threshold(score_cases(models[name], val_b, mean, std))
        thresholds[name] = thr
        per_case = detect(score_cases(models[name], test_b, mean, std), test_info, thr)
        per_case.to_csv(OUT / f"{name}_cases.csv", index=False)
        summaries.append(summarize(per_case, name))
    res = pd.concat(summaries, ignore_index=True)
    res.to_csv(OUT / "summary.csv", index=False)
    pd.Series(thresholds, name="threshold_mse").to_csv(OUT / "thresholds.csv")
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
