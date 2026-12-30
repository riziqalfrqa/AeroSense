"""Build comparable evaluation plots from train.py outputs."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

out = Path("results")
meta = json.loads(Path("models/metadata.json").read_text())
classes = meta["classes"]
checkpoints = {row["model"]: row["epoch"] for row in meta["models"]}
names = {"mobilenet_v3_small": "MobileNetV3 Small", "efficientnet_b0": "EfficientNet-B0"}
fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
matrices, plots = plt.subplots(1, 2, figsize=(14, 6), layout="constrained")
for i, (key, name) in enumerate(names.items()):
    with (out / f"{key}_history.csv").open() as file:
        history = list(csv.DictReader(file))
    for ax, metric in zip(axes[i], ("accuracy", "loss")):
        for split, label, color in [("train", "Latih", "#08756c"), ("val", "Validasi", "#b04b08")]:
            ax.plot(range(1, len(history)+1), [float(r[f"{split}_{metric}"]) for r in history],
                    label=label, color=color)
        epoch = checkpoints[key]
        ax.axvline(epoch, linestyle="--", linewidth=1.2, color="#445469", label=f"Bobot terpilih · {epoch}")
        ax.set(title=f"{name} · {metric}", xlabel="Epoch")
        ax.legend(fontsize=9)
        ax.grid(alpha=.2)
    matrix = np.loadtxt(out / f"{key}_matrix.csv", delimiter=",")
    ax = plots[i]
    ax.imshow(matrix, cmap="Blues")
    ax.set(xticks=range(len(classes)), yticks=range(len(classes)), yticklabels=classes,
           xlabel="Prediksi", ylabel="Aktual", title=name)
    ax.set_xticklabels(classes, rotation=55, ha="right")
    for (r, c), count in np.ndenumerate(matrix):
        ax.text(c, r, str(int(count)), ha="center", va="center",
                color="white" if count > matrix.max() / 2 else "#123654")
fig.savefig(out / "training.png", dpi=150)
matrices.savefig(out / "confusion.png", dpi=150)
