"""Run from the project root after extracting the Kaggle archive into data/."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from networks import BACKBONES, build_model

ROOT = Path("data/dataset")
OUT = Path("results")
WEB = Path("models")
SEED = 42



def save_csv(filename, rows):
    with (OUT / filename).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def inventory():
    seen = {}
    paths = []
    duplicates = []
    conflicts = set()
    for path in sorted(ROOT.glob("*/*")):
        if not path.is_file() or path.name.startswith("."):
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest in seen:
            duplicates.append([str(path), str(seen[digest])])
            if path.parent != seen[digest].parent:
                conflicts.add(seen[digest])
        else:
            paths.append(path)
            seen[digest] = path
    paths = [p for p in paths if p not in conflicts]
    (OUT / "duplicates.json").write_text(json.dumps(duplicates, indent=2))
    classes = sorted({p.parent.name for p in paths})
    assert len(classes) == 11 and len(paths) >= 5000
    labels = np.array([classes.index(p.parent.name) for p in paths])
    train, rest = train_test_split(np.arange(len(paths)), test_size=.3,
                                   stratify=labels, random_state=SEED)
    val, test = train_test_split(rest, test_size=.5, stratify=labels[rest], random_state=SEED)
    parts = {"train": train, "val": val, "test": test}
    save_csv("split.csv", [dict(path=paths[i].relative_to(ROOT), split=part)
                           for part, ids in parts.items() for i in ids])
    print(classes, np.bincount(labels), {k: len(v) for k, v in parts.items()})
    return paths, classes, labels, parts


def read_photo(path):
    with Image.open(path) as image:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        return np.asarray(rgb.resize((224, 224), Image.Resampling.BILINEAR), dtype=np.float32)


def extract(paths, base):
    batches = []
    for start in range(0, len(paths), 64):
        images = np.stack([read_photo(path) for path in paths[start:start+64]])
        batches.append(base(images, training=False).numpy())
        if start % 1024 == 0:
            print("Ekstraksi", start, "/", len(paths), flush=True)
    return np.concatenate(batches)


def fit(name, paths, classes, labels, parts):
    tf.keras.utils.set_random_seed(SEED)
    model, base, head = build_model(name, weights="imagenet")
    features = extract(paths, base)
    train, val, test = parts.values()
    head.compile(optimizer=tf.keras.optimizers.AdamW(learning_rate=.002, weight_decay=.01),
                 loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True))
    history = []
    best = -1
    rng = np.random.default_rng(SEED)
    for epoch in range(1, 26):
        order = rng.permutation(train)
        for start in range(0, len(order), 128):
            ids = order[start:start+128]
            head.train_on_batch(features[ids], labels[ids])
        row = dict(epoch=epoch)
        for split, ids in (("train", train), ("val", val)):
            logits = head(features[ids], training=False)
            pred = logits.numpy().argmax(axis=1)
            row[split+"_loss"] = float(head.loss(labels[ids], logits))
            row[split+"_accuracy"] = float(np.mean(pred == labels[ids]))
        score = float(f1_score(labels[val], pred, average="macro"))
        row["val_f1"] = score
        history.append(row)
        if score > best:
            best = score
            best_epoch = epoch
            checkpoint = head.get_weights()
        print(name, epoch, "F1 validasi", round(score, 4), flush=True)
    head.set_weights(checkpoint)
    save_csv(name+"_history.csv", history)
    file = WEB / (name + ".keras")
    model.save(file)
    restored = tf.keras.models.load_model(file, compile=False)
    sample = read_photo(paths[test[0]])[None]
    np.testing.assert_allclose(model(sample).numpy(), restored(sample).numpy(), atol=1e-4, rtol=1e-4)
    predictions = head(features[test], training=False).numpy().argmax(axis=1)
    report = classification_report(labels[test], predictions, target_names=classes, output_dict=True)
    (OUT / (name+".json")).write_text(json.dumps(report, indent=2))
    matrix = confusion_matrix(labels[test], predictions)
    np.savetxt(OUT / (name+"_matrix.csv"), matrix, fmt="%d", delimiter=",")
    return dict(model=name, epoch=best_epoch, val_f1=best, accuracy=report["accuracy"],
                **{k: report["macro avg"][k] for k in ("precision", "recall", "f1-score")},
                errors=int(matrix.sum()-matrix.trace()), size=file.stat().st_size)


def main():
    OUT.mkdir(exist_ok=True)
    WEB.mkdir(exist_ok=True)
    data = inventory()
    devices = tf.config.list_physical_devices("GPU")
    print(tf.__version__, devices, flush=True)
    rows = [fit(name, *data) for name in BACKBONES]
    save_csv("comparison.csv", rows)
    metadata = dict(classes=data[1], models=rows, best=max(rows, key=lambda r: r["val_f1"])["model"],
                    tensorflow=tf.__version__, keras=tf.keras.__version__, device="GPU" if devices else "CPU")
    (WEB / "metadata.json").write_text(json.dumps(metadata, indent=2))
    print(rows)


if __name__ == "__main__":
    main()
