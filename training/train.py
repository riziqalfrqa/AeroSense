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
from .networks import BACKBONES, build_head, combine

ROOT = Path("data/dataset")
OUT = Path("results")
WEB = Path("models")
SEED = 42
L2_VALUES = (0.0, 0.001, 0.005, 0.01)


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


def extract(paths, parts, networks):
    # Generate two additional views once per training image. Both models see the same views.
    layers = tf.keras.layers
    augment = tf.keras.Sequential([
        layers.RandomFlip("horizontal", seed=SEED),
        layers.RandomRotation(0.025, fill_mode="reflect", seed=SEED + 1),
        layers.RandomZoom(0.10, fill_mode="reflect", seed=SEED + 2),
    ])

    @tf.function(input_signature=[tf.TensorSpec((None, 224, 224, 3), tf.float32)])
    def encode(images):
        return {name: base(images, training=False) for name, base in networks.items()}

    batches = {name: [[], [], []] for name in networks}
    train_mask = np.zeros(len(paths), dtype=bool)
    train_mask[parts["train"]] = True
    for start in range(0, len(paths), 64):
        images = np.stack([read_photo(path) for path in paths[start:start+64]])
        train_images = images[train_mask[start:start+len(images)]]
        views = [images]
        if len(train_images):
            views.extend(augment(train_images, training=True) for _ in range(2))
        for index, view in enumerate(views):
            for name, values in encode(view).items():
                batches[name][index].append(values.numpy())
        if start % 512 == 0:
            print("Ekstraksi", start, "/", len(paths), flush=True)
    return {name: np.concatenate([np.concatenate(block) for block in blocks])
            for name, blocks in batches.items()}


def train_head(name, strength, features, labels, parts):
    tf.keras.utils.set_random_seed(SEED)
    head = build_head(features.shape[1], strength)
    train, val = parts["train"], parts["val"]
    head.compile(optimizer=tf.keras.optimizers.AdamW(learning_rate=.0005, weight_decay=.01),
                 loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True))
    stop = tf.keras.callbacks.EarlyStopping(monitor="val_loss", mode="min", patience=4,
                                            restore_best_weights=True, verbose=1)
    reduce = tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", mode="min", patience=2,
                                                 factor=.5, min_lr=1e-5, verbose=1)
    for callback in (stop, reduce):
        callback.set_model(head)
        callback.on_train_begin()
    head.stop_training = False
    history = []
    rng = np.random.default_rng(SEED)
    for epoch in range(1, 31):
        order = rng.permutation(train)
        for start in range(0, len(order), 128):
            ids = order[start:start+128]
            head.train_on_batch(features[ids], labels[ids])
        row = dict(epoch=epoch, learning_rate=float(head.optimizer.learning_rate.numpy()))
        # Compare training and validation on original photos, with dropout disabled.
        for split, ids in (("train", parts["original"]), ("val", val)):
            logits = head(features[ids], training=False)
            pred = logits.numpy().argmax(axis=1)
            row[split+"_loss"] = float(head.loss(labels[ids], logits))
            row[split+"_accuracy"] = float(np.mean(pred == labels[ids]))
        row["val_f1"] = float(f1_score(labels[val], pred, average="macro"))
        history.append(row)
        if epoch % 5 == 0:
            print(name, strength, epoch, "val_loss", round(row["val_loss"], 5), flush=True)
        reduce.on_epoch_end(epoch-1, row)
        stop.on_epoch_end(epoch-1, row)
        if head.stop_training:
            break
    stop.on_train_end()
    best_row = min(history, key=lambda r: r["val_loss"])
    return head, history, best_row


def fit(name, base, features, paths, classes, labels, parts):
    val, test = parts["val"], parts["test"]
    trials = []
    for strength in L2_VALUES:
        head, history, checkpoint = train_head(name, strength, features, labels, parts)
        summary = dict(l2=strength, epochs_run=len(history), **checkpoint)
        trials.append((summary, head, history))
        print(name, summary, flush=True)
    save_csv(name+"_l2.csv", [trial[0] for trial in trials])
    # Compare unpenalized cross-entropy on the same original validation photos.
    selected, head, history = min(trials, key=lambda trial: trial[0]["val_loss"])
    model = combine(base, head, name)
    save_csv(name+"_history.csv", history)
    file = WEB / (name + ".keras")
    model.save(file)
    restored = tf.keras.models.load_model(file, compile=False)
    sample = read_photo(paths[val[0]])[None]
    np.testing.assert_allclose(model(sample).numpy(), restored(sample).numpy(), atol=1e-4, rtol=1e-4)
    predictions = head(features[test], training=False).numpy().argmax(axis=1)
    report = classification_report(labels[test], predictions, target_names=classes, output_dict=True)
    (OUT / (name+".json")).write_text(json.dumps(report, indent=2))
    matrix = confusion_matrix(labels[test], predictions)
    np.savetxt(OUT / (name+"_matrix.csv"), matrix, fmt="%d", delimiter=",")
    return dict(model=name, l2=selected["l2"], epoch=selected["epoch"],
                val_f1=selected["val_f1"], accuracy=report["accuracy"],
                **{k: report["macro avg"][k] for k in ("precision", "recall", "f1-score")},
                errors=int(matrix.sum()-matrix.trace()), size=file.stat().st_size)


def main():
    OUT.mkdir(exist_ok=True)
    WEB.mkdir(exist_ok=True)
    paths, classes, labels, parts = inventory()
    devices = tf.config.list_physical_devices("GPU")
    print(tf.__version__, devices, flush=True)
    tf.keras.utils.set_random_seed(SEED)
    networks = {}
    for name, constructor in BACKBONES.items():
        base = constructor(weights="imagenet", include_top=False, pooling="avg",
                           input_shape=(224, 224, 3))
        base.trainable = False
        networks[name] = base
    features = extract(paths, parts, networks)
    parts["original"] = parts["train"]
    augmented = np.tile(np.sort(parts["original"]), 2)
    labels = np.concatenate([labels, labels[augmented]])
    parts["train"] = np.concatenate([parts["original"], np.arange(len(paths), len(labels))])
    assert all(len(x) == len(labels) for x in features.values())
    rows = [fit(name, network, features[name], paths, classes, labels, parts)
            for name, network in networks.items()]
    save_csv("comparison.csv", rows)
    metadata = dict(classes=classes, models=rows, best=max(rows, key=lambda r: r["val_f1"])["model"],
                    tensorflow=tf.__version__, keras=tf.keras.__version__, device="GPU" if devices else "CPU")
    (WEB / "metadata.json").write_text(json.dumps(metadata, indent=2))
    print(rows)


if __name__ == "__main__":
    main()
