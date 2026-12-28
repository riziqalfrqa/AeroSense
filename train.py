"""Run from the project root after extracting the Kaggle archive into data/."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader
from torchvision import models, transforms

ROOT = Path("data/dataset")
OUT = Path("results")
WEB = Path("docs/models")
SEED = 42
NAMES = ("mobilenet_v3_small", "efficientnet_b0")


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
    return paths, classes, torch.tensor(labels), parts


class Photos:
    def __init__(self, paths):
        self.paths = paths
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)), transforms.ToTensor(),
            transforms.Normalize([.485, .456, .406], [.229, .224, .225])])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as img:
            return self.transform(ImageOps.exif_transpose(img).convert("RGB"))


@torch.no_grad()
def extract(paths, device):
    networks = [models.get_model(name, weights="DEFAULT").eval().to(device) for name in NAMES]
    for net in networks:
        net.classifier = nn.Identity()
    features = [[] for _ in networks]
    loader = DataLoader(Photos(paths), batch_size=32, num_workers=2)
    for step, batch in enumerate(loader):
        x = batch.to(device)
        for net, batches in zip(networks, features):
            batches.append(net(x).cpu())
        if step % 20 == 0:
            print(step, "/", len(loader))
    for name, batches in zip(NAMES, features):
        torch.save(torch.cat(batches), Path(".cache") / (name + ".pt"))
    return networks


def fit(name, net, classes, y, parts):
    x = torch.load(Path(".cache") / (name + ".pt"), map_location="cpu", weights_only=True)
    train, val, test = parts.values()
    head = nn.Sequential(nn.BatchNorm1d(x.shape[1]), nn.Dropout(.35),
                         nn.Linear(x.shape[1], len(classes)))
    optimizer = torch.optim.AdamW(head.parameters(), lr=.002)
    loss = nn.CrossEntropyLoss()
    history = []
    best = -1
    for epoch in range(1, 26):
        head.train()
        for ids in torch.tensor(train)[torch.randperm(len(train))].split(128):
            optimizer.zero_grad()
            loss(head(x[ids]), y[ids]).backward()
            optimizer.step()
        head.eval()
        with torch.no_grad():
            row = dict(epoch=epoch)
            for split, idx in (("train", train), ("val", val)):
                logits = head(x[idx])
                pred = logits.argmax(1)
                row[split+"_loss"] = loss(logits, y[idx]).item()
                row[split+"_accuracy"] = (pred == y[idx]).float().mean().item()
            score = f1_score(y[val], pred, average="macro")
            row["val_f1"] = score
            history.append(row)
            if score > best:
                best = score
                best_epoch = epoch
                state = {k: v.clone() for k, v in head.state_dict().items()}
    save_csv(name+"_history.csv", history)
    head.load_state_dict(state)
    with torch.no_grad():
        predictions = head(x[test]).argmax(1)
    report = classification_report(y[test], predictions, target_names=classes, output_dict=True)
    (OUT / (name+".json")).write_text(json.dumps(report, indent=2))
    matrix = confusion_matrix(y[test], predictions)
    np.savetxt(OUT / (name+"_matrix.csv"), matrix, fmt="%d", delimiter=",")
    net.cpu()
    net.classifier = head
    net.eval()
    file = WEB / (name+".onnx")
    sample = torch.randn(1, 3, 224, 224)
    torch.onnx.export(net, sample, file, input_names=["image"], output_names=["logits"], opset_version=17, dynamo=False)
    import onnxruntime as ort
    session = ort.InferenceSession(str(file), providers=["CPUExecutionProvider"])
    result = session.run(None, {"image": sample.numpy()})[0]
    np.testing.assert_allclose(result, net(sample).detach().numpy(), atol=1e-4, rtol=1e-4)
    return dict(model=name, epoch=best_epoch, val_f1=best, accuracy=report["accuracy"],
                **{k: report["macro avg"][k] for k in ("precision", "recall", "f1-score")},
                errors=int(matrix.sum()-matrix.trace()), size=file.stat().st_size)


if __name__ == "__main__":
    torch.manual_seed(SEED)
    torch.set_num_threads(3)
    for folder in (OUT, WEB, Path(".cache")):
        folder.mkdir(parents=True, exist_ok=True)
    paths, classes, labels, parts = inventory()
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    print("Device", device)
    networks = extract(paths, device)
    rows = [fit(n, net, classes, labels, parts) for n, net in zip(NAMES, networks)]
    print(rows)
    save_csv("comparison.csv", rows)
    metadata = dict(classes=classes, models=rows, best=max(rows, key=lambda r:r["val_f1"])["model"])
    (WEB / "metadata.json").write_text(json.dumps(metadata, indent=2))
