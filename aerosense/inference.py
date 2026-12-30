"""Model loading, image preparation, and examples shared by both apps."""
import csv
import json
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ASSETS = Path(__file__).resolve().parent
ROOT = ASSETS.parent
MAX_BYTES = 10 * 1024 * 1024

models_dir = ROOT / "models"
metadata = json.loads((models_dir / "metadata.json").read_text())
model_names = tuple(row["model"] for row in metadata["models"])


examples_dir = ASSETS / "static/examples"
gallery = {path.parent.name: path for path in sorted(examples_dir.glob("*/*.jpg"))}
test_photos = {path.relative_to(examples_dir).as_posix(): path for path in gallery.values()}
with (ROOT / "results/split.csv").open(newline="") as manifest:
    for row in csv.DictReader(manifest):
        if row["split"] == "test":
            path = ROOT / "data/dataset" / row["path"]
            if path.is_file():
                test_photos[row["path"]] = path


class PhotoError(ValueError):
    def __init__(self, message, status):
        super().__init__(message)
        self.status = status


@lru_cache(maxsize=len(model_names))
def load_model(name):
    from tensorflow import keras

    return keras.models.load_model(models_dir / f"{name}.keras", compile=False)


def prepare_photo(raw):
    if len(raw) > MAX_BYTES:
        raise PhotoError("Ukuran foto melebihi 10 MB.", 413)
    try:
        with Image.open(BytesIO(raw), formats=("JPEG", "PNG", "WEBP")) as image:
            if image.width * image.height > 32_000_000:
                raise PhotoError("Resolusi foto melebihi 32 megapiksel.", 413)
            rgb = ImageOps.exif_transpose(image).convert("RGB")
            resized = rgb.resize((224, 224), Image.Resampling.BILINEAR)
    except PhotoError:
        raise
    except (OSError, ValueError, Image.DecompressionBombError, SyntaxError) as error:
        raise PhotoError("Pilih foto JPG, PNG, atau WebP yang valid.", 400) from error
    # Both Keras backbones include input rescaling.
    return np.asarray(resized, dtype=np.float32)[None]


def predict_logits(name, batch):
    return load_model(name)(batch, training=False).numpy()[0]
