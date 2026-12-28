"""AeroSense web application with Flask and TensorFlow/Keras."""
import json
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import numpy as np
from tensorflow import keras
from flask import Flask, render_template, request
from PIL import Image, ImageOps

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
models_dir = Path(app.root_path) / "models"
metadata = json.loads((models_dir / "metadata.json").read_text())
model_names = {row["model"] for row in metadata["models"]}


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/models")
def model_info():
    return metadata


@lru_cache(maxsize=len(model_names))
def load_model(name):
    return keras.models.load_model(models_dir / f"{name}.keras", compile=False)


@app.errorhandler(413)
def too_large(error):
    return {"error": "Ukuran foto melebihi 10 MB."}, 413


@app.post("/api/predict/<name>")
def predict(name):
    if name not in model_names:
        return {"error": "Model tidak tersedia."}, 404

    raw = request.get_data(cache=False)
    try:
        with Image.open(BytesIO(raw), formats=("JPEG", "PNG", "WEBP")) as image:
            if image.width * image.height > 32_000_000:
                return {"error": "Resolusi foto melebihi 32 megapiksel."}, 413
            rgb = ImageOps.exif_transpose(image).convert("RGB")
            resized = rgb.resize((224, 224), Image.Resampling.BILINEAR)
    except (OSError, ValueError, Image.DecompressionBombError, SyntaxError):
        return {"error": "Pilih foto JPG, PNG, atau WebP yang valid."}, 400

    # Both Keras backbones include their own input rescaling.
    batch = np.asarray(resized, dtype=np.float32)[None]
    logits = load_model(name)(batch, training=False).numpy()
    return {"logits": logits[0].tolist()}


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5050)
