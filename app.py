"""AeroSense web application with Flask and TensorFlow/Keras."""
import csv
import json
import random
from functools import lru_cache
from io import BytesIO
from os import environ
from pathlib import Path

import numpy as np
from tensorflow import keras
from flask import Flask, render_template, request, send_file
from PIL import Image, ImageOps

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
pages_origin = environ.get("AEROSENSE_PAGES_ORIGIN")
models_dir = Path(app.root_path) / "models"
metadata = json.loads((models_dir / "metadata.json").read_text())
model_names = {row["model"] for row in metadata["models"]}


examples_dir = Path(app.static_folder) / "examples"
gallery = {path.parent.name: path for path in sorted(examples_dir.glob("*/*.jpg"))}
test_photos = {path.relative_to(examples_dir).as_posix(): path for path in gallery.values()}
with (Path(app.root_path) / "results/split.csv").open(newline="") as manifest:
    for row in csv.DictReader(manifest):
        if row["split"] == "test":
            path = Path(app.root_path) / "data/dataset" / row["path"]
            if path.is_file():
                test_photos[row["path"]] = path


@app.after_request
def allow_pages_origin(response):
    if pages_origin and request.path.startswith("/api/"):
        response.vary.add("Origin")
        if request.headers.get("Origin") == pages_origin:
            response.headers["Access-Control-Allow-Origin"] = pages_origin
            response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
            response.headers["Access-Control-Allow-Headers"] = "Content-Type"
            response.headers["Access-Control-Expose-Headers"] = "X-Example"
    return response


@app.get("/api/examples/random")
def random_example():
    previous = request.args.get("previous")
    choices = [key for key in test_photos if key != previous]
    key = random.choice(choices)
    path = test_photos[key]
    # A few files in the original dataset have a misleading .jpg extension.
    with Image.open(path) as image:
        if image.format == "GIF":
            buffer = BytesIO()
            image.convert("RGB").save(buffer, format="PNG")
            buffer.seek(0)
            response = send_file(buffer, mimetype="image/png")
        else:
            response = send_file(path, mimetype=Image.MIME[image.format], conditional=False)
    response.headers["X-Example"] = key
    response.cache_control.no_store = True
    return response


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/models")
def model_info():
    return {**metadata, "examples": {name: path.name for name, path in gallery.items()}}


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
