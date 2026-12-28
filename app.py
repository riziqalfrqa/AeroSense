"""AeroSense web application with Flask and ONNX Runtime."""
import json
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import numpy as np
import onnxruntime as ort
from flask import Flask, request
from PIL import Image, ImageOps

app = Flask(__name__, static_folder="docs", static_url_path="")
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
models_dir = Path(app.static_folder) / "models"
metadata = json.loads((models_dir / "metadata.json").read_text())
model_names = {row["model"] for row in metadata["models"]}


@app.get("/")
def index():
    return app.send_static_file("index.html")


@app.get("/models/metadata.json")
def model_info():
    return {**metadata, "backend": "flask"}


@lru_cache(maxsize=len(model_names))
def load_model(name):
    return ort.InferenceSession(str(models_dir / f"{name}.onnx"),
                                providers=["CPUExecutionProvider"])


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

    pixels = np.asarray(resized, dtype=np.float32) / 255
    pixels -= np.array([.485, .456, .406], dtype=np.float32)
    pixels /= np.array([.229, .224, .225], dtype=np.float32)
    batch = pixels.transpose(2, 0, 1)[None]
    logits = load_model(name).run(["logits"], {"image": batch})[0]
    return {"logits": logits[0].tolist()}


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5050)
