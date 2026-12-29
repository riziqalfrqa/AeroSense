"""AeroSense web application with Flask and TensorFlow/Keras."""
import random
from io import BytesIO
from os import environ

from flask import Flask, render_template, request, send_file
from PIL import Image

from inference import MAX_BYTES, PhotoError, gallery, metadata, model_names, predict_logits, prepare_photo, test_photos

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_BYTES
pages_origin = environ.get("AEROSENSE_PAGES_ORIGIN")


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


@app.errorhandler(413)
def too_large(error):
    return {"error": "Ukuran foto melebihi 10 MB."}, 413


@app.post("/api/predict/<name>")
def predict(name):
    if name not in model_names:
        return {"error": "Model tidak tersedia."}, 404

    try:
        batch = prepare_photo(request.get_data(cache=False))
    except PhotoError as error:
        return {"error": str(error)}, error.status
    return {"logits": predict_logits(name, batch).tolist()}


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5050)
