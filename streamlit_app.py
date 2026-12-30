"""AeroSense's public Streamlit demo."""
import random
from io import BytesIO

import numpy as np
import streamlit as st
from PIL import Image, ImageOps

from aerosense.inference import PhotoError, gallery, metadata, predict_logits, prepare_photo, test_photos

NAMES = {"mobilenet_v3_small": "MobileNetV3 Small", "efficientnet_b0": "EfficientNet-B0"}
LABELS = {
    "dew": "Embun", "fogsmog": "Kabut / asap", "frost": "Embun beku",
    "glaze": "Lapisan es bening", "hail": "Hujan es", "lightning": "Kilat",
    "rain": "Hujan", "rainbow": "Pelangi", "rime": "Endapan es kabut",
    "sandstorm": "Badai pasir", "snow": "Salju",
}


def select_example(label=None):
    if label is None:
        previous = st.session_state.get("example")
        candidates = [key for key in test_photos if key != previous]
        key = random.choice(candidates or list(test_photos))
    else:
        key = f"{label}/{gallery[label].name}"
    st.session_state.example = key
    st.session_state.upload_version += 1
    st.session_state.pop("predictions", None)


def select_upload():
    st.session_state.pop("example", None)
    st.session_state.pop("predictions", None)


def format_percent(score):
    return f"{score:.2%}".replace(".", ",")


st.set_page_config(page_title="AeroSense · Klasifikasi Fenomena Cuaca", layout="wide")
st.session_state.setdefault("upload_version", 0)
st.title("AeroSense")
st.subheader("Cuaca apa yang terlihat di fotomu?")
st.write("Unggah foto atau pilih contoh untuk membandingkan prediksi dua model pada 11 fenomena cuaca.")

photo_column, control_column = st.columns([3, 2], gap="large")
with control_column:
    upload = st.file_uploader(
        "Unggah foto JPG, PNG, atau WebP (maks. 10 MB)",
        type=["jpg", "jpeg", "png", "webp"],
        key=f"upload_{st.session_state.upload_version}",
        on_change=select_upload,
        max_upload_size=10,
    )
    st.button("Contoh random", on_click=select_example)
    example = st.session_state.get("example")
    raw = upload.getvalue() if upload else None
    if example:
        with Image.open(test_photos[example]) as image:
            buffer = BytesIO()
            ImageOps.exif_transpose(image).convert("RGB").save(buffer, format="PNG")
            raw = buffer.getvalue()

    batch = None
    if raw is not None:
        try:
            batch = prepare_photo(raw)
        except PhotoError as error:
            st.error(str(error))
    analyze = st.button("Analisis foto", type="primary", disabled=batch is None)

with photo_column:
    if batch is not None:
        with Image.open(BytesIO(raw)) as image:
            preview = ImageOps.exif_transpose(image).convert("RGB")
            preview.thumbnail((900, 550))
            st.image(preview)
        if example:
            st.caption("Label dataset · " + LABELS[example.split("/", 1)[0]])
    else:
        st.info("Foto yang kamu pilih akan tampil di sini.")

if analyze and batch is not None:
    with st.spinner("Menganalisis foto dengan kedua model…"):
        st.session_state.predictions = {
            name: predict_logits(name, batch) for name in NAMES
        }

if "predictions" in st.session_state:
    st.subheader("Tiga prediksi teratas")
    for column, (name, logits) in zip(st.columns(2), st.session_state.predictions.items()):
        weights = np.exp(logits - logits.max())
        scores = weights / weights.sum()
        with column:
            st.markdown(f"**{NAMES[name]}**")
            for index in np.argsort(scores)[::-1][:3]:
                label = LABELS[metadata["classes"][index]]
                score = float(scores[index])
                st.progress(score, text=f"{label} · {format_percent(score)}")

st.subheader("Contoh fenomena cuaca")
classes = metadata["classes"]
for start in range(0, len(classes), 4):
    group = classes[start:start + 4]
    for column, label in zip(st.columns(4), group):
        with column:
            with Image.open(gallery[label]) as image:
                thumb = ImageOps.fit(image.convert("RGB"), (320, 180))
                st.image(thumb, width="stretch")
            st.button(LABELS[label], key=f"sample_{label}", on_click=select_example, args=(label,))

st.subheader("Evaluasi pada data uji")
st.table([
    {
        "Model": NAMES[row["model"]],
        "Akurasi": format_percent(row["accuracy"]),
        "Presisi makro": format_percent(row["precision"]),
        "Recall makro": format_percent(row["recall"]),
        "F1 makro": format_percent(row["f1-score"]),
    }
    for row in metadata["models"]
])
