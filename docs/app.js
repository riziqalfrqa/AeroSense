const byId = id => document.getElementById(id);
const model = byId("model");
const run = byId("run");
const statusText = byId("status");
const preview = byId("preview");
const result = byId("result");
const names = {mobilenet_v3_small: "MobileNetV3 Small", efficientnet_b0: "EfficientNet-B0"};
const labels = {
  dew: "Embun", fogsmog: "Kabut / asap", frost: "Embun beku",
  glaze: "Lapisan es bening", hail: "Hujan es", lightning: "Kilat",
  rain: "Hujan", rainbow: "Pelangi", rime: "Endapan es kabut",
  sandstorm: "Badai pasir", snow: "Salju"
};
const percent = value => (100 * value).toFixed(2).replace(".", ",") + "%";
const runtime = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/";
const sessions = new Map();
let metadata;
let photoURL;
let version = 0;

async function init() {
  const response = await fetch("models/metadata.json");
  metadata = await response.json();
  for (const row of metadata.models) {
    const option = new Option(names[row.model] + " · " + (row.size / 1e6).toFixed(1) + " MB", row.model);
    model.add(option);
    const tr = byId("scores").insertRow();
    tr.insertCell().textContent = names[row.model];
    for (const metric of ["accuracy", "precision", "recall", "f1-score"]) {
      tr.insertCell().textContent = percent(row[metric]);
    }
  }
  model.value = metadata.best;
  byId("choice").textContent = names[metadata.best] + " dipilih berdasarkan F1 makro validasi tertinggi.";
  model.disabled = false;
  reset();
}

function reset() {
  result.replaceChildren();
  run.disabled = !photoURL || model.disabled;
  statusText.textContent = metadata.backend === "flask"
    ? "Saat dianalisis, foto dikirim ke server Flask dan diproses tanpa disimpan."
    : "Foto diproses di perangkatmu. Model diunduh saat pertama digunakan.";
}

async function selectPhoto(file) {
  if (!file || model.disabled) return;
  const current = ++version;
  if (photoURL) URL.revokeObjectURL(photoURL);
  photoURL = null;
  preview.hidden = true;
  byId("hint").hidden = false;
  byId("pick").textContent = "Pilih foto";
  reset();
  if (!["image/jpeg", "image/png", "image/webp"].includes(file.type) || file.size > 10 * 1024 ** 2) {
    statusText.textContent = "Pilih JPG, PNG, atau WebP berukuran paling besar 10 MB.";
    return;
  }
  const url = URL.createObjectURL(file);
  preview.src = url;
  try {
    await preview.decode();
    if (current !== version) return;
    photoURL = url;
    preview.hidden = false;
    byId("hint").hidden = true;
    byId("pick").textContent = "Ganti foto";
    reset();
  } catch {
    if (current === version) statusText.textContent = "Foto gagal dibaca. Coba berkas lain.";
  } finally {
    if (url !== photoURL) URL.revokeObjectURL(url);
  }
}

function tensor() {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = 224;
  const ctx = canvas.getContext("2d");
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(preview, 0, 0, 224, 224);
  const pixels = ctx.getImageData(0, 0, 224, 224).data;
  const area = 224 * 224;
  const data = new Float32Array(3 * area);
  const mean = [.485, .456, .406];
  const std = [.229, .224, .225];
  for (let c = 0; c < 3; c++) {
    for (let i = 0; i < area; i++) {
      data[c * area + i] = (pixels[4 * i + c] / 255 - mean[c]) / std[c];
    }
  }
  return new ort.Tensor("float32", data, [1, 3, 224, 224]);
}

async function sessionFor(key) {
  if (!window.ort) {
    await new Promise((resolve, reject) => {
      const script = document.createElement("script");
      script.src = runtime + "ort.wasm.min.js";
      script.onload = resolve;
      script.onerror = reject;
      document.head.append(script);
    });
    ort.env.wasm.wasmPaths = runtime;
    ort.env.wasm.numThreads = 1;
  }
  if (!sessions.has(key)) {
    const session = await ort.InferenceSession.create("models/" + key + ".onnx", {executionProviders: ["wasm"]});
    sessions.set(key, session);
  }
  return sessions.get(key);
}

function showScores(logits) {
  const max = Math.max(...logits);
  const weights = Array.from(logits, x => Math.exp(x - max));
  const total = weights.reduce((a, b) => a + b);
  const ranked = metadata.classes.map((name, i) => ({name, score: weights[i] / total}));
  ranked.sort((a, b) => b.score - a.score);
  statusText.textContent = "Tiga skor tertinggi dari 11 kelas. Skor menunjukkan preferensi model, termasuk saat fenomena di foto tidak dikenal.";
  for (const {name, score} of ranked.slice(0, 3)) {
    const line = document.createElement("div");
    const value = document.createElement("strong");
    const bar = document.createElement("progress");
    value.textContent = percent(score);
    line.textContent = labels[name] || name;
    bar.value = score;
    line.append(value);
    result.append(line, bar);
  }
}

run.onclick = async () => {
  run.disabled = model.disabled = byId("pick").disabled = true;
  result.replaceChildren();
  statusText.textContent = "Menyiapkan model…";
  try {
    if (metadata.backend === "flask") {
      statusText.textContent = "Menganalisis foto dengan Flask…";
      const photo = await fetch(photoURL);
      const response = await fetch("api/predict/" + model.value, {
        method: "POST",
        body: await photo.blob()
      });
      const output = await response.json();
      if (!response.ok) {
        statusText.textContent = output.error;
        return;
      }
      showScores(output.logits);
      return;
    }
    const session = await sessionFor(model.value);
    statusText.textContent = "Menganalisis foto…";
    const output = await session.run({image: tensor()});
    showScores(output.logits.data);
  } catch (error) {
    console.error(error);
    statusText.textContent = "Analisis gagal. Periksa koneksi lalu coba lagi atau pilih model lain.";
  } finally {
    run.disabled = model.disabled = byId("pick").disabled = false;
  }
};
model.onchange = reset;
byId("pick").onclick = () => byId("file").click();
byId("file").onchange = event => {
  selectPhoto(event.target.files[0]);
  event.target.value = "";
};
byId("drop").ondragover = event => event.preventDefault();
byId("drop").ondrop = event => {
  event.preventDefault();
  selectPhoto(event.dataTransfer.files[0]);
};
init().catch(() => { statusText.textContent = "Daftar model gagal dimuat. Muat ulang halaman."; });
