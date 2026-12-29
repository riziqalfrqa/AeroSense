const byId = id => document.getElementById(id);
const apiOrigin = document.querySelector('meta[name="aerosense-api"]').content;
const pick = byId("pick");
pick.disabled = true;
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
let metadata;
let photoURL;
let selectedExample = "";

function setBusy(busy) {
  pick.disabled = busy;
  byId("random").disabled = busy;
  for (const button of byId("gallery").children) button.disabled = busy;
  run.disabled = busy || !photoURL;
}

function buildGallery() {
  for (const name of metadata.classes) {
    const key = name + "/" + metadata.examples[name];
    const button = document.createElement("button");
    button.dataset.key = key;
    button.setAttribute("aria-pressed", "false");
    const image = document.createElement("img");
    image.src = "./static/examples/" + key;
    image.alt = "";
    button.append(image, labels[name]);
    button.onclick = () => selectPhoto(null, key);
    byId("gallery").append(button);
  }
}

async function init() {
  const response = await fetch(apiOrigin + "/api/models");
  if (!response.ok) throw new Error("Server prediksi tidak tersedia.");
  metadata = await response.json();
  for (const row of metadata.models) {
    const tr = byId("scores").insertRow();
    tr.insertCell().textContent = names[row.model];
    for (const metric of ["accuracy", "precision", "recall", "f1-score"]) {
      tr.insertCell().textContent = percent(row[metric]);
    }
  }
  byId("choice").textContent = names[metadata.best] + " meraih F1 makro validasi tertinggi.";
  buildGallery();
  setBusy(false);
  reset();
}

function reset() {
  result.replaceChildren();
  run.disabled = !photoURL || pick.disabled;
  statusText.textContent = "Saat dianalisis, foto dikirim ke server Flask dan diproses tanpa disimpan.";
}

async function selectPhoto(file, key = "") {
  if (pick.disabled || (!file && !key)) return;
  setBusy(true);
  result.replaceChildren();
  statusText.textContent = "Memuat foto…";
  let url;
  try {
    if (key) {
      const endpoint = key === "random"
        ? apiOrigin + "/api/examples/random?previous=" + encodeURIComponent(selectedExample)
        : "./static/examples/" + key;
      const response = await fetch(endpoint);
      if (!response.ok) throw new Error("Contoh tidak tersedia");
      key = response.headers.get("X-Example") || key;
      file = await response.blob();
    }
    if (!["image/jpeg", "image/png", "image/webp"].includes(file.type) || file.size > 10 * 1024 ** 2) {
      statusText.textContent = "Pilih JPG, PNG, atau WebP berukuran paling besar 10 MB.";
      return;
    }
    url = URL.createObjectURL(file);
    const image = new Image();
    image.src = url;
    await image.decode();
    if (photoURL) URL.revokeObjectURL(photoURL);
    photoURL = url;
    selectedExample = key;
    preview.src = url;
    preview.hidden = false;
    byId("hint").hidden = true;
    pick.textContent = "Ganti foto";
    byId("source").hidden = !key;
    byId("source").textContent = key ? "Label dataset · " + labels[key.split("/")[0]] + " · " + key.split("/")[1] : "";
    for (const button of byId("gallery").children) {
      button.setAttribute("aria-pressed", String(button.dataset.key === key));
    }
    reset();
    if (key) byId("analisis").scrollIntoView({block: "nearest"});
  } catch {
    statusText.textContent = "Foto gagal dibaca. Coba berkas lain.";
  } finally {
    if (url && url !== photoURL) URL.revokeObjectURL(url);
    setBusy(false);
  }
}

function showScores(card, logits) {
  const max = Math.max(...logits);
  const weights = Array.from(logits, x => Math.exp(x - max));
  const total = weights.reduce((a, b) => a + b);
  const ranked = metadata.classes.map((name, i) => ({name, score: weights[i] / total}));
  ranked.sort((a, b) => b.score - a.score);
  for (const {name, score} of ranked.slice(0, 3)) {
    const line = document.createElement("div");
    const value = document.createElement("strong");
    const bar = document.createElement("progress");
    value.textContent = percent(score);
    line.textContent = labels[name] || name;
    bar.value = score;
    line.append(value);
    bar.setAttribute("aria-label", labels[name]);
    card.append(line, bar);
  }
}

async function predict(name, photo) {
  const response = await fetch(apiOrigin + "/api/predict/" + name, {method: "POST", body: photo});
  const output = await response.json();
  if (!response.ok) throw new Error(output.error || "Prediksi gagal.");
  return output.logits;
}

run.onclick = async () => {
  setBusy(true);
  result.replaceChildren();
  statusText.textContent = "Menganalisis foto…";
  try {
    const photo = await (await fetch(photoURL)).blob();
    const outputs = await Promise.allSettled(
      metadata.models.map(row => predict(row.model, photo))
    );
    outputs.forEach((output, index) => {
      const card = document.createElement("article");
      const title = document.createElement("h3");
      title.textContent = names[metadata.models[index].model];
      card.append(title);
      if (output.status === "fulfilled") {
        showScores(card, output.value);
      } else {
        card.append(output.reason.message || "Prediksi gagal.");
      }
      result.append(card);
    });
    statusText.textContent = outputs.every(output => output.status === "fulfilled")
      ? "Tiga prediksi teratas tiap model ditampilkan di bawah."
      : "Sebagian atau seluruh prediksi gagal. Tekan Analisis foto untuk mencoba lagi.";
    result.scrollIntoView({block: "nearest"});
  } catch (error) {
    console.error(error);
    statusText.textContent = "Analisis gagal. Periksa koneksi lalu coba lagi.";
  } finally {
    setBusy(false);
  }
};
byId("random").onclick = () => selectPhoto(null, "random");
pick.onclick = () => byId("file").click();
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
