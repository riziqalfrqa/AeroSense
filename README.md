# AeroSense · Klasifikasi Fenomena Cuaca pada Citra Digital

[Demo web](https://riziqalfrqa.github.io/AeroSense/) · [Notebook Google Colab](https://colab.research.google.com/github/riziqalfrqa/AeroSense/blob/main/notebooks/AeroSense.ipynb) · [Hasil eksperimen](results/)

AeroSense membantu pengguna mengenali fenomena cuaca dari sebuah foto. Beberapa fenomena, seperti embun beku dan endapan es kabut, sama-sama tampak putih pada permukaan benda. Proyek UAP Pembelajaran Mesin ini menguji seberapa baik dua jaringan konvolusional membedakan 11 fenomena serta membandingkan akurasi dan ukuran model untuk penggunaan di browser.

## Menggunakan aplikasi

1. Buka demo, lalu pilih atau seret foto JPG, PNG, atau WebP hingga 10 MB.
2. Pilih model dan tekan **Analisis foto**. Pada demo GitHub Pages, browser mengunduh runtime dan model saat pertama dipakai.
3. Periksa tiga skor tertinggi. Ganti model untuk membandingkan prediksi pada foto yang sama.

Aplikasi lokal memakai Flask dan ONNX Runtime CPU. Saat pengguna menekan tombol analisis, Flask memproses foto di memori. Demo GitHub Pages memakai ONNX Runtime Web sehingga foto tetap di browser. Skor softmax bersifat relatif terhadap 11 kelas. Foto di luar cakupan, seperti langit cerah tanpa fenomena yang terdaftar, tetap akan mendapat prediksi. Aplikasi mengklasifikasikan tampilan foto dan tidak mengukur kondisi atmosfer atau meramalkan cuaca.

## Dataset dan persiapan

[Weather Image Recognition](https://www.kaggle.com/datasets/jehanbhathena/weather-dataset) dari Jehan Bhathena di Kaggle memuat 6.862 berkas JPG. Pemeriksaan SHA-256 menemukan 188 salinan identik. Satu citra unik berada di dua kelas, fogsmog dan sandstorm, sehingga seluruh salinannya dikeluarkan. Tersisa 6.673 citra. Lihat [pasangan duplikat](results/duplicates.json) dan [pembagian setiap berkas](results/split.csv).

| Kelas | Fenomena | Latih | Validasi | Uji |
|---|---|---:|---:|---:|
| dew | Embun | 474 | 101 | 102 |
| fogsmog | Kabut atau asap | 574 | 123 | 123 |
| frost | Embun beku | 328 | 70 | 70 |
| glaze | Lapisan es bening | 414 | 89 | 88 |
| hail | Hujan es | 396 | 85 | 85 |
| lightning | Kilat | 259 | 55 | 56 |
| rain | Hujan | 365 | 79 | 78 |
| rainbow | Pelangi | 159 | 34 | 34 |
| rime | Endapan es kabut | 797 | 171 | 171 |
| sandstorm | Badai pasir | 479 | 103 | 103 |
| snow | Salju | 426 | 91 | 91 |
| **Total** | | **4.671** | **1.001** | **1.001** |

Pembagian acak terstratifikasi sekitar 70/15/15 menggunakan seed 42. Kedua model memakai citra yang sama di tiap bagian. Orientasi EXIF dikoreksi, gambar dikonversi ke RGB dan diubah menjadi 224 × 224 piksel. Nilai kanal dibagi 255 lalu dinormalisasi dengan rerata ImageNet (0,485 / 0,456 / 0,406) dan simpangan baku (0,229 / 0,224 / 0,225).

## Rancangan eksperimen

- [MobileNetV3 Small](https://arxiv.org/abs/1905.02244) menggunakan blok residual terbalik dan konvolusi depthwise untuk menekan biaya komputasi. Setelah global average pooling, tiap gambar diwakili 576 fitur.
- [EfficientNet-B0](https://arxiv.org/abs/1905.11946) memakai blok MBConv dengan pembobotan kanal dan menghasilkan 1.280 fitur setelah pooling.

Bobot ImageNet dari Torchvision dibekukan dalam mode evaluasi. Fitur diekstraksi sekali per foto agar pelatihan ringan. Kepala klasifikasi baru terdiri dari BatchNorm1d, dropout 0,35 dan lapisan linear 11 keluaran. Hanya data latih yang memperbarui parameter dan statistik BatchNorm. Eksperimen menggunakan AdamW (learning rate 0,002, weight decay 0,01), cross-entropy, batch 128 dan 25 epoch tanpa augmentasi.

Karena jumlah foto rime sekitar lima kali jumlah foto rainbow, pemilihan epoch dan model mengutamakan F1 makro validasi. Setiap kelas punya bobot setara. Data uji dipakai setelah pemilihan checkpoint untuk mengukur kinerja tiap model.

## Hasil dan analisis

| Model | Epoch pilihan | F1 validasi | Akurasi uji | Presisi | Recall | F1 uji | ONNX |
|---|---:|---:|---:|---:|---:|---:|---:|
| MobileNetV3 Small | 22 | 86,55% | 86,31% | 87,24% | 87,28% | 87,22% | 3,75 MB |
| EfficientNet-B0 | 14 | 87,99% | 86,51% | 87,74% | 87,90% | 87,73% | 16,10 MB |

Presisi, recall dan F1 menggunakan rata-rata makro. **EfficientNet-B0** menjadi pilihan awal di web karena F1 validasinya tertinggi. Pada 1.001 foto uji, EfficientNet-B0 benar 866 kali dan MobileNetV3 Small benar 864 kali. Selisih dua foto dalam satu pembagian data terlalu kecil untuk memastikan keunggulan yang konsisten. MobileNetV3 Small menarik untuk koneksi terbatas karena ukuran berkasnya kurang dari seperempat ukuran EfficientNet-B0.

Perbedaan lebih jelas terlihat per kelas. EfficientNet-B0 mengenali 71 dari 88 foto glaze, sedangkan MobileNetV3 Small mengenali 57. Sebaliknya, EfficientNet-B0 keliru menganggap 18 foto salju sebagai rime, dibandingkan 8 pada MobileNetV3 Small. Kemiripan lapisan putih pada permukaan bisa menjelaskan sebagian kesalahan tersebut. Kedua model mengenali seluruh 34 foto pelangi, namun ukuran sampel kelas ini paling kecil.

Pada epoch 25, akurasi latih EfficientNet-B0 mencapai 99,40% sementara validasinya 86,91%. Selisih ini menunjukkan gejala overfitting. Pemakaian bobot epoch 14 mempertahankan F1 validasi terbaik. Eksperimen lanjutan dapat menguji augmentasi khusus data latih dan membandingkan hasil pada beberapa seed.

![Akurasi dan loss per epoch](results/training.png)

![Matriks kebingungan pada data uji](results/confusion.png)

Baris menunjukkan label sebenarnya, kolom menunjukkan prediksi. Angka di diagonal adalah prediksi yang benar. Laporan per kelas tersedia untuk [MobileNetV3 Small](results/mobilenet_v3_small.json) dan [EfficientNet-B0](results/efficientnet_b0.json). Lihat juga [tabel metrik lengkap](results/comparison.csv).

Pemeriksaan duplikat hanya mendeteksi berkas identik. Foto mirip atau hasil penyuntingan dapat tersebar di beberapa bagian. Hasil ini berlaku pada pembagian tersebut. Pengujian dengan kamera, lokasi dan pencahayaan baru diperlukan untuk menilai generalisasi lebih lanjut.

## Menjalankan Flask tanpa PyTorch

Gunakan Python 3.11 dan Git. Dari terminal jalankan perintah berikut.

```bash
git clone https://github.com/riziqalfrqa/AeroSense.git
cd AeroSense
python3 -m venv .venv-web
source .venv-web/bin/activate
python -m pip install -r requirements.txt
python app.py
```

Buka [AeroSense lokal](http://127.0.0.1:5050/). Flask menerima foto hingga 10 MB dan 32 megapiksel melalui `POST /api/predict/<nama_model>`. Kedua model ONNX sudah disertakan. Aplikasi dapat melakukan prediksi tanpa mengunduh bobot tambahan. Gambar latar berasal dari Unsplash. GitHub Pages menyajikan folder `docs/` pada cabang `main`.

## Mengulang eksperimen dengan PyTorch (opsional)

Gunakan [notebook Colab](notebooks/AeroSense.ipynb) dengan runtime GPU atau jalankan dari direktori proyek di macOS/Linux. Eksperimen yang dilaporkan memakai Python 3.11 dan GPU Apple M1 melalui MPS. Skrip juga mendukung CUDA dan CPU.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-train.txt
mkdir -p data
curl -fL https://api.kaggle.com/v1/datasets/download/jehanbhathena/weather-dataset -o data/weather.zip
unzip -oq data/weather.zip -d data
python train.py
python plot.py
```

Jika mengunduh manual, ekstrak arsip hingga berkas berada di `data/dataset/<kelas>/*.jpg`. Bobot pralatih diunduh saat eksekusi pertama. Pelatihan menulis ulang hasil, model dan metadata web. Versi pustaka atau perangkat yang berbeda dapat menghasilkan sedikit perbedaan metrik.

## Struktur proyek

| Lokasi | Isi |
|---|---|
| `notebooks/AeroSense.ipynb` | Eksplorasi kelas, pelatihan, evaluasi, dan unduhan hasil di Colab |
| `app.py`, `requirements.txt` | Server Flask, inferensi ONNX dan dependensi web |
| `train.py`, `requirements-train.txt` | Persiapan data, pelatihan, ekspor ONNX, uji kesetaraan logit, dan dependensi |
| `plot.py`, `results/` | Grafik, pembagian data, riwayat, dan hasil evaluasi |
| `docs/` | HTML, CSS dan JavaScript aplikasi |
| `docs/models/` | Dua model ONNX dan metadata kelas serta metrik |
