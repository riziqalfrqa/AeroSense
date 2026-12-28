# AeroSense · Klasifikasi Fenomena Cuaca pada Citra Digital

[Web Flask lokal](#menjalankan-flask) · [Notebook Google Colab](https://colab.research.google.com/github/riziqalfrqa/AeroSense/blob/main/notebooks/AeroSense.ipynb) · [Hasil eksperimen](results/)

AeroSense membantu pengguna mengenali fenomena cuaca dari sebuah foto. Beberapa fenomena, seperti embun beku dan endapan es kabut, sama-sama tampak putih pada permukaan benda. Proyek UAP Pembelajaran Mesin ini menguji seberapa baik dua jaringan konvolusional membedakan 11 fenomena serta membandingkan akurasi dan ukuran model untuk aplikasi Flask.

## Menggunakan aplikasi

1. Buka halaman Flask lokal. Unggah foto JPG, PNG atau WebP hingga 10 MB, pilih satu dari 11 contoh di galeri, atau tekan **Contoh random**.
2. Pilih model dan tekan **Analisis foto**.
3. Periksa tiga skor tertinggi. Ganti model untuk membandingkan prediksi pada foto yang sama.

Foto galeri berasal dari data uji [Weather Image Recognition](https://www.kaggle.com/datasets/jehanbhathena/weather-dataset). Nama berkas dan label asli ditampilkan di bawah foto. **Contoh random** memilih dari 1.001 foto uji jika dataset lengkap tersedia di `data/dataset/` saat Flask dimulai. Instalasi tanpa dataset menggunakan 11 foto di `static/examples/`.

Flask menerima foto dan memprosesnya di memori dengan TensorFlow/Keras. Skor softmax bersifat relatif terhadap 11 kelas. Foto di luar cakupan, seperti langit cerah tanpa fenomena yang terdaftar, tetap akan mendapat prediksi. Aplikasi mengklasifikasikan tampilan foto dan tidak mengukur kondisi atmosfer atau meramalkan cuaca.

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

Pembagian acak terstratifikasi sekitar 70/15/15 menggunakan seed 42. Kedua model memakai citra yang sama di tiap bagian. Orientasi EXIF dikoreksi, gambar dikonversi ke RGB dan diubah menjadi 224 × 224 piksel. Model menerima piksel RGB 0–255 dalam format NHWC. Setiap arsitektur Keras memuat normalisasi input sendiri.

## Rancangan eksperimen

- [MobileNetV3 Small](https://arxiv.org/abs/1905.02244) menggunakan blok residual terbalik dan konvolusi depthwise untuk menekan biaya komputasi. Setelah global average pooling, tiap gambar diwakili 576 fitur.
- [EfficientNet-B0](https://arxiv.org/abs/1905.11946) memakai blok MBConv dengan pembobotan kanal dan menghasilkan 1.280 fitur setelah pooling.

Bobot ImageNet dari Keras Applications dibekukan dalam mode evaluasi. Fitur diekstraksi sekali per foto agar pelatihan ringan. Kepala klasifikasi baru terdiri dari BatchNormalization, dropout 0,35 dan Dense dengan 11 logit. Hanya data latih yang memperbarui parameter dan statistik BatchNorm. Eksperimen menggunakan AdamW (learning rate 0,002, weight decay 0,01), SparseCategoricalCrossentropy dari logit, batch 128 dan 25 epoch tanpa augmentasi.

Karena jumlah foto rime sekitar lima kali jumlah foto rainbow, pemilihan epoch dan model mengutamakan F1 makro validasi. Setiap kelas punya bobot setara. Data uji dipakai setelah pemilihan checkpoint untuk mengukur kinerja tiap model.

## Hasil dan analisis

Eksperimen dijalankan di Google Colab menggunakan GPU T4, TensorFlow 2.22.0 dan Keras 3.15.1. Presisi, recall dan F1 dihitung dengan rata-rata makro.

| Model | Epoch pilihan | F1 validasi | Akurasi uji | Presisi | Recall | F1 uji | Ukuran Keras |
|---|---:|---:|---:|---:|---:|---:|---:|
| MobileNetV3 Small | 24 | 85,72% | 87,81% | 89,13% | 88,34% | 88,65% | 4,44 MB |
| EfficientNet-B0 | 25 | 87,77% | 85,81% | 86,91% | 87,13% | 86,93% | 17,27 MB |

**EfficientNet-B0** menjadi pilihan awal di Flask karena unggul pada F1 validasi. Pada 1.001 foto uji, **MobileNetV3 Small** mengenali 879 foto dengan benar, sedangkan EfficientNet-B0 mengenali 859 foto. MobileNetV3 Small juga lebih ringan. Perbedaan peringkat antara validasi dan uji menunjukkan bahwa hasil dapat berubah menurut sampel. Pemilihan model tetap memakai validasi agar data uji berfungsi sebagai evaluasi independen.

MobileNetV3 Small mengenali 152 dari 171 foto rime, sedangkan EfficientNet-B0 mengenali 138. Sebaliknya, EfficientNet-B0 mengenali 83 dari 85 foto hail, empat lebih banyak daripada MobileNetV3 Small. Kesalahan yang sering terjadi adalah rime diprediksi sebagai glaze (15 kasus pada EfficientNet-B0 dan 9 pada MobileNetV3 Small). Keduanya dapat terlihat seperti lapisan es yang menutupi benda.

Pada epoch 25, akurasi latih EfficientNet-B0 mencapai 98,69% sementara akurasi validasi 86,91%. Selisih ini menunjukkan gejala overfitting. Pengujian lanjutan dapat membandingkan augmentasi pada data latih dan beberapa seed.

![Akurasi dan loss per epoch](results/training.png)

![Matriks kebingungan pada data uji](results/confusion.png)

Baris menunjukkan label sebenarnya, kolom menunjukkan prediksi. Angka di diagonal adalah prediksi yang benar. Laporan per kelas tersedia untuk [MobileNetV3 Small](results/mobilenet_v3_small.json) dan [EfficientNet-B0](results/efficientnet_b0.json). Lihat juga [tabel metrik lengkap](results/comparison.csv).

Pemeriksaan duplikat hanya mendeteksi berkas identik. Foto mirip atau hasil penyuntingan dapat tersebar di beberapa bagian. Hasil ini berlaku pada pembagian tersebut. Pengujian dengan kamera, lokasi dan pencahayaan baru diperlukan untuk menilai generalisasi lebih lanjut.

## Menjalankan Flask

Gunakan Python 3.11 dan Git. Perintah berikut berlaku untuk macOS atau Linux.

```bash
git clone https://github.com/riziqalfrqa/AeroSense.git
cd AeroSense
python3 -m venv .venv-web
source .venv-web/bin/activate
python -m pip install -r requirements.txt
python app.py
```

Buka [AeroSense lokal](http://127.0.0.1:5050/). Flask menerima JPG, PNG dan WebP hingga 10 MB dan 32 megapiksel di `POST /api/predict/<nama_model>`. Kedua berkas Keras lengkap sudah disertakan. Versi lokal diuji dengan TensorFlow 2.20.0 dan Keras 3.16.0. Gambar latar dimuat dari Unsplash.

## Mengulang pelatihan di Google Colab

1. Buka [notebook AeroSense](https://colab.research.google.com/github/riziqalfrqa/AeroSense/blob/main/notebooks/AeroSense.ipynb) dan pilih runtime GPU T4 jika tersedia.
2. Pilih **Runtime → Jalankan semua**. Notebook mengunduh dataset Kaggle, memeriksa duplikat, melatih kedua model, memuat ulang hasil simpan, dan menghasilkan grafik evaluasi.
3. Ekstrak `AeroSense-Keras.zip` di direktori proyek untuk mengganti folder `models/` dan `results/` dengan hasil satu eksperimen yang sama. Mulai ulang Flask agar model baru dimuat.
4. Periksa metrik baru sebelum memperbarui analisis. Perangkat dan versi pustaka dapat memengaruhi hasil.

Untuk mereproduksi dari skrip Python, pasang dependensi dengan `python -m pip install -r requirements-train.txt`, ekstrak dataset ke `data/dataset/<kelas>/*.jpg`, lalu jalankan `python train.py` dan `python plot.py`.

## Struktur proyek

| Lokasi | Isi |
|---|---|
| `notebooks/AeroSense.ipynb` | Notebook mandiri untuk pelatihan dan evaluasi di Google Colab |
| `app.py`, `requirements.txt` | Server Flask, pemuatan model dan prediksi |
| `templates/`, `static/` | Tampilan HTML, CSS dan JavaScript |
| `models/` | Dua model Keras, urutan kelas dan metrik yang digunakan Flask |
| `networks.py`, `train.py`, `requirements-train.txt` | Arsitektur, persiapan data, pelatihan dan dependensi eksperimen |
| `plot.py`, `results/` | Grafik, pembagian data, riwayat pelatihan dan evaluasi |
