# AeroSense · Klasifikasi Fenomena Cuaca pada Citra Digital

[Demo Streamlit](https://aerosense-weather.streamlit.app/) · [Web Flask lokal](#menjalankan-flask) · [Notebook Google Colab](https://colab.research.google.com/github/riziqalfrqa/AeroSense/blob/main/notebooks/AeroSense.ipynb) · [Hasil eksperimen](results/)

![Demo AeroSense dengan foto hujan es dan tiga prediksi teratas dari kedua model](docs/demo-streamlit.jpg)

AeroSense membantu pengguna mengenali fenomena cuaca dari sebuah foto. Beberapa fenomena, seperti embun beku dan endapan es kabut, sama-sama tampak putih pada permukaan benda. Proyek UAP Pembelajaran Mesin ini menguji seberapa baik dua jaringan konvolusional membedakan 11 fenomena serta membandingkan akurasi dan ukuran model untuk aplikasi Flask.

## Menggunakan aplikasi

1. Buka halaman Flask lokal. Unggah foto JPG, PNG atau WebP hingga 10 MB, pilih satu dari 11 contoh di galeri, atau tekan **Contoh random**.
2. Tekan **Analisis foto** untuk menjalankan kedua model sekaligus.
3. Bandingkan tiga prediksi teratas dan skor masing-masing model pada dua kolom berdampingan.

Foto galeri berasal dari data uji [Weather Image Recognition](https://www.kaggle.com/datasets/jehanbhathena/weather-dataset). Nama berkas dan label asli ditampilkan di bawah foto pada versi Flask. **Contoh random** memilih dari 1.001 foto uji jika dataset lengkap tersedia di `data/dataset/` saat aplikasi dimulai. Demo Streamlit dan instalasi tanpa dataset menggunakan 11 foto di `aerosense/static/examples/`.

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

Kedua model memakai bobot ImageNet yang dibekukan. Kepala klasifikasi terdiri dari BatchNormalization, dropout 0,5 dan Dense dengan 11 logit. Hanya kepala klasifikasi yang dilatih.

### Augmentasi dan penghentian dini

Keras membuat dua variasi untuk masing-masing dari 4.671 foto latih dengan pembalikan horizontal acak, rotasi hingga ±9° dan zoom hingga ±10%. Kedua model menerima 14.013 contoh latih yang sama. Variasi dibuat sekali sebelum ekstraksi fitur. Validasi dan pengujian hanya menggunakan foto asli.

Pelatihan memakai AdamW (learning rate awal 0,0005, weight decay 0,01), SparseCategoricalCrossentropy dari logit, batch 128 dan batas 30 epoch. ReduceLROnPlateau menurunkan learning rate menjadi separuh setelah dua epoch tanpa perbaikan yang cukup. EarlyStopping memulihkan bobot dengan loss validasi terendah setelah empat epoch berturut-turut tanpa penurunan atau saat batas epoch tercapai.

Grafik mengukur kinerja pada foto latih asli dan foto validasi dengan dropout dinonaktifkan. Garis putus-putus menandai epoch terpilih. F1 makro memberi setiap kelas bobot setara saat membandingkan dua model pada checkpoint yang dipilih. Data uji dipakai setelah pemilihan bobot.

### Eksperimen ketiga dengan regularisasi L2

Setiap arsitektur menjalani empat percobaan dengan bobot awal, urutan batch dan fitur yang sama. Koefisien L2 untuk kernel Dense adalah 0 (kontrol), 0,001, 0,005 dan 0,01. Pemilihan epoch dan koefisien menggunakan nilai minimum cross-entropy validasi tanpa penalti. Model terpilih kemudian dievaluasi pada 1.001 foto uji.

| L2 | Loss validasi MobileNetV3 | Loss validasi EfficientNet-B0 |
|---|---:|---:|
| 0 | 0,4351 | 0,4151 |
| 0,001 | **0,4339** | 0,4105 |
| 0,005 | 0,4379 | 0,3991 |
| 0,01 | 0,4456 | **0,3976** |

Pada MobileNetV3, L2 sebesar 0,01 memperkecil selisih akurasi latih dan validasi menjadi 6,11 poin, tetapi loss validasinya naik. L2 sebesar 0,001 memberi loss terendah. Pada EfficientNet-B0, loss terus turun hingga L2 sebesar 0,01. Lihat hasil lengkap [MobileNetV3](results/mobilenet_v3_small_l2.csv) dan [EfficientNet-B0](results/efficientnet_b0_l2.csv).

## Hasil dan analisis

Eksperimen berjalan di Google Colab dengan GPU, TensorFlow 2.22.0 dan Keras 3.15.1. Presisi, recall dan F1 menggunakan rata-rata makro.

| Model | L2 | Epoch pilihan / selesai | F1 validasi | Akurasi uji | Presisi | Recall | F1 uji |
|---|---:|---:|---:|---:|---:|---:|---:|
| MobileNetV3 Small | 0,001 | 28 / 30 | 85,05% | 87,01% | 88,05% | 87,56% | 87,73% |
| EfficientNet-B0 | 0,01 | 18 / 22 | 87,55% | 86,31% | 87,46% | 87,12% | 87,25% |

MobileNetV3 mencapai batas 30 epoch dan memakai bobot epoch 28. EfficientNet-B0 berhenti lebih awal pada epoch 22 dan memulihkan bobot epoch 18. MobileNetV3 mengenali 871 foto uji dengan benar dan EfficientNet-B0 mengenali 864. Kedua model masih sering keliru memprediksi salju sebagai rime, masing-masing sebanyak 10 dan 15 foto.

### Perbandingan dengan eksperimen sebelumnya

| Model | Selisih akurasi latih dan validasi (poin) | Loss validasi | Akurasi uji | F1 makro uji |
|---|---:|---:|---:|---:|
| MobileNetV3 Small | 7,91 → 7,69 | 0,4359 → 0,4339 | 86,71% → 87,01% | 87,70% → 87,73% |
| EfficientNet-B0 | 9,15 → 8,79 | 0,4266 → 0,3976 | 86,21% → 86,31% | 86,84% → 87,25% |

Dibandingkan dengan [eksperimen kedua](https://github.com/riziqalfrqa/AeroSense/tree/4b0916d/results), selisih akurasi mengecil dan loss validasi turun. Gejala overfitting masih terlihat. Perubahan akurasi uji hanya setara tiga dan satu foto pada pembagian yang sama. Untuk mengukur pengaruh L2 secara lebih langsung, gunakan kontrol eksperimen ketiga karena inisialisasi kepala klasifikasi disamakan di seluruh percobaan. Data uji telah digunakan pada eksperimen sebelumnya sehingga hasil perlu dikonfirmasi dengan data baru.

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

### Versi Streamlit

Gunakan lingkungan Python yang sama untuk membuka tampilan Streamlit.

```sh
python -m streamlit run streamlit_app.py
```

Untuk Streamlit Community Cloud, pilih branch `main`, file `streamlit_app.py`, dan Python 3.12. Flask dan Streamlit menggunakan preprocessing dan berkas model `.keras` yang sama. Di Community Cloud, tombol **Contoh random** mengambil foto dari galeri data uji yang disertakan di repositori.

## Mengulang pelatihan di Google Colab

1. Buka [notebook AeroSense](https://colab.research.google.com/github/riziqalfrqa/AeroSense/blob/main/notebooks/AeroSense.ipynb) dan pilih runtime GPU T4 jika tersedia.
2. Pilih **Runtime → Jalankan semua**. Notebook mengunduh dataset Kaggle, memeriksa duplikat, melatih kedua model, memuat ulang hasil simpan, dan menghasilkan grafik evaluasi.
3. Ekstrak `AeroSense-L2.zip` di direktori proyek untuk mengganti folder `models/` dan `results/` dengan hasil satu eksperimen yang sama. Mulai ulang Flask agar model baru dimuat.
4. Periksa metrik baru sebelum memperbarui analisis. Perangkat dan versi pustaka dapat memengaruhi hasil.

Untuk mereproduksi dari skrip Python, ekstrak dataset ke `data/dataset/<kelas>/*.jpg`, lalu jalankan perintah berikut dari direktori utama proyek.

```sh
python -m pip install -r training/requirements.txt
python -m training.train
python -m training.plot
```

## Struktur proyek

| Lokasi | Isi |
|---|---|
| `notebooks/AeroSense.ipynb` | Notebook mandiri untuk pelatihan dan evaluasi di Google Colab |
| `app.py`, `streamlit_app.py` | Titik masuk Flask lokal dan demo Streamlit |
| `aerosense/` | Logika prediksi bersama, tampilan Flask, dan foto galeri |
| `requirements.txt` | Dependensi aplikasi Flask dan Streamlit |
| `models/` | Dua model Keras, urutan kelas, dan metrik untuk kedua aplikasi |
| `training/` | Arsitektur, pelatihan, pembuatan grafik, dan dependensi eksperimen |
| `results/` | Grafik, pembagian data, riwayat pelatihan, dan evaluasi |
