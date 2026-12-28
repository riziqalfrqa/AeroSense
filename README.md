# AeroSense · Klasifikasi Fenomena Cuaca pada Citra Digital

[Web Flask lokal](#menjalankan-flask) · [Notebook Google Colab](https://colab.research.google.com/github/riziqalfrqa/AeroSense/blob/main/notebooks/AeroSense.ipynb) · [Hasil eksperimen](results/)

AeroSense membantu pengguna mengenali fenomena cuaca dari sebuah foto. Beberapa fenomena, seperti embun beku dan endapan es kabut, sama-sama tampak putih pada permukaan benda. Proyek UAP Pembelajaran Mesin ini menguji seberapa baik dua jaringan konvolusional membedakan 11 fenomena serta membandingkan akurasi dan ukuran model untuk aplikasi Flask.

## Menggunakan aplikasi

1. Buka halaman Flask lokal. Unggah foto JPG, PNG atau WebP hingga 10 MB, pilih satu dari 11 contoh di galeri, atau tekan **Contoh random**.
2. Tekan **Analisis foto** untuk menjalankan kedua model sekaligus.
3. Bandingkan tiga prediksi teratas dan skor masing-masing model pada dua kolom berdampingan.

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

Kedua model memakai bobot ImageNet yang dibekukan. Kepala klasifikasi terdiri dari BatchNormalization, dropout 0,5 dan Dense dengan 11 logit. Hanya kepala klasifikasi yang dilatih.

### Augmentasi dan penghentian dini

Keras membuat dua variasi untuk masing-masing dari 4.671 foto latih dengan pembalikan horizontal acak, rotasi hingga ±9° dan zoom hingga ±10%. Kedua model menerima 14.013 contoh latih yang sama. Variasi dibuat sekali sebelum ekstraksi fitur. Validasi dan pengujian hanya menggunakan foto asli.

Pelatihan memakai AdamW (learning rate awal 0,0005, weight decay 0,01), SparseCategoricalCrossentropy dari logit, batch 128 dan batas 30 epoch. ReduceLROnPlateau menurunkan learning rate menjadi separuh setelah dua epoch tanpa perbaikan yang cukup. EarlyStopping memulihkan bobot dengan loss validasi terendah setelah empat epoch berturut-turut tanpa penurunan atau saat batas epoch tercapai.

Grafik mengukur kinerja pada foto latih asli dan foto validasi dengan dropout dinonaktifkan. Garis putus-putus menandai epoch terpilih. F1 makro memberi setiap kelas bobot setara saat membandingkan dua model pada checkpoint yang dipilih. Data uji dipakai setelah pemilihan bobot.

## Hasil dan analisis

Eksperimen dijalankan di Google Colab menggunakan GPU T4, TensorFlow 2.22.0 dan Keras 3.15.1. Presisi, recall dan F1 dihitung dengan rata-rata makro.

| Model | Epoch pilihan / selesai | F1 validasi | Akurasi uji | Presisi | Recall | F1 uji | Ukuran Keras |
|---|---:|---:|---:|---:|---:|---:|---:|
| MobileNetV3 Small | 22 / 26 | 85,22% | 86,71% | 88,00% | 87,51% | 87,70% | 4,44 MB |
| EfficientNet-B0 | 12 / 16 | 86,95% | 86,21% | 87,12% | 86,64% | 86,84% | 17,27 MB |

EfficientNet-B0 unggul pada F1 makro validasi. Pada 1.001 foto uji, MobileNetV3 Small mengenali 868 foto dengan benar dan EfficientNet-B0 mengenali 863. Kedua model sering tertukar antara glaze dan rime. MobileNetV3 Small salah mengklasifikasikan 12 foto glaze sebagai rime dan 13 foto rime sebagai glaze. Pada EfficientNet-B0 jumlahnya masing-masing 13 dan 12 foto.

### Perbandingan dengan eksperimen pertama

Kedua eksperimen menggunakan pembagian foto yang identik. [Eksperimen awal](https://github.com/riziqalfrqa/AeroSense/tree/6f36fae/results) memakai dropout 0,35, learning rate 0,002 dan 25 epoch tanpa augmentasi. Bobot dipilih berdasarkan F1 validasi tertinggi. Tabel berikut membandingkan bobot yang dipakai oleh aplikasi pada masing-masing eksperimen. Selisih dihitung dari akurasi latih dikurangi akurasi validasi dalam poin persentase.

| Model | Selisih akurasi awal → baru | Loss validasi awal → baru | Akurasi uji awal → baru | F1 makro uji awal → baru |
|---|---:|---:|---:|---:|
| MobileNetV3 Small | 9,84 → 7,91 | 0,4611 → 0,4359 | 87,81% → 86,71% | 88,65% → 87,70% |
| EfficientNet-B0 | 11,78 → 9,15 | 0,5197 → 0,4266 | 85,81% → 86,21% | 86,93% → 86,84% |

Selisih akurasi mengecil pada kedua model, tetapi gejala overfitting masih terlihat. MobileNetV3 Small melakukan 11 kesalahan tambahan dan EfficientNet-B0 melakukan 4 kesalahan lebih sedikit. F1 makro uji turun pada keduanya. Karena beberapa pengaturan berubah sekaligus, hasil ini mencerminkan pengaruh gabungan seluruh perubahan.

Loss validasi minimum sepanjang eksperimen awal adalah 0,4446 untuk MobileNetV3 Small dan 0,4119 untuk EfficientNet-B0. Jadi hanya MobileNetV3 Small yang memperbaiki nilai minimum tersebut. Model awal EfficientNet-B0 mencapai minimum pada epoch 8, sedangkan bobot untuk aplikasi saat itu dipilih pada epoch 25 berdasarkan F1.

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
3. Ekstrak `AeroSense-Augmented.zip` di direktori proyek untuk mengganti folder `models/` dan `results/` dengan hasil satu eksperimen yang sama. Mulai ulang Flask agar model baru dimuat.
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
