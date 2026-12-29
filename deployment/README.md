# Deployment AeroSense

## Backend di Oracle Cloud

Gunakan VM Ubuntu ARM64 dengan shape Ampere A1 yang ditandai Always Free. Pastikan jumlah OCPU, RAM, dan kapasitas disk tetap dalam kuota akun. Aktifkan alamat IP publik untuk VM dan izinkan TCP 80 serta 443 di jaringan OCI dan firewall VM. Batasi akses SSH ke alamat IP pengelola.

Arahkan nama host backend ke IP publik VM. Pada VM dengan Docker dan Compose, clone repository lalu jalankan dari direktori repository.

```sh
AEROSENSE_API_HOST=api.example.com docker compose -f deployment/compose.yml up --build -d
curl --fail --show-error https://api.example.com/api/models
```

Ganti `api.example.com` dengan nama host backend. Caddy mengambil sertifikat HTTPS. Gunicorn menjalankan Flask dan memuat kedua model Keras dari direktori `models/`. Container bawaan menyediakan sebelas contoh yang sudah ada di repo.

## Frontend di GitHub Pages

Di pengaturan repo, pilih **GitHub Actions** sebagai sumber GitHub Pages. Di **Actions → Variables**, set variabel repository `AEROSENSE_API_ORIGIN` ke URL HTTPS backend, lalu jalankan workflow **Publish AeroSense**.

Buka URL Pages dari hasil workflow. Uji foto unggahan, salah satu contoh, dan tombol **Contoh random**. Pastikan kedua model menghasilkan prediksi untuk foto yang sama.
