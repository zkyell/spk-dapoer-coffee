# SPK Dapoer Coffee.Marina

Sistem Pendukung Keputusan untuk pemilik **Dapoer Coffee.Marina** (est. 2017) berbasis
Python + Streamlit, menggunakan tiga algoritma:

| Algoritma | Masalah | Output |
|---|---|---|
| SAW (Simple Additive Weighting) | Menu mana yang diprioritaskan untuk promosi | Ranking menu unggulan |
| Naive Bayes | Pelanggan mana yang berpotensi loyal | Klasifikasi Loyal Ya / Tidak |
| C4.5 | Kapan cafe ramai atau sepi | Pohon keputusan + aturan IF-THEN |

## Cara menjalankan

1. Install Python 3.10 atau lebih baru (centang "Add Python to PATH" saat install di Windows).
2. Buka CMD / terminal di folder `dapoer_app`, lalu install library:
   ```
   pip install -r requirements.txt
   ```
3. Jalankan:
   ```
   streamlit run app.py
   ```
4. Browser terbuka otomatis di `http://localhost:8501`. Tekan `Ctrl + C` di terminal untuk berhenti.

## Struktur folder

```
dapoer_app/
├── app.py                  # aplikasi Streamlit (semua halaman)
├── algoritma/
│   ├── saw.py              # perhitungan SAW
│   ├── naive_bayes.py      # perhitungan Naive Bayes
│   └── c45.py              # perhitungan entropy, gain, pohon C4.5
├── data/
│   ├── menu.csv            # 69 menu asli Dapoer + data dummy penjualan
│   ├── pelanggan.csv       # 80 data dummy pelanggan
│   ├── keramaian.csv       # 50 hari data dummy keramaian
│   └── default/            # salinan data awal (untuk tombol reset)
├── .streamlit/config.toml  # tema warna merah Dapoer
└── requirements.txt
```

## Keterangan data

Nama menu dan harga diambil dari daftar menu asli Dapoer Coffee.Marina. Angka penjualan,
rating, HPP, waktu saji, data pelanggan, dan data keramaian adalah **data dummy** yang
disusun mendekati kondisi nyata. Data dapat diubah atau diganti lewat halaman **Kelola Data**.

### Kriteria SAW
| Kode | Kriteria | Jenis | Bobot awal |
|---|---|---|---|
| C1 | Jumlah terjual per bulan | Benefit | 30% |
| C2 | Rating pelanggan (1–5) | Benefit | 25% |
| C3 | Margin keuntungan (Rp) | Benefit | 20% |
| C4 | HPP / biaya bahan (Rp) | Cost | 15% |
| C5 | Waktu penyajian (menit) | Cost | 10% |

### Atribut Naive Bayes
Frekuensi_Kunjungan, Rata_Belanja, Waktu_Datang, Pesanan_Favorit, Member → **Loyal** (Ya/Tidak)

### Atribut C4.5
Hari, Cuaca, Promo, Event_Sekitar → **Keramaian** (Ramai/Sepi)

## Deploy online (opsional, untuk link software di laporan)

1. Upload folder ini ke repository GitHub.
2. Buka https://share.streamlit.io, login dengan GitHub, pilih repository, file utama `app.py`.
3. Klik Deploy, link aplikasi akan muncul (bisa dicantumkan di laporan).
