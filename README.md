# Pengukuran Dimensi Kotak dengan 1 Kamera vs 2 Kamera (Stereo)

| | |
|---|---|
| **Nama** | `Darren Dexter Thio` |
| **NIM** | `5024241006` |
| **Mata Kuliah** | Pengolahan Citra Video / Computer Vision |

## Deskripsi

Program Python (OpenCV) untuk mengukur **panjang, lebar, dan tinggi** sebuah kotak, lalu **membandingkan hasil pengukuran memakai 1 kamera dan 2 kamera (stereo)**. Kalibrasi kamera memakai papan catur (*checkerboard*) 9×6 sudut dalam, ukuran kotak 25 mm.

| Metode | Cara kerja | Bisa ukur |
|---|---|---|
| **1 kamera** | Sinar pandang tiap titik dipotong dengan bidang meja yang sudah dikunci dari papan catur | Panjang, lebar (hanya benda yang menempel di meja). Tinggi tidak bisa. |
| **2 kamera (stereo)** | Titik yang sama di gambar kiri dan kanan di-triangulasi menjadi koordinat 3D | Panjang, lebar, tinggi |

Kamera kiri `/dev/video5`, kamera kanan `/dev/video3` (EMEET SmartCam C960, 1280×720, fokus dikunci manual).

## Cara Menjalankan

```bash
pip install opencv-python numpy
python measure.py --length 200 --width 120 --height 80
```

Angka `--length/--width/--height` adalah ukuran asli kotak (mm, dari penggaris) supaya error langsung ditampilkan. Boleh dikosongkan.

Program memandu dalam satu jendela:

1. **Kalibrasi** – gerakkan papan catur di depan kedua kamera, berhenti sebentar tiap posisi. 15 pasang gambar diambil otomatis, hasil disimpan ke `calibration.npz` (dipakai ulang di run berikutnya, ulang dengan `--recalibrate`).
2. **Kunci meja** – letakkan papan catur **rata di atas meja** di pandangan kamera kiri, tahan diam. Bidang meja terkunci otomatis, lalu papan diambil.
3. **Ukur** – taruh kotak di atas meja (dalam kotak hijau), tekan **SPASI**, lalu seret mouse dari **sudut asal (origin)** ke ujung tiap rusuk (panjang, lebar, tinggi) di gambar kiri, lalu gambar kanan. Hasil 1 kamera dan 2 kamera muncul bersamaan.

Tombol: `SPASI` ukur · `R` kalibrasi ulang · `T` kunci ulang meja · `F/G` ubah fokus · `Q` keluar (cetak ringkasan error).

## Bukti Hasil

### Langkah 2 – mengunci bidang meja
![Langkah 2](image/langkah2-kunci-meja.jpg)

### Langkah 3 – menyeret rusuk kotak (ada lup pembesar di kanan bawah)
![Langkah 3](image/langkah3-drag-sisi.jpg)

### Hasil pengukuran (ukuran asli: 200 × 120 × 80 mm)
![Hasil](image/image.png)

| Sisi | Asli | 1 kamera | 2 kamera |
|---|---|---|---|
| Panjang | 200 mm | 206,0 mm (+3,0%) | 301,3 mm (+50,6%) |
| Lebar | 120 mm | 81,8 mm (−31,8%) | 117,9 mm (−1,7%) |
| Tinggi | 80 mm | tidak bisa | 290,2 mm (+262,7%) |

Video proses lengkap: [video/2026-12-04 16-49-06.mp4](video/2026-12-04%2016-49-06.mp4)

Kalibrasi stereo pada percobaan ini: **RMS 0,42 px** (baik, di bawah 0,5 px).

## Catatan dan Analisis

Hasil di video/gambar **belum akurat** untuk beberapa sisi (panjang dan tinggi stereo jauh meleset). Hanya **lebar stereo (−1,7%)** dan **panjang 1 kamera (+3,0%)** yang mendekati nilai asli. Dugaan penyebab:

- **Bidang meja salah terkunci** – pada video, papan catur masih dipegang miring/menempel di kotak, tidak rata di meja, sehingga hasil 1 kamera ikut salah.
- **Titik seret tidak tepat** – sudut asal dan ujung rusuk di gambar kiri dan kanan tidak jatuh pada titik fisik yang sama, atau rusuk blur. Error kecil di piksel menjadi besar di mm, terutama pada arah kedalaman (tinggi).
- **Kalibrasi kurang bervariasi** – variasi jarak dan kemiringan papan kurang banyak, dan dua kamera USB tidak tersinkron sehingga papan harus benar-benar diam saat diambil.
- **Fokus** harus dikunci dengan nilai yang sama saat kalibrasi dan saat mengukur. Mengubah fokus setelah kalibrasi membuat kalibrasi tidak berlaku.

Kesimpulan yang bisa dibuktikan: 2 kamera dapat mengukur **tinggi**, 1 kamera tidak bisa. Untuk membuktikan 2 kamera lebih akurat dari 1 kamera, perlu pengulangan ukur ≥ 5 kali dengan kalibrasi dan titik seret yang baik.

## Struktur File

| File | Fungsi |
|---|---|
| `measure.py` | Program utama (kalibrasi, kunci meja, pengukuran 1 vs 2 kamera) |
| `main.py` | Fungsi bantu kamera (buka kamera, baca pasangan frame, kunci fokus) |
| `calibration.npz` | Hasil kalibrasi tersimpan |
| `image/`, `video/` | Bukti hasil |
| `old/` | Versi lama (skrip terpisah, tidak dipakai lagi) |
