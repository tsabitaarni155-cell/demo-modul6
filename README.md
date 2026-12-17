# ML Lab / Module 06 — Web Model Deployment (UI V2)

Lab Assignment (halaman 20), Informatika UMM. Dashboard utama Streamlit mengintegrasikan tiga tugas Modul 5. Eksperimen tambahan menggunakan Logistic Regression dan dataset Digits dengan Flask. Tidak ada training pada saat website melayani input.

## Pembaruan UI V2

Dashboard utama memakai layout editorial biru navy, direktori eksperimen, navigasi sidebar, workspace input-output, status checkpoint, probabilitas per kelas, unduhan CSV prediksi aktual, grafik evaluasi dan tab dataset/pipeline. Hasil inferensi disimpan selama input tidak berubah; perubahan input tidak menampilkan hasil lama. Waktu proses dapat mencakup pemuatan awal model. Dashboard Flask memakai sistem desain yang sama, grid piksel dan confusion matrix. Visual gesture berasal dari grafik notebook asli; preview teks/tabel hanya ilustrasi. Tidak ada perubahan pada fungsi preprocessing, model, atau metrik historis.

## 1. Status dan isi paket

- `notebooks/original/`: tiga notebook yang diunggah, tidak diubah, termasuk output historis.
- `notebooks/export/`: tiga salinan notebook yang ditambah sel ekspor artefak dan tiga file `.py` yang berisi sel ekspor saja. Dua typo sintaks pada sel 8 notebook gambar diperbaiki (`>=1\`` dan `r.ha sh`); algoritme dan split tetap sama.
- `src/`: dashboard Streamlit dan fungsi inferensi tiga model.
- `evidence/`: grafik dan output asli notebook; hasil historis, bukan prediksi langsung.
- `artifacts/`: tempat menyimpan checkpoint yang diekspor dari Modul 5. **Bobot ResNet101/BERT/TabNet dan preprocessor tidak terdapat dalam notebook yang diunggah.** Jangan menyamakan pretrained ImageNet atau BERT publik dengan bobot hasil tugas. Dashboard menampilkan status belum diekspor dan tidak mengarang prediksi.
- `extra/`: model Logistic Regression yang benar-benar dilatih, evaluasi, sampel test, server Flask, HTML/CSS/JS.

Dataset resmi Modul 5 ada di folder [Assignment Module 5](https://drive.google.com/drive/folders/1WGUXK38OO405BCRgY3TIJ_2S0nT7NHL6). File: `citra.zip` (sekitar 201 MB), `teks.csv`, `tabular.csv`. Notebook mempertahankan tautan unduhan asli; dataset penuh tidak disalin dalam ZIP ini. Jika gdown gagal, unggah dataset dari folder tersebut sesuai pesan notebook.

## 2. Ekspor model Modul 5 (penting sebelum demo)

**Jika runtime Colab asli masih aktif**, buka notebook yang sesuai dan tambahkan satu sel dari `notebooks/export/01_export_cell.py`, `02_export_cell.py`, atau `03_export_cell.py` pada bagian paling bawah. Jalankan sel itu saja; tidak perlu training ulang. Gunakan hanya runtime milik Anda yang berisi variabel sesuai notebook. Jika BERT runtime masih memiliki `bert_best.pt`, pulihkan checkpoint dengan kode notebook sebelum ekspor. Jika runtime hilang dan bobot tidak disimpan di lokasi lain, jalankan salinan notebook `notebooks/export/*_Module5_Export.ipynb` dari awal di Colab (GPU disarankan), kemudian jalankan sel ekspor terakhir. Hasil run baru bisa berbeda dari angka historis.

Ekstrak isi masing-masing ZIP `artifacts_image.zip`, `artifacts_text.zip`, dan `artifacts_tabular.zip` ke **root** proyek, sehingga struktur menjadi:

```text
Lab_Assignment_Modul_6/
  artifacts/
    image/metadata.json
    image/resnet101.weights.h5
    text/metadata.json
    text/config.json
    text/model.safetensors
    text/tokenizer_config.json
    text/tokenizer.json (dan file tokenizer lain hasil save_pretrained)
    tabular/metadata.json
    tabular/preprocessor.joblib
    tabular/tabnet_tl.zip
    tabular/tabnet_scratch.zip
  src/app.py
  extra/app.py
  pyproject.toml
```

ResNet101 menggunakan `save_weights` dan membangun kembali arsitektur identik dari kode, tanpa mengunduh pretrained weights saat inferensi. BERT menggunakan `save_pretrained` termasuk tokenizer, dan TabNet menggunakan `save_model` plus `joblib.dump(prep)`. Tidak menjalankan `.fit()` atau `.fit_transform()` pada input baru. Jangan memuat checkpoint dari sumber tak tepercaya (Joblib/pickle khususnya).

## 3. Setup PDM pada Windows / Antigravity

Buka root folder proyek di Antigravity atau VS Code. Python 3.12 direkomendasikan. PDM yang sudah terpasang saat Codelab dapat digunakan kembali. Jika `pdm` tidak dikenali di PowerShell, jalankan:

```powershell
$env:Path += ";$env:APPDATA\Python\Python310\Scripts"
pdm --version
```

Jika PDM memang belum terinstal: `py -3.10 -m pip install --user pdm` (atau Python yang ada di komputer) lalu tambahkan folder Scripts yang ditampilkan pip ke PATH. Jika Python 3.12 belum tersedia, instal dulu atau gunakan `pdm use 3.11` bila Python 3.11 tersedia. Dari root proyek:

```powershell
pdm use 3.12
pdm install
pdm list
```

`pyproject.toml` sudah dibuat; jangan `pdm init` lagi pada proyek ini. Lockfile dibuat oleh PDM saat instalasi. TensorFlow dipilih sesuai versi yang tercatat pada notebook gambar (2.21.0); BERT dan TabNet dipilih sesuai pin notebook. scikit-learn 1.8.0 dipilih untuk model ekstra yang dilatih pada lingkungan ini. **Periksa `artifacts/tabular/metadata.json`**. Jika versi scikit-learn export TabNet berbeda, ubah pin proyek dengan `pdm add "scikit-learn==VERSI_YANG_TERCATAT"` dan jalankan `pdm run train-extra` untuk menyimpan ulang model ekstra dengan versi yang sama. Jangan mengabaikan peringatan kompatibilitas pickle. Jika versi TensorFlow ekspor berbeda, samakan dengan `metadata.json`. Paket besar (TensorFlow dan PyTorch) memerlukan koneksi dan ruang penyimpanan cukup. Untuk Windows, inferensi CPU sudah cukup; GPU tidak wajib. Alternatif tanpa PDM: `py -3.12 -m venv .venv`, aktifkan, `python -m pip install -r requirements.txt` (namun PDM disarankan sesuai modul).

## 4. Jalankan web utama

```powershell
pdm run start
```

Buka http://localhost:8501. Pilih menu Overview, Image classification, Text sentiment, Tabular classification, dan Extra experiment. Setelah menambahkan model atau memperbarui checkpoint, restart Streamlit agar cache model tidak memakai bobot lama.

- Image: unggah foto batu/kertas/gunting, klik Klasifikasikan gambar. RGB 224x224, bilinear, skala 0–255; preprocess_input ada di jaringan. Augmentasi mati pada inference.
- Text: ketik ulasan Inggris, pilih contoh baru atau tulis sendiri. Normalisasi huruf kecil dan spasi, tokenizer asli BERT, maksimal 128 token, softmax tiga kelas.
- Tabular: isi fitur simulasi sesuai schema training yang diekspor. Imputer, scaler, OneHotEncoder dari `prep` yang sudah di-fit hanya pada train. Bandingkan dua model pada input yang sama. Race dan gender tidak digunakan sesuai notebook. Hanya untuk demonstrasi akademik, bukan keputusan pendapatan/pekerjaan individual.
- Evaluasi: grafik dan metrik historis ditampilkan terpisah dari inferensi aktual. Metadata model ekspor menampilkan hasil run dari checkpoint terkait, bila tersedia.

## 5. Extra model — Flask

Di terminal kedua, root yang sama:

```powershell
pdm run extra
```

Buka http://127.0.0.1:5000. Pilih sampel test atau gambar angka pada grid 8x8 (nilai piksel 0–16). Klik Jalankan prediksi. Flask mengirim input ke pipeline scikit-learn yang dimuat dari Joblib. Model tambahan sudah dilatih dan disimpan. Untuk reproduksi:

```powershell
pdm run train-extra
```

Dataset: `sklearn.datasets.load_digits`, 1.797 gambar 8x8, 10 kelas. Split stratified 80/20 seed 42. StandardScaler dilatih hanya pada train, Logistic Regression dengan max_iter 2000, dievaluasi pada 360 test samples. Accuracy 97,22%, Macro-F1 0,97194 (hasil eksekusi ini). Sampel test di UI bukan data training; gambar bebas pengguna mungkin berbeda dari distribusi Digits. `extra/metrics.json` dan `extra/confusion.png` berasal dari run aktual. Flask development server hanya untuk demo lokal; tidak ada URL publik yang dibuat.

## 6. Hasil historis Modul 5

| Model | Accuracy | Macro F1 | Test |
|---|---:|---:|---:|
| ResNet101 | 1.0000 | 1.0000 | 378 |
| BERT | 0.865649 | 0.808516 | 1965 |
| TabNet TL | 0.821743 | 0.780529 | 6586 |
| TabNet scratch | 0.811570 | 0.770825 | 6586 |

Angka berasal dari output notebook yang dikirim, bukan evaluasi ulang. ResNet101 100% pada test tersebut bukan bukti generalisasi sempurna. TabNet TL unggul sekitar 1,02 poin persentase dari scratch pada test yang sama. BERT recall kelas negative terendah (0,741). Tidak membandingkan angka antar dataset sebagai ranking model.

## 7. Verifikasi sebelum praktikum

```powershell
pdm run verify
```

Lihat `HASIL_PENGUJIAN.txt`. Lingkungan pembuatan tidak menyediakan Streamlit, Flask, TensorFlow, Transformers, PyTorch TabNet, atau PDM; instalasi paket tidak tersedia. Pengujian fungsi preprocessing, validasi input, inferensi ekstra dan sintaks dilakukan dengan paket yang tersedia. Uji browser dan prediksi tiga model utama wajib dilakukan setelah ekspor dan instalasi. Uji masing-masing halaman menggunakan satu input valid dan input kosong/rusak. Pastikan semua artefak tersedia, lihat prediksi dan probabilitas, cek bahwa tidak ada proses training. Untuk Flask, uji satu sampel per kelas dan gambar bebas.

## 8. Checklist penilaian halaman 20

| Komponen | Bobot | Bukti |
|---|---:|---|
| Codelab | 10% | Proyek rekomendasi film terpisah, sudah dikerjakan pada percakapan sebelumnya; tidak diduplikasi di ZIP ini |
| Design dashboard | 15% | Navigasi, layout responsif, area input/hasil, evaluasi terpisah |
| Result deployment | 15% | Kode tiga model lengkap; ekspor checkpoint dan uji runtime masih wajib |
| Extra model | 15% | Eksperimen Digits + model Logistic Regression + server Flask |
| Answering question | 45% | Panduan DEMO_DAN_TANYA_JAWAB.md; mahasiswa menjelaskan langsung kepada asisten |

Nilai aktual ditetapkan asisten praktikum, bukan otomatis 100%.

### Alternatif demo ekstra saja
Jika belum dapat menginstal TensorFlow/PyTorch, server Flask bisa dijalankan di virtual environment Python 3.11/3.12 terpisah dengan `python -m pip install -r extra/requirements.txt` lalu `python extra/app.py`. Ini bukan pengganti deployment tiga model utama.
