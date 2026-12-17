# Panduan demo dan tanya jawab

## Urutan demo (5–7 menit)
1. Buka terminal, tunjukkan `pdm --version`, `pdm list`, `pyproject.toml`, `pdm run start`. Buka Overview: status model dan angka historis.
2. Image: unggah foto batu/kertas/gunting yang belum dipakai melatih model. Tunjukkan prediksi dan probabilitas; jelaskan ukuran 224x224 dan preprocessing internal ResNet101.
3. Text: masukkan ulasan bahasa Inggris baru, contoh positif dan negatif. Jelaskan tokenizer BERT yang sama dengan training, 128 token, dan softmax.
4. Tabular: isi fitur contoh, jalankan perbandingan TL dan scratch. Jelaskan imputer, scaler, one-hot dan transform 98 fitur. Jangan menganggap hasil prediksi individual sebagai keputusan pendapatan nyata.
5. Extra: buka server Flask di port 5000, pilih sampel angka dan gambar sendiri. Tunjukkan output dari model yang sudah disimpan.
6. Tunjukkan tab evaluasi, perbedaan hasil test historis dan prediksi baru, dan batasan masing-masing model.

## Pertanyaan asisten (45%)

**Apa tujuan deployment?** Menggunakan model yang telah dilatih agar pengguna dapat melakukan prediksi lewat antarmuka web, tanpa menjalankan notebook training setiap kali.

**Mengapa PDM?** Untuk mengelola environment, versi Python, dan dependencies melalui pyproject.toml dan lockfile. Memudahkan instalasi ulang yang konsisten.

**Apa perbedaan training dengan inference?** Training memperbarui parameter model. Inference memuat parameter yang telah disimpan dan menjalankan forward/predict pada input baru. Tidak ada `.fit()` di dashboard.

**Kenapa preprocessing harus sama?** Karena model belajar dari representasi tertentu. Jika skala, urutan fitur, tokenizer, atau ukuran gambar berubah, prediksi dapat salah. Preprocessor TabNet di-fit pada train saja dan disimpan.

**Bagaimana ResNet101 bekerja?** Backbone pretrained ImageNet digunakan sebagai feature extractor dan dibekukan; GlobalAveragePooling, Dense 128 ReLU, Dropout 0.3 dan softmax tiga kelas dilatih. Input RGB 224x224, skala 0–255; preprocess_input internal. Augmentasi hanya aktif saat training.

**Bagaimana BERT bekerja?** Tokenizer `bert-base-uncased`, input token maksimal 128, representasi konteks transformer lalu classifier negative/neutral/positive. Fine-tuning tiga epoch dan checkpoint dipilih berdasarkan validation loss terbaik, bukan test accuracy. Rating bukan fitur.

**Apa perbedaan dua TabNet?** TL diawali unsupervised pretraining yang merekonstruksi fitur yang dimasking, lalu fine-tuning supervised. Scratch langsung supervised dari bobot awal. Preprocessor dan test set sama. Hasil historis TL 82,17%, scratch 81,16%; tidak otomatis berlaku pada semua dataset.

**Mengapa model ekstra berbeda?** Logistic Regression adalah klasifikasi linier multikelas; dataset Digits berisi 1.797 gambar 8x8 angka 0–9 yang berbeda dari dataset batu/kertas/gunting. StandardScaler + classifier disimpan dalam satu pipeline; test accuracy 97,22% dan macro F1 0,97194.

**Streamlit vs Flask?** Streamlit menyediakan widget dashboard dari Python. Flask menangani route HTTP; HTML/CSS/JS mengirim input JSON ke `/predict`, backend menjalankan model dan mengembalikan hasil JSON.

**Apa itu Accuracy, Macro F1, confidence?** Accuracy adalah proporsi prediksi benar. Macro F1 rata-rata F1 setiap kelas dengan bobot sama. Confidence di UI adalah probabilitas keluaran model untuk kelas tertentu, bukan jaminan kebenaran dan bukan accuracy.

**Apa keterbatasannya?** Model gambar diuji pada dataset terbatas; foto dunia nyata bisa berbeda. BERT dapat salah membaca ironi, ulasan campuran dan konteks panjang. TabNet memiliki ketidakseimbangan kelas dan tidak untuk keputusan individu. Digits mengharapkan pola gambar kecil yang menyerupai dataset training. Angka notebook berasal dari run sebelumnya; checkpoint ekspor baru bisa memiliki hasil berbeda.
