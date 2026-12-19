# Analisis Performa Penjualan dan Pengiriman pada Brazilian E-Commerce Olist

Proyek ini bertujuan untuk menganalisis tren jumlah pesanan dan nilai transaksi serta hubungan antara ketepatan waktu pengiriman dengan kepuasan pelanggan pada Brazilian E-Commerce Public Dataset by Olist. Selain analisis data, proyek ini juga menerapkan algoritma Decision Tree Classifier untuk memprediksi kemungkinan keterlambatan pengiriman.

---

## Dataset yang Digunakan

Dataset yang digunakan adalah [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) dari Kaggle.
Proyek ini menggunakan empat tabel utama:
- `orders`: Informasi pesanan dan tanggal pengiriman.
- `order_items`: Informasi barang dalam setiap pesanan.
- `payments`: Informasi pembayaran transaksi.
- `reviews`: Informasi penilaian pelanggan terhadap pesanan.

## Cara Menjalankan Notebook dan Dashboard

### 1. Menjalankan Notebook

1. Buka file notebook (`.ipynb`) melalui Google Colab atau Jupyter Notebook.
2. Pastikan dataset Olist tersedia dan sesuaikan lokasi file dataset pada kode program.
3. Jalankan setiap sel kode secara berurutan.

### 2. Menjalankan Dashboard

Pastikan Python sudah terinstal, kemudian jalankan perintah berikut pada terminal di folder proyek:

1. Instal seluruh library yang dibutuhkan:
   ```bash
   pip install -r requirements.txt
2. Jalankan Dashboard Streamlit:
  py -m streamlit run dashboard.py

## Ringkasan Insight Hasil Analisis

### 1. Performa Penjualan
Tren jumlah pesanan dan total nilai pembayaran bulanan menunjukkan pola yang relatif sama. Ketika jumlah pesanan meningkat, nilai pembayaran juga cenderung meningkat. Aktivitas pemesanan mulai meningkat sejak awal 2017 dan mencapai tingkat yang relatif tinggi pada akhir 2017.

### 2. Ketepatan Waktu Pengiriman dan Kepuasan Pelanggan
Sebanyak 91,89% pesanan berhasil diterima tepat waktu, sedangkan 8,11% mengalami keterlambatan. Pesanan yang diterima tepat waktu memperoleh rata-rata rating sekitar 4,3, sementara pesanan terlambat memperoleh rata-rata rating sekitar 2,5. Hal ini menunjukkan adanya hubungan antara ketepatan waktu pengiriman dan kepuasan pelanggan.

### 3. Machine Learning Implementation
Algoritma Decision Tree Classifier memperoleh accuracy sebesar 86%. Namun, precision, recall, dan F1-score untuk kelas keterlambatan (Late) hanya sebesar 0,15. Model masih kesulitan mendeteksi pesanan yang mengalami keterlambatan, salah satunya karena distribusi data yang tidak seimbang.

