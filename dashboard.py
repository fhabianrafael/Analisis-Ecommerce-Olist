
import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# =====================================================
# 1. KONFIGURASI DASHBOARD
# =====================================================

st.set_page_config(
    page_title="Analisis E-Commerce Olist",
    page_icon="📊",
    layout="wide"
)

sns.set_theme(style="whitegrid")

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"

st.title("Analisis Performa Penjualan dan Pengiriman Olist")

st.markdown("""
Dashboard ini menyajikan hasil analisis Brazilian E-Commerce Public
Dataset by Olist, meliputi tren penjualan, ketepatan waktu pengiriman,
kepuasan pelanggan, serta implementasi Machine Learning.
""")

# =====================================================
# 2. MEMUAT DATASET
# =====================================================

@st.cache_data
def load_data():

    orders = pd.read_csv(DATA_DIR / "olist_orders_dataset.csv")
    order_items = pd.read_csv(DATA_DIR / "olist_order_items_dataset.csv")
    payments = pd.read_csv(DATA_DIR / "olist_order_payments_dataset.csv")
    reviews = pd.read_csv(DATA_DIR / "olist_order_reviews_dataset.csv")

    return orders, order_items, payments, reviews


try:
    orders, order_items, payments, reviews = load_data()

except Exception as e:
    st.error(f"Gagal membaca dataset: {e}")
    st.stop()


# =====================================================
# 3. DATA PREPROCESSING
# =====================================================

date_columns = [
    "order_purchase_timestamp",
    "order_approved_at",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "order_estimated_delivery_date"
]

for column in date_columns:
    orders[column] = pd.to_datetime(orders[column], errors="coerce")


# =====================================================
# 4. PERTANYAAN BISNIS 1
# =====================================================

st.header("1. Performa Penjualan")

st.markdown("""
**Pertanyaan Bisnis:**

Bagaimana tren jumlah pesanan dan nilai transaksi
e-commerce Olist dari waktu ke waktu?
""")

# Menghitung total pembayaran setiap pesanan
payment_per_order = (
    payments.groupby("order_id", as_index=False)
    .agg(total_payment=("payment_value", "sum"))
)

# Menggabungkan orders dengan payments
sales_data = orders.merge(
    payment_per_order,
    on="order_id",
    how="left"
)

# Membentuk periode bulanan
sales_data["purchase_month"] = (
    sales_data["order_purchase_timestamp"]
    .dt.to_period("M")
)

# Agregasi bulanan
monthly_sales = (
    sales_data.groupby("purchase_month")
    .agg(
        total_orders=("order_id", "nunique"),
        total_transaction=("total_payment", "sum")
    )
    .reset_index()
)

monthly_sales["purchase_month"] = (
    monthly_sales["purchase_month"].astype(str)
)

# Visualisasi 1: Tren jumlah pesanan
st.subheader("Visualisasi 1 — Tren Jumlah Pesanan Bulanan")

fig, ax = plt.subplots(figsize=(12, 5))

sns.lineplot(
    data=monthly_sales,
    x="purchase_month",
    y="total_orders",
    marker="o",
    ax=ax
)

ax.set_title("Tren Jumlah Pesanan Bulanan")
ax.set_xlabel("Bulan")
ax.set_ylabel("Jumlah Pesanan")
plt.xticks(rotation=45)
plt.tight_layout()

st.pyplot(fig)
plt.close(fig)

st.markdown("""
**Insight:**

Grafik menunjukkan perubahan jumlah pesanan pelanggan dari waktu
ke waktu. Aktivitas pemesanan mulai meningkat sejak awal 2017
dan mencapai tingkat yang relatif tinggi pada akhir 2017.
""")

# Visualisasi 2: Tren nilai pembayaran
st.subheader("Visualisasi 2 — Tren Total Nilai Pembayaran Bulanan")

fig, ax = plt.subplots(figsize=(12, 5))

sns.lineplot(
    data=monthly_sales,
    x="purchase_month",
    y="total_transaction",
    marker="o",
    ax=ax
)

ax.set_title("Tren Total Nilai Pembayaran Bulanan")
ax.set_xlabel("Bulan")
ax.set_ylabel("Total Pembayaran (BRL)")
ax.ticklabel_format(style="plain", axis="y")
plt.xticks(rotation=45)
plt.tight_layout()

st.pyplot(fig)
plt.close(fig)

st.markdown("""
**Insight:**

Nilai pembayaran bulanan menunjukkan pola perubahan yang relatif
serupa dengan jumlah pesanan. Ketika jumlah pesanan meningkat,
nilai pembayaran juga cenderung meningkat.
""")

st.info("""
**Kesimpulan Pertanyaan Bisnis 1**

Tren jumlah pesanan dan total nilai pembayaran bulanan menunjukkan
pola yang relatif sama. Jumlah pesanan dapat menjadi salah satu
indikator perkembangan aktivitas transaksi Olist.
""")


# =====================================================
# 5. PERTANYAAN BISNIS 2
# =====================================================

st.divider()

st.header("2. Ketepatan Waktu Pengiriman dan Kepuasan Pelanggan")

st.markdown("""
**Pertanyaan Bisnis:**

Bagaimana hubungan ketepatan waktu pengiriman dengan tingkat
kepuasan pelanggan?
""")

# Mengambil pesanan delivered dengan tanggal lengkap
delivery_data = orders[
    (orders["order_status"] == "delivered") &
    (orders["order_delivered_customer_date"].notna()) &
    (orders["order_estimated_delivery_date"].notna())
].copy()

# Menghitung selisih tanggal aktual dan estimasi
delivery_data["delivery_difference"] = (
    delivery_data["order_delivered_customer_date"] -
    delivery_data["order_estimated_delivery_date"]
).dt.total_seconds() / 86400

# Menentukan status pengiriman
delivery_data["delivery_status"] = np.where(
    delivery_data["delivery_difference"] > 0,
    "Late",
    "On Time"
)

# Menghitung distribusi pengiriman
delivery_distribution = (
    delivery_data["delivery_status"]
    .value_counts()
    .reindex(["On Time", "Late"], fill_value=0)
    .reset_index()
)

delivery_distribution.columns = [
    "delivery_status",
    "total_orders"
]

delivery_distribution["percentage"] = (
    delivery_distribution["total_orders"] /
    delivery_distribution["total_orders"].sum() * 100
)

# Menghitung rating per pesanan
review_per_order = (
    reviews.groupby("order_id")
    .agg(
        average_review_score=("review_score", "mean")
    )
    .reset_index()
)

# Menggabungkan data pengiriman dan rating
delivery_review = delivery_data.merge(
    review_per_order,
    on="order_id",
    how="inner"
)

# Menghitung rata-rata rating berdasarkan status pengiriman
delivery_satisfaction = (
    delivery_review.groupby("delivery_status")
    .agg(
        total_orders=("order_id", "nunique"),
        average_rating=("average_review_score", "mean")
    )
    .reindex(["On Time", "Late"])
    .reset_index()
)

# Metrik utama
on_time_count = int(
    delivery_distribution.loc[
        delivery_distribution["delivery_status"] == "On Time",
        "total_orders"
    ].iloc[0]
)

late_count = int(
    delivery_distribution.loc[
        delivery_distribution["delivery_status"] == "Late",
        "total_orders"
    ].iloc[0]
)

on_time_percentage = on_time_count / len(delivery_data) * 100
late_percentage = late_count / len(delivery_data) * 100

rating_on_time = delivery_satisfaction.loc[
    delivery_satisfaction["delivery_status"] == "On Time",
    "average_rating"
].iloc[0]

rating_late = delivery_satisfaction.loc[
    delivery_satisfaction["delivery_status"] == "Late",
    "average_rating"
].iloc[0]

col1, col2, col3 = st.columns(3)

col1.metric("Total Pesanan Dianalisis", f"{len(delivery_data):,}")
col2.metric("Pesanan Tepat Waktu", f"{on_time_percentage:.2f}%")
col3.metric("Pesanan Terlambat", f"{late_percentage:.2f}%")

# Visualisasi 3: Distribusi pengiriman
st.subheader("Visualisasi 3 — Distribusi Ketepatan Waktu Pengiriman")

fig, ax = plt.subplots(figsize=(8, 5))

sns.barplot(
    data=delivery_distribution,
    x="delivery_status",
    y="total_orders",
    order=["On Time", "Late"],
    ax=ax
)

ax.set_title("Distribusi Ketepatan Waktu Pengiriman")
ax.set_xlabel("Status Pengiriman")
ax.set_ylabel("Jumlah Pesanan")
plt.tight_layout()

st.pyplot(fig)
plt.close(fig)

st.markdown(f"""
**Insight:**

Dari {len(delivery_data):,} pesanan yang dianalisis,
sebanyak {on_time_count:,} pesanan ({on_time_percentage:.2f}%)
berhasil diterima tepat waktu.

Sementara itu, sebanyak {late_count:,} pesanan
({late_percentage:.2f}%) mengalami keterlambatan.
""")

# Visualisasi 4: Rating pelanggan
st.subheader("Visualisasi 4 — Rata-rata Rating Berdasarkan Ketepatan Pengiriman")

fig, ax = plt.subplots(figsize=(8, 5))

sns.barplot(
    data=delivery_satisfaction,
    x="delivery_status",
    y="average_rating",
    order=["On Time", "Late"],
    ax=ax
)

ax.set_title("Rata-rata Rating Berdasarkan Status Pengiriman")
ax.set_xlabel("Status Pengiriman")
ax.set_ylabel("Rata-rata Rating")
ax.set_ylim(0, 5)
plt.tight_layout()

st.pyplot(fig)
plt.close(fig)

st.markdown(f"""
**Insight:**

Pesanan yang diterima tepat waktu memperoleh rata-rata rating
sebesar {rating_on_time:.2f}, sedangkan pesanan yang terlambat
memperoleh rata-rata rating sebesar {rating_late:.2f}.

Perbedaan tersebut menunjukkan adanya hubungan antara ketepatan
waktu pengiriman dan kepuasan pelanggan.
""")

st.info("""
**Kesimpulan Pertanyaan Bisnis 2**

Pesanan yang mengalami keterlambatan cenderung memperoleh
penilaian lebih rendah dibandingkan pesanan yang diterima tepat waktu.
Oleh karena itu, ketepatan waktu pengiriman merupakan salah satu
aspek penting yang perlu diperhatikan untuk menjaga kepuasan pelanggan.
""")


# =====================================================
# 6. MACHINE LEARNING
# =====================================================

st.divider()

st.header("3. Implementasi Machine Learning")

st.markdown("""
**Algoritma: Decision Tree Classifier**

Model klasifikasi ini digunakan untuk memprediksi kemungkinan
keterlambatan pengiriman berdasarkan karakteristik pesanan.
""")

# Mengambil pesanan dengan informasi pengiriman lengkap
ml_orders = orders[
    (orders["order_status"] == "delivered") &
    (orders["order_delivered_customer_date"].notna()) &
    (orders["order_estimated_delivery_date"].notna())
].copy()

# Agregasi informasi item per pesanan
items_per_order = (
    order_items.groupby("order_id")
    .agg(
        item_count=("order_item_id", "count"),
        total_price=("price", "sum"),
        total_freight=("freight_value", "sum")
    )
    .reset_index()
)

# Menggabungkan data pesanan dan item
ml_data = ml_orders.merge(
    items_per_order,
    on="order_id",
    how="inner"
)

# Membentuk fitur waktu pembelian
ml_data["purchase_month"] = (
    ml_data["order_purchase_timestamp"].dt.month
)

ml_data["purchase_dayofweek"] = (
    ml_data["order_purchase_timestamp"].dt.dayofweek
)

ml_data["purchase_hour"] = (
    ml_data["order_purchase_timestamp"].dt.hour
)

# Menghitung estimasi durasi pengiriman
ml_data["estimated_delivery_days"] = (
    ml_data["order_estimated_delivery_date"] -
    ml_data["order_purchase_timestamp"]
).dt.total_seconds() / 86400

# Membentuk target
ml_data["delivery_target"] = (
    ml_data["order_delivered_customer_date"] >
    ml_data["order_estimated_delivery_date"]
).astype(int)

# Menentukan fitur
features = [
    "purchase_month",
    "purchase_dayofweek",
    "purchase_hour",
    "estimated_delivery_days",
    "item_count",
    "total_price",
    "total_freight"
]

X = ml_data[features]
y = ml_data["delivery_target"]

# Membagi data training dan testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Membuat dan melatih model
model = DecisionTreeClassifier(
    random_state=42,
    class_weight="balanced"
)

model.fit(X_train, y_train)

# Melakukan prediksi
y_pred = model.predict(X_test)

# Evaluasi model
report = classification_report(
    y_test,
    y_pred,
    target_names=["On Time", "Late"],
    output_dict=True,
    zero_division=0
)

accuracy = report["accuracy"]
late_precision = report["Late"]["precision"]
late_recall = report["Late"]["recall"]
late_f1 = report["Late"]["f1-score"]

# Metrik model
st.subheader("Ringkasan Model")

col1, col2, col3 = st.columns(3)

col1.metric("Jumlah Data", f"{len(ml_data):,}")
col2.metric("Jumlah Fitur", len(features))
col3.metric("Accuracy", f"{accuracy * 100:.2f}%")

st.markdown("""
**Fitur yang digunakan:**

- Bulan pembelian
- Hari pembelian
- Jam pembelian
- Estimasi durasi pengiriman
- Jumlah barang
- Total harga produk
- Total biaya pengiriman
""")

# Visualisasi 5: Distribusi target
st.subheader("Visualisasi 5 — Distribusi Target Machine Learning")

target_distribution = (
    y.value_counts()
    .reindex([0, 1], fill_value=0)
    .rename(index={0: "On Time", 1: "Late"})
    .reset_index()
)

target_distribution.columns = [
    "delivery_status",
    "total_orders"
]

target_distribution["percentage"] = (
    target_distribution["total_orders"] /
    target_distribution["total_orders"].sum() * 100
)

fig, ax = plt.subplots(figsize=(8, 5))

sns.barplot(
    data=target_distribution,
    x="delivery_status",
    y="total_orders",
    order=["On Time", "Late"],
    ax=ax
)

ax.set_title("Distribusi Target Machine Learning")
ax.set_xlabel("Target Pengiriman")
ax.set_ylabel("Jumlah Pesanan")
plt.tight_layout()

st.pyplot(fig)
plt.close(fig)

st.markdown(f"""
**Insight:**

Dataset Machine Learning terdiri dari {len(ml_data):,} pesanan.
Sebanyak {(y == 0).sum():,} pesanan ({(y == 0).mean() * 100:.2f}%)
termasuk kelas On Time, sedangkan {(y == 1).sum():,} pesanan
({(y == 1).mean() * 100:.2f}%) termasuk kelas Late.

Distribusi ini menunjukkan ketidakseimbangan kelas karena jumlah
pesanan tepat waktu jauh lebih besar dibandingkan pesanan terlambat.
""")

# Classification report
st.subheader("Evaluasi Performa Model")

evaluation_data = pd.DataFrame({
    "Metrik": ["Precision", "Recall", "F1-Score"],
    "On Time": [
        report["On Time"]["precision"],
        report["On Time"]["recall"],
        report["On Time"]["f1-score"]
    ],
    "Late": [
        report["Late"]["precision"],
        report["Late"]["recall"],
        report["Late"]["f1-score"]
    ]
})

st.dataframe(
    evaluation_data.style.format({
        "On Time": "{:.2f}",
        "Late": "{:.2f}"
    }),
    use_container_width=True,
    hide_index=True
)

st.markdown(f"""
**Insight Evaluasi:**

- Precision kelas Late: {late_precision:.2f}
- Recall kelas Late: {late_recall:.2f}
- F1-score kelas Late: {late_f1:.2f}

Recall menunjukkan seberapa banyak pesanan terlambat yang berhasil
dideteksi oleh model. Nilai recall yang rendah menunjukkan bahwa
model masih kesulitan mengidentifikasi pesanan terlambat.
""")

# Visualisasi 6: Confusion Matrix
st.subheader("Visualisasi 6 — Confusion Matrix")

fig, ax = plt.subplots(figsize=(7, 5))

ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred,
    display_labels=["On Time", "Late"],
    cmap="Blues",
    values_format="d",
    ax=ax
)

ax.set_title("Confusion Matrix - Decision Tree Classifier")
plt.tight_layout()

st.pyplot(fig)
plt.close(fig)

cm = confusion_matrix(y_test, y_pred)

st.markdown(f"""
**Insight Confusion Matrix:**

- Pesanan On Time yang diprediksi benar: {cm[0, 0]:,}
- Pesanan On Time yang salah diprediksi Late: {cm[0, 1]:,}
- Pesanan Late yang salah diprediksi On Time: {cm[1, 0]:,}
- Pesanan Late yang berhasil dideteksi: {cm[1, 1]:,}
""")

st.info(f"""
**Kesimpulan Machine Learning**

Decision Tree Classifier memperoleh accuracy sebesar
{accuracy * 100:.0f}%, tetapi precision, recall, dan F1-score
pada kelas Late hanya sekitar {late_f1:.2f}.

Model masih kesulitan mendeteksi pesanan yang mengalami keterlambatan.
Rendahnya performa ini salah satunya berkaitan dengan ketidakseimbangan
data serta kemungkinan keterbatasan fitur yang digunakan.
""")

# =====================================================
# 7. FOOTER
# =====================================================

st.divider()

st.caption("""
Proyek Analisis Data: Brazilian E-Commerce Public Dataset by Olist

Nama: Fhabian Rafael
""")
