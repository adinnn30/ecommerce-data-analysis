import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

sns.set(style="whitegrid")
st.set_page_config(page_title="E-Commerce Analytics Dashboard", layout="wide")

# 1. Load Data menggunakan path absolut agar aman di lokal maupun Streamlit Cloud
current_dir = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.join(current_dir, "main_data.csv")

@st.cache_data
def load_data():
    df = pd.read_csv(data_path)
    df["order_purchase_timestamp"] = pd.to_datetime(df["order_purchase_timestamp"])
    return df

all_df = load_data()

# 2. Sidebar Filter Rentang Tanggal
min_date = all_df["order_purchase_timestamp"].min().date()
max_date = all_df["order_purchase_timestamp"].max().date()

with st.sidebar:
    st.title("Filter Analisis")
    date_range = st.date_input(
        label="Rentang Tanggal Transaksi",
        min_value=min_date,
        max_value=max_date,
        value=(min_date, max_date)
    )

# Menangani pilihan tanggal agar tidak error saat pengguna memilih tanggal awal/akhir
if isinstance(date_range, tuple) and len(date_range) == 2:
    start_date, end_date = date_range
elif isinstance(date_range, tuple) and len(date_range) == 1:
    start_date = end_date = date_range[0]
else:
    start_date = end_date = date_range

main_df = all_df[
    (all_df["order_purchase_timestamp"].dt.date >= start_date) &
    (all_df["order_purchase_timestamp"].dt.date <= end_date)
]

# 3. Header & Metrik Utama (KPI)
st.title("E-Commerce Public Dataset Dashboard")
st.markdown("Analisis Performa Penjualan, Kategori Produk, Demografi, dan Segmentasi Pelanggan (RFM)")

col1, col2, col3 = st.columns(3)
with col1:
    total_orders = main_df["order_id"].nunique()
    st.metric("Total Pesanan (Orders)", value=f"{total_orders:,}")
with col2:
    total_revenue = main_df["price"].sum()
    st.metric("Total Pendapatan (BRL)", value=f"{total_revenue:,.2f} BRL")
with col3:
    total_customers = main_df["customer_unique_id"].nunique()
    st.metric("Total Pelanggan Unik", value=f"{total_customers:,}")

st.divider()

# 4. Visualisasi Pertanyaan 1: Tren Pesanan & Pendapatan Bulanan
st.subheader("1. Tren Pesanan & Pendapatan Bulanan")
monthly_df = main_df.resample(rule="ME", on="order_purchase_timestamp").agg({
    "order_id": "nunique",
    "price": "sum"
}).reset_index()
monthly_df["year_month"] = monthly_df["order_purchase_timestamp"].dt.strftime("%Y-%m")

fig1, ax1 = plt.subplots(nrows=1, ncols=2, figsize=(16, 5))

ax1[0].plot(monthly_df["year_month"], monthly_df["order_id"], marker="o", linewidth=2, color="#2B5C8F")
ax1[0].set_title("Jumlah Pesanan per Bulan", fontsize=13, fontweight="bold")
ax1[0].set_ylabel("Jumlah Order")
ax1[0].tick_params(axis="x", rotation=45)

ax1[1].plot(monthly_df["year_month"], monthly_df["price"], marker="o", linewidth=2, color="#2B5C8F")
ax1[1].set_title("Total Pendapatan per Bulan (BRL)", fontsize=13, fontweight="bold")
ax1[1].set_ylabel("Pendapatan (BRL)")
ax1[1].tick_params(axis="x", rotation=45)

plt.tight_layout()
st.pyplot(fig1)

# 5. Visualisasi Pertanyaan 2A: Top 5 vs Bottom 5 Kategori Produk
st.subheader("2. Performa Kategori Produk (Terlaris vs Terendah)")
cat_df = (
    main_df[main_df["product_category_name_english"] != "unknown"]
    .groupby("product_category_name_english")["order_item_id"]
    .count()
    .reset_index(name="total_sales")
)

if not cat_df.empty:
    best_cat = cat_df.sort_values(by="total_sales", ascending=False).head(5)
    worst_cat = cat_df.sort_values(by="total_sales", ascending=True).head(5)

    fig2, ax2 = plt.subplots(nrows=1, ncols=2, figsize=(18, 5))
    palette_best = ["#2B5C8F"] + ["#D3D3D3"] * (len(best_cat) - 1)
    palette_worst = ["#D9534F"] + ["#D3D3D3"] * (len(worst_cat) - 1)

    sns.barplot(
        x="total_sales", y="product_category_name_english",
        hue="product_category_name_english", data=best_cat,
        palette=palette_best, legend=False, ax=ax2[0]
    )
    ax2[0].set_title("Top 5 Kategori Terlaris", fontsize=13, fontweight="bold")
    ax2[0].set_xlabel("Jumlah Item Terjual")
    ax2[0].set_ylabel(None)

    sns.barplot(
        x="total_sales", y="product_category_name_english",
        hue="product_category_name_english", data=worst_cat,
        palette=palette_worst, legend=False, ax=ax2[1]
    )
    ax2[1].set_title("Bottom 5 Kategori Terendah", fontsize=13, fontweight="bold")
    ax2[1].set_xlabel("Jumlah Item Terjual")
    ax2[1].set_ylabel(None)
    ax2[1].invert_xaxis()
    ax2[1].yaxis.set_label_position("right")
    ax2[1].yaxis.tick_right()

    plt.tight_layout()
    st.pyplot(fig2)

# 6. Visualisasi Pertanyaan 2B & Analisis Lanjutan: State & Segmentasi RFM
st.subheader("3. Demografi Negara Bagian & Segmentasi Pelanggan (RFM)")
col_left, col_right = st.columns(2)

with col_left:
    bystate_df = (
        main_df.groupby("customer_state")["customer_unique_id"]
        .nunique()
        .reset_index(name="customer_count")
        .sort_values(by="customer_count", ascending=False)
        .head(10)
    )
    if not bystate_df.empty:
        fig3, ax3 = plt.subplots(figsize=(8, 5))
        colors_state = ["#2B5C8F"] + ["#D3D3D3"] * (len(bystate_df) - 1)
        sns.barplot(
            x="customer_count", y="customer_state",
            hue="customer_state", data=bystate_df,
            palette=colors_state, legend=False, ax=ax3
        )
        ax3.set_title("Top 10 Negara Bagian (State) Pelanggan", fontsize=13, fontweight="bold")
        ax3.set_xlabel("Jumlah Pelanggan Unik")
        ax3.set_ylabel(None)
        plt.tight_layout()
        st.pyplot(fig3)

with col_right:
    if not main_df.empty:
        rfm_df = main_df.groupby(by="customer_unique_id", as_index=False).agg({
            "order_purchase_timestamp": "max",
            "order_id": "nunique",
            "price": "sum"
        })
        rfm_df.columns = ["customer_id", "max_order_timestamp", "frequency", "monetary"]
        rfm_df["max_order_timestamp"] = rfm_df["max_order_timestamp"].dt.date
        recent_date = main_df["order_purchase_timestamp"].dt.date.max()
        rfm_df["recency"] = rfm_df["max_order_timestamp"].apply(lambda x: (recent_date - x).days)

        def segment_customer(row):
            if row["frequency"] > 2 and row["monetary"] >= 300:
                return "Loyal High-Value"
            elif row["frequency"] > 1:
                return "Repeat Customer"
            elif row["recency"] <= 90:
                return "Recent One-Time Buyer"
            else:
                return "Inactive / Low-Value"

        rfm_df["customer_segment"] = rfm_df.apply(segment_customer, axis=1)
        seg_counts = rfm_df["customer_segment"].value_counts().reset_index()
        seg_counts.columns = ["customer_segment", "total_customers"]

        fig4, ax4 = plt.subplots(figsize=(8, 5))
        colors_seg = ["#2B5C8F"] + ["#D3D3D3"] * (len(seg_counts) - 1)
        sns.barplot(
            x="total_customers", y="customer_segment",
            hue="customer_segment", data=seg_counts,
            palette=colors_seg, legend=False, ax=ax4
        )
        ax4.set_title("Distribusi Segmen Pelanggan (Manual Grouping RFM)", fontsize=13, fontweight="bold")
        ax4.set_xlabel("Jumlah Pelanggan Unik")
        ax4.set_ylabel(None)
        plt.tight_layout()
        st.pyplot(fig4)

st.caption("Copyright © 2026 - Proyek Analisis Data E-Commerce")
