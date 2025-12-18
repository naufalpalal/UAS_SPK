import streamlit as st
import matplotlib.pyplot as plt
import UAS1

df = UAS1.df  # ambil dataframe hasil clustering

# SETUP HALAMAN
st.set_page_config(
    page_title="Clustering Penjualan Kopi",
    layout="centered"
)

st.title("☕ Clustering Penjualan Kopi")
st.caption("Hasil Analisis Menggunakan K-Means Manual")

# DATASET
st.subheader("📄 Dataset Penjualan Kopi")
st.dataframe(df, use_container_width=True)

# RINGKASAN CLUSTER
st.subheader("📊 Ringkasan Cluster")

col1, col2 = st.columns(2)

with col1:
    st.markdown("**Jumlah Data per Cluster**")
    st.write(df["Cluster_ID"].value_counts())

with col2:
    st.markdown("**Rata-rata Harga per Cluster**")
    st.write(df.groupby("Cluster_ID")["money"].mean())

# BEST SELLER
st.subheader("🏆 Produk Best Seller (Berdasarkan Jumlah Transaksi)")

best_seller = df["coffee_name"].value_counts().head(3)
st.write(best_seller)

# VISUALISASI
st.subheader("📈 Visualisasi Clustering")

fig, ax = plt.subplots(figsize=(8, 6))
ax.scatter(
    df["money"],
    df["Weekdaysort"],
    c=df["Cluster_ID"]
)
ax.set_xlabel("Money (Harga Kopi)")
ax.set_ylabel("Weekday Sort (1–7)")
ax.set_title("Cluster Penjualan Kopi (K-Means Manual)")
ax.grid(True)

st.pyplot(fig)

# FOOTER
st.markdown("---")
st.caption("UAS Data Mining | K-Means Manual | Python")