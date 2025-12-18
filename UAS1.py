import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# 1. BUAT DATASET NATIVE 
data = {
    "date": [
        "2024-03-01","2024-03-01","2024-03-01","2024-03-02","2024-03-02",
        "2024-03-03","2024-03-03","2024-03-04","2024-03-04","2024-03-05",
        "2024-03-05","2024-03-06","2024-03-06","2024-03-07","2024-03-07",
        "2024-03-08","2024-03-08","2024-03-09","2024-03-09","2024-03-10",
        "2024-03-10","2024-03-11","2024-03-11","2024-03-12","2024-03-12",
        "2024-03-13","2024-03-13","2024-03-14","2024-03-14","2024-03-15"
    ],
    "timestamp": [
        "10:15:50","12:19:22","13:46:00","09:22:11","11:10:33",
        "15:22:19","16:40:55","08:55:10","14:22:41","17:59:10",
        "10:10:10","11:11:11","12:12:12","13:13:13","14:14:14",
        "15:15:15","16:16:16","09:09:09","10:20:30","11:30:40",
        "12:40:50","13:50:00","14:10:20","15:20:30","16:30:40",
        "17:40:50","08:10:20","09:20:30","10:30:40","11:40:50"
    ],
    "cash_type": [
        "card","card","cash","cash","card",
        "cash","card","card","cash","card",
        "cash","card","cash","card","cash",
        "card","cash","card","cash","card",
        "cash","card","cash","card","cash",
        "card","cash","card","cash","card"
    ],
    "customer_id": list(range(1, 31)),
    "money": [
        38.7,38.7,28.9,25.0,42.0,
        35.5,21.0,40.0,31.0,45.0,
        30.0,41.0,27.5,39.0,33.0,
        44.5,29.0,36.0,26.0,48.0,
        34.0,37.5,32.0,43.0,28.0,
        46.0,24.0,40.5,35.0,50.0
    ],
    "coffee_name": [
        "Latte","Hot Chocolate","Americano","Latte","Mocha",
        "Cappuccino","Americano","Latte","Mocha","Cappuccino",
        "Latte","Americano","Mocha","Cappuccino","Latte",
        "Hot Chocolate","Americano","Mocha","Latte","Cappuccino",
        "Americano","Mocha","Latte","Hot Chocolate","Americano",
        "Cappuccino","Latte","Mocha","Americano","Cappuccino"
    ]
}

df = pd.DataFrame(data)

print("=== DATASET NATIVE BERHASIL DIBUAT ===")
print(df.head())

# 2. DATA UNDERSTANDING
print("\n=== INFORMASI DATA ===")
print(df.info())

print("\n=== STATISTIK DESKRIPTIF ===")
print(df.describe(include="all"))

print("\n=== CEK MISSING VALUES ===")
print(df.isnull().sum())

# 3. DATA PREPARATION
# Convert date
df["date"] = pd.to_datetime(df["date"], errors="coerce")

# Buat WeekdaySort (1=Senin ... 7=Minggu)
df["Weekdaysort"] = df["date"].dt.weekday + 1

# One Hot Encoding manual
df_dummy = pd.get_dummies(df["coffee_name"])

# Gabungkan
df_encoded = pd.concat([df_dummy, df[["money", "Weekdaysort"]]], axis=1)

# Matrix fitur
X = df_encoded.to_numpy(dtype=float)

# 4. K-MEANS MANUAL
def kmeans_manual(X, k=3, max_iter=100):
    np.random.seed(42)
    centroids = X[np.random.choice(len(X), k, replace=False)]

    for _ in range(max_iter):
        # Hitung jarak
        distances = np.sqrt(((X[:, None] - centroids)**2).sum(axis=2))
        labels = np.argmin(distances, axis=1)

        # Update centroid
        new_centroids = np.array([X[labels == i].mean(axis=0) for i in range(k)])

        # Berhenti jika tidak berubah
        if np.allclose(centroids, new_centroids):
            break

        centroids = new_centroids

    return labels, centroids

labels, centroids = kmeans_manual(X, k=3)
df["Cluster_ID"] = labels

print("\n=== JUMLAH DATA PER CLUSTER ===")
print(df["Cluster_ID"].value_counts())

# 5. CARI CLUSTER BEST SELLER (UANG TERTINGGI)
cluster_summary = df.groupby("Cluster_ID")["money"].mean().sort_values(ascending=False)
print("\n=== RATA-RATA MONEY PER CLUSTER ===")
print(cluster_summary)

best_cluster = cluster_summary.index[0]
best_seller = df["coffee_name"].value_counts().head(3)


print("\n=== PRODUK BEST SELLER ===")
print(best_seller)

# 6. VISUALISASI
plt.figure(figsize=(8,6))
plt.scatter(df["money"], df["Weekdaysort"], c=df["Cluster_ID"])
plt.xlabel("Money (Harga Kopi)")
plt.ylabel("Weekday Sort (1-7)")
plt.title("Cluster Penjualan Kopi (K-Means Manual)")
plt.grid(True)
plt.show()