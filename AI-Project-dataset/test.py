import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

df = pd.read_csv('dataset_unsupervised.csv')

# Prepare
X = df[['Umur','Pembelian_per_bulan']].values
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# KMeans k=3
k = 3
km = KMeans(n_clusters=k, random_state=42, n_init=10)
km.fit(X_scaled)
df['cluster'] = km.labels_

# Centers back to original units
centers_orig = scaler.inverse_transform(km.cluster_centers_)
centers_df = pd.DataFrame(centers_orig, columns=['Umur','Pembelian_per_bulan'])
print("Cluster centers (original units):")
print(centers_df)

# Summary per cluster
print(df.groupby('cluster').agg({
    'Umur': ['count','mean','median','min','max'],
    'Pembelian_per_bulan': ['mean','median','min','max']
}).round(2))

# Plot
plt.figure(figsize=(8,6))
plt.scatter(df['Umur'], df['Pembelian_per_bulan'], c=df['cluster'], alpha=0.6)
plt.scatter(centers_orig[:,0], centers_orig[:,1], s=200, marker='X', edgecolor='k')
plt.xlabel('Umur')
plt.ylabel('Pembelian per bulan')
plt.title('KMeans clusters (k=3)')
plt.show()
