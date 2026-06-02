import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Load dataset
df = pd.read_csv('dataset/Mall_Customers.csv')

# Display first 5 rows
print(df.head())
print(df.info())
# Check missing values
print(df.isnull().sum())
# Select important features
X = df[['Annual Income (k$)', 'Spending Score (1-100)']]

print(X.head())
# Scale the data
scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

print(X_scaled[:5])
# Elbow Method

wcss = []

for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, random_state=42)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

# Plot graph
plt.figure(figsize=(8,5))

plt.plot(range(1,11), wcss, marker='o')

plt.title('Elbow Method')
plt.xlabel('Number of Clusters')
plt.ylabel('WCSS')

plt.show()
# Apply K-Means

kmeans = KMeans(n_clusters=5, random_state=42)

df['Cluster'] = kmeans.fit_predict(X_scaled)

print(df.head())
# Visualize clusters

plt.figure(figsize=(10,6))

sns.scatterplot(
    x='Annual Income (k$)',
    y='Spending Score (1-100)',
    hue='Cluster',
    palette='Set2',
    data=df,
    s=100
)

plt.title('Customer Segmentation')

plt.show()
# Cluster analysis

cluster_analysis = df.groupby('Cluster').mean()

print(cluster_analysis)
plt.savefig('customer_segmentation.png')
# Average values of each cluster

cluster_analysis = df.groupby('Cluster').mean(numeric_only=True)

print(cluster_analysis)