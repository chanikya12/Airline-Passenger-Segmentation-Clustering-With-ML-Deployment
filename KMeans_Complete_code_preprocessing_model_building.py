import pandas as pd
import numpy as np
from sklearn.preprocessing import PowerTransformer, RobustScaler
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics import silhouette_score
from sklearn import metrics
from kneed import KneeLocator
from scipy.cluster.hierarchy import linkage, dendrogram
import random
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import warnings
warnings.filterwarnings('ignore')


#  1. LOAD DATA

df_new = pd.read_csv(r"C:/Users/pchan/Downloads/Dataset (6)/Dataset/AirTraffic_Passenger_Statistics.csv")
print("Original shape:", df_new.shape)
print(df_new.head())
print(df_new.info())
print(df_new.describe())

#  2. EDA — UNIVARIATE ANALYSIS

# 2.1 Passenger Count Distribution
plt.figure(figsize=(14, 5))
plt.subplot(1, 2, 1)
plt.hist(df_new['Passenger Count'], bins=50, color='steelblue', edgecolor='black')
plt.title('Passenger Count Distribution')
plt.xlabel('Passenger Count')
plt.ylabel('Frequency')

plt.subplot(1, 2, 2)
sns.boxplot(y=df_new['Passenger Count'], color='lightcoral')
plt.title('Passenger Count Boxplot')
plt.tight_layout()
plt.show()

# 2.2 Top 10 Airlines by Total Passengers
plt.figure(figsize=(12, 5))
top_airlines = df_new.groupby('Operating Airline')['Passenger Count'].sum().nlargest(10)
top_airlines.plot(kind='bar', color='teal', edgecolor='black')
plt.title('Top 10 Airlines by Total Passengers')
plt.xlabel('Airline')
plt.ylabel('Total Passengers')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()

# 2.3 Passengers by GEO Region
plt.figure(figsize=(10, 5))
region_counts = df_new.groupby('GEO Region')['Passenger Count'].sum().sort_values(ascending=False)
region_counts.plot(kind='bar', color='mediumpurple', edgecolor='black')
plt.title('Total Passengers by GEO Region')
plt.xlabel('GEO Region')
plt.ylabel('Total Passengers')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()

# 2.4 Passengers by Terminal
plt.figure(figsize=(10, 5))
terminal_counts = df_new.groupby('Terminal')['Passenger Count'].sum().sort_values(ascending=False)
terminal_counts.plot(kind='bar', color='darkorange', edgecolor='black')
plt.title('Total Passengers by Terminal')
plt.xlabel('Terminal')
plt.ylabel('Total Passengers')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()

# 2.5 Year-wise Passenger Trend
plt.figure(figsize=(10, 5))
year_counts = df_new.groupby('Year')['Passenger Count'].sum()
year_counts.plot(kind='line', marker='o', color='crimson')
plt.title('Year-wise Passenger Trend')
plt.xlabel('Year')
plt.ylabel('Total Passengers')
plt.grid(True)
plt.tight_layout()
plt.show()

# 2.6 Month-wise Passenger Distribution
plt.figure(figsize=(12, 5))
month_order = ['January','February','March','April','May','June',
               'July','August','September','October','November','December']
month_counts = df_new.groupby('Month')['Passenger Count'].sum().reindex(month_order)
month_counts.plot(kind='bar', color='seagreen', edgecolor='black')
plt.title('Month-wise Passenger Distribution')
plt.xlabel('Month')
plt.ylabel('Total Passengers')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()

# 2.7 Boarding Area Distribution
plt.figure(figsize=(10, 5))
boarding_counts = df_new.groupby('Boarding Area')['Passenger Count'].sum().sort_values(ascending=False)
boarding_counts.plot(kind='bar', color='slateblue', edgecolor='black')
plt.title('Total Passengers by Boarding Area')
plt.xlabel('Boarding Area')
plt.ylabel('Total Passengers')
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

#  3. EDA — BIVARIATE ANALYSIS

# 3.1 GEO Region vs Passenger Count (Boxplot)
plt.figure(figsize=(14, 6))
sns.boxplot(data=df_new, x='GEO Region', y='Passenger Count', palette='Set2')
plt.title('Passenger Count by GEO Region')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()

# 3.2 Terminal vs Passenger Count
plt.figure(figsize=(12, 5))
sns.boxplot(data=df_new, x='Terminal', y='Passenger Count', palette='Set3')
plt.title('Passenger Count by Terminal')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()

# 3.3 Year vs Region Heatmap
plt.figure(figsize=(14, 6))
pivot_heatmap = df_new.groupby(['Year', 'GEO Region'])['Passenger Count'].sum().unstack(fill_value=0)
sns.heatmap(pivot_heatmap, annot=True, fmt='.0f', cmap='YlOrRd')
plt.title('Passenger Count — Year vs GEO Region')
plt.tight_layout()
plt.show()

# 3.4 Top 10 Airlines vs GEO Region
plt.figure(figsize=(14, 6))
top10 = df_new.groupby('Operating Airline')['Passenger Count'].sum().nlargest(10).index
df_top10 = df_new[df_new['Operating Airline'].isin(top10)]
pivot_top10 = df_top10.groupby(['Operating Airline', 'GEO Region'])['Passenger Count'].sum().unstack(fill_value=0)
pivot_top10.plot(kind='bar', stacked=True, figsize=(14, 6), colormap='tab10')
plt.title('Top 10 Airlines — Passenger Count by GEO Region')
plt.xlabel('Airline')
plt.ylabel('Passenger Count')
plt.xticks(rotation=45, ha='right')
plt.legend(loc='upper right')
plt.tight_layout()
plt.show()

#  4. DATA PREPROCESSING

# Step 1: Remove Duplicates
df_clean = df_new.drop_duplicates(keep='first')
print("After removing duplicates:", df_clean.shape)

# Step 2: Impute Missing IATA Codes
iata_map = {'Boeing Company'  : 'BOE','Servisair'       : 'SVS','Pacific Aviation': 'BL','Swissport USA'   : 'LX'}
df_clean['Operating Airline IATA Code'] = df_clean['Operating Airline IATA Code'].fillna( df_clean['Operating Airline'].map(iata_map))
print("Missing after imputation:", df_clean['Operating Airline IATA Code'].isnull().sum())

# Step 3: Drop Unwanted Column
df_cleaned = df_clean.drop(['Activity Period'], axis=1)
print("After dropping Activity Period:", df_cleaned.shape)

# Step 4: Quantile Binning 
df_cleaned = df_cleaned.copy()
df_cleaned['Passenger Count'] = pd.qcut(df_cleaned['Passenger Count'], q=10, labels=False)
print("After quantile binning done")

# Step 5: Pivot — one row per Airline x GEO Region
grouped = df_cleaned.groupby(['Operating Airline', 'GEO Region'])['Passenger Count'] \
                    .sum().unstack(fill_value=0)
print("Pivot shape:", grouped.shape)

# Step 6: Yeo-Johnson Transformation
pt   = PowerTransformer(method='yeo-johnson')
data = pt.fit_transform(grouped)

# Step 7: Robust Scaler
scaler    = RobustScaler()
air_clean = pd.DataFrame(scaler.fit_transform(data),
                         columns=grouped.columns,
                         index=grouped.index)
print("Final air_clean shape:", air_clean.shape)

pickle.dump(pt, open('pt.pkl', 'wb'))
pickle.dump(scaler, open('scaler.pkl', 'wb'))


#  5. MODEL BUILDING — KMEANS

# Step 8: KMeans with Random K Values (Silhouette method)
k_values        = list(range(2, 65))
random_k_values = random.sample(k_values, 45)
best_k, best_score = None, -1
TWSS = []

for k in random_k_values:
    kmeans = KMeans(n_clusters=k, init='k-means++', random_state=78, n_init=10)
    labels = kmeans.fit_predict(air_clean)
    score  = silhouette_score(air_clean, labels) if len(set(labels)) > 1 else -1
    TWSS.append((k, kmeans.inertia_))
    if score > best_score:
        best_score = score
        best_k     = k

print("Best K (Silhouette) :", best_k)
print("Best Silhouette     :", (best_score))

# Step 9: Elbow Plot
TWSS_sorted = sorted(TWSS, key=lambda x: x[0])
k_values_sorted, inertia_values = zip(*TWSS_sorted)

plt.figure(figsize=(10, 6))
plt.plot(k_values_sorted, inertia_values, 'ro-')
plt.xlabel("Number of Clusters")
plt.ylabel("Total Within Cluster Sum of Squares")
plt.title("Elbow Method Scree Plot")
plt.grid(True)
plt.show()

# Step 10: Knee Locator
inertia_list = []
for k in range(2, 65):
    km = KMeans(n_clusters=k, init='k-means++', max_iter=300, n_init=10, random_state=78)
    km.fit(air_clean)
    inertia_list.append(km.inertia_)

k1          = KneeLocator(range(2, 65), inertia_list, curve='convex', direction='decreasing')
best_k_knee = k1.elbow
print("Best K (Knee Method):", best_k_knee)

plt.figure(figsize=(12, 6))
plt.style.use('ggplot')
plt.plot(range(2, 65), inertia_list, marker='o', linestyle='-')
plt.xticks(range(2, 65))
plt.ylabel("Inertia")
plt.xlabel("Number of Clusters (k)")
plt.axvline(x=best_k_knee, color='r', linestyle='--', label=f'Knee at k={best_k_knee}')
plt.legend()
plt.title("Knee Method for Optimal K")
plt.show()

# Step 11: Final KMeans Model
final_k     = best_k_knee if best_k_knee else best_k
final_model = KMeans(n_clusters=final_k, init='k-means++',
                     max_iter=300, random_state=78, n_init=10)
final_model.fit(air_clean)
print("Final K              :", final_k)
print("Final Cluster Labels :", np.unique(final_model.labels_))

# Step 12: KMeans Evaluation Metrics
sil_km = metrics.silhouette_score(air_clean, final_model.labels_)
cal_km = metrics.calinski_harabasz_score(air_clean, final_model.labels_)
dav_km = metrics.davies_bouldin_score(air_clean, final_model.labels_)
print("Silhouette Score        :", (sil_km))
print("Calinski Harabasz Score :", (cal_km))
print("Davies Bouldin Score    :", (dav_km))

#  6. MODEL BUILDING — DBSCAN


dbscan = DBSCAN(eps=0.5, min_samples=2)
db_labels = dbscan.fit_predict(air_clean)

n_clusters_db = len(set(db_labels)) - (1 if -1 in db_labels else 0)
n_noise       = list(db_labels).count(-1)
print("Estimated number of clusters :", n_clusters_db)
print("Estimated number of noise pts:", n_noise)

if n_clusters_db > 1:
    sil_db = metrics.silhouette_score(air_clean, db_labels)
    cal_db = metrics.calinski_harabasz_score(air_clean, db_labels)
    dav_db = metrics.davies_bouldin_score(air_clean, db_labels)
    print("Silhouette Score        :",(sil_db))
    print("Calinski Harabasz Score :",(cal_db))
    print("Davies Bouldin Score    :",(dav_db))
else:
    sil_db = cal_db = dav_db = None
    print("Not enough clusters for evaluation — try tuning eps and min_samples")

# Try multiple eps values to find best DBSCAN params
print("\nTuning DBSCAN eps parameter:")
for eps_val in [0.3, 0.5, 0.8, 1.0, 1.5, 2.0]:
    db_temp   = DBSCAN(eps=eps_val, min_samples=2).fit_predict(air_clean)
    n_clust   = len(set(db_temp)) - (1 if -1 in db_temp else 0)
    n_nois    = list(db_temp).count(-1)
    if n_clust > 1:
        sil = round(metrics.silhouette_score(air_clean, db_temp), 4)
    else:
        sil = 'N/A'
    print(f"  eps={eps_val} → clusters={n_clust}, noise={n_nois}, silhouette={sil}")


#  7. MODEL BUILDING — HIERARCHICAL CLUSTERING


# Dendrogram
plt.figure(figsize=(16, 8))
Z = linkage(air_clean, method='ward')
dendrogram(Z, labels=air_clean.index.tolist(), leaf_rotation=90, leaf_font_size=8)
plt.title("Hierarchical Clustering Dendrogram")
plt.xlabel("Airlines")
plt.ylabel("Distance")
plt.tight_layout()
plt.show()

# Agglomerative Clustering
agg = AgglomerativeClustering(n_clusters=final_k, linkage='ward')
agg_labels = agg.fit_predict(air_clean)

sil_agg = metrics.silhouette_score(air_clean, agg_labels)
cal_agg = metrics.calinski_harabasz_score(air_clean, agg_labels)
dav_agg = metrics.davies_bouldin_score(air_clean, agg_labels)
print("Silhouette Score        :", (sil_agg))
print("Calinski Harabasz Score :", (cal_agg))
print("Davies Bouldin Score    :", (dav_agg))


#  8. MODEL COMPARISON


comparison = pd.DataFrame({
    'Model'                  : ['KMeans', 'DBSCAN', 'Hierarchical'],
    'Silhouette Score'       : [(sil_km),
                                (sil_db) if sil_db else 'N/A',
                                (sil_agg)],
    'Calinski Harabasz'      : [(cal_km),
                                (cal_db) if cal_db else 'N/A',
                                (cal_agg)],
    'Davies Bouldin'         : [(dav_km),
                                (dav_db) if dav_db else 'N/A',
                                (dav_agg)]
})
print(comparison.to_string(index=False))

#  9. CLUSTER LABELING & INSIGHTS


# Map cluster labels back to original data correctly
airline_cluster = pd.DataFrame({'Operating Airline': grouped.index,'Cluster'          : final_model.labels_})
df_final = df_cleaned.merge(airline_cluster, on='Operating Airline', how='left')
print("df_final shape:", df_final.shape)

# Airlines per cluster
for c in sorted(airline_cluster['Cluster'].unique()):
    airlines = airline_cluster[airline_cluster['Cluster'] == c]['Operating Airline'].tolist()
    print(f"\nCluster {c} ({len(airlines)} airlines): {airlines}")

# Cluster Aggregation
Cluster_agg = df_final.groupby('Cluster').mean(numeric_only=True)
print("\nCluster Aggregation (mean):")
print(Cluster_agg)

# Visualize Cluster sizes
plt.figure(figsize=(10, 5))
df_final['Cluster'].value_counts().sort_index().plot(kind='bar', color='steelblue', edgecolor='black')
plt.title('Number of Records per Cluster')
plt.xlabel('Cluster')
plt.ylabel('Count')
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

# Cluster vs GEO Region heatmap
plt.figure(figsize=(12, 6))
cluster_region = df_final.groupby(['Cluster', 'GEO Region'])['Passenger Count'].mean().unstack(fill_value=0)
sns.heatmap(cluster_region, annot=True, fmt='.1f', cmap='YlOrRd')
plt.title('Average Passenger Count — Cluster vs GEO Region')
plt.tight_layout()
plt.show()


#  10. SAVE MODEL & DATA

pickle.dump(final_model, open('air_clean.pkl', 'wb'))
print("Model saved successfully!")

df_final.to_csv("KMeans_air.csv", encoding='utf-8', index=False)
print("Results saved to KMeans_air.csv")


#  11. SAVE TO MYSQL

from sqlalchemy import create_engine, text
from urllib.parse import quote

user   = "root"
pw     = quote("Chanikya@123")
db     = "air_db"
engine = create_engine(f"mysql+pymysql://{user}:{pw}@127.0.0.1:3306/{db}")

df_final.to_sql("air_cleaned", con=engine, if_exists="replace", index=False)
print("Data saved to MySQL successfully!")

sql        = "SELECT * FROM air_cleaned"
df_cleaned = pd.read_sql_query(text(sql), engine.connect())
print("Data loaded from MySQL:", df_cleaned.shape)

