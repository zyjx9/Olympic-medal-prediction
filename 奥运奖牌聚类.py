import warnings
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from pandas.plotting import parallel_coordinates

np.random.seed(42)
warnings.filterwarnings('ignore')
sns.set_style('whitegrid')
sns.set_palette('pastel')


def feature_engineering_total(data):
    data['Total_Medals_Ratio'] = (data['Gold'] + data['Silver'] + data['Bronze']) / data['Total_Sports_Events']
    data['Gold_Ratio'] = data['Gold'] / (data['Gold'] + data['Silver'] + data['Bronze']).replace(0, 1)
    data['Silver_Ratio'] = data['Silver'] / (data['Gold'] + data['Silver'] + data['Bronze']).replace(0, 1)
    data['Bronze_Ratio'] = data['Bronze'] / (data['Gold'] + data['Silver'] + data['Bronze']).replace(0, 1)

    for lag in [1, 2]:
        for col in ['Total_Medals_Ratio', 'Gold_Ratio', 'Silver_Ratio', 'Bronze_Ratio']:
            data[f'{col}_lag_{lag}'] = data.groupby('NOC')[col].shift(lag).fillna(0)

    for stat in ['mean', 'std', 'max', 'min']:
        col_name = f'Total_rolling_{stat}'
        data[col_name] = data.groupby('NOC')['Total'].rolling(window=3, min_periods=1).agg(stat).reset_index(level=0,
                                                                                                             drop=True)
        data[col_name] = data.groupby('NOC')[col_name].transform(lambda x: x.fillna(x.mean() if x.mean() > 0 else 0))

    return data


def prepare_clustering_data(data, features):
    latest_year = data['Year'].max()
    cluster_data = data[data['Year'] == latest_year].copy()
    imputer = SimpleImputer(strategy='median')
    X_imputed = imputer.fit_transform(cluster_data[features])
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_imputed)

    return cluster_data, X_scaled

def visualize_silhouette_score(X_scaled, max_k=10):
    silhouette_scores = []
    K_range = range(2, max_k + 1)
    for k in K_range:
        kmeans = KMeans(n_clusters=k, random_state=42)
        cluster_labels = kmeans.fit_predict(X_scaled)
        silhouette_avg = silhouette_score(X_scaled, cluster_labels)
        silhouette_scores.append(silhouette_avg)

    plt.figure(figsize=(10, 6))
    sns.lineplot(x=K_range, y=silhouette_scores, marker='o', color='orange')
    plt.xlabel('Number of clusters (k)', fontsize=12)
    plt.ylabel('Silhouette Score', fontsize=12)
    plt.title('Silhouette Analysis for Optimal k', fontsize=16)
    plt.xticks(fontsize=10)
    plt.yticks(fontsize=10)
    plt.grid(True)
    plt.tight_layout()
    plt.show()
    optimal_k = K_range[np.argmax(silhouette_scores)]
    print(f"Selected number of clusters: {optimal_k}")
    return optimal_k

def visualize_pca_clusters(cluster_data, X_scaled):
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)

    plt.figure(figsize=(10, 8))
    scatter = sns.scatterplot(
        x=X_pca[:, 0],
        y=X_pca[:, 1],
        hue=cluster_data['Cluster'],
        palette='viridis',
        s=100,
        alpha=0.8
    )
    plt.title('Cluster Visualization', fontsize=16)
    plt.xlabel('Principal Component 1', fontsize=12)
    plt.ylabel('Principal Component 2', fontsize=12)
    plt.legend(title='Cluster', fontsize=10)
    plt.xticks(fontsize=10)
    plt.yticks(fontsize=10)
    plt.grid(True)
    plt.tight_layout()
    plt.show()

def visualize_feature_space_clusters(cluster_data):
    plt.figure(figsize=(10, 8))
    scatter = sns.scatterplot(
        data=cluster_data,
        x='Total_Medals_Ratio',
        y='Total_rolling_mean',
        hue='Cluster',
        style='Cluster',
        s=120,
        palette='viridis'
    )

    important_countries = cluster_data.nlargest(10, 'Total_Medals_Ratio')['NOC'].tolist()
    for line in range(cluster_data.shape[0]):
        if cluster_data['NOC'].iloc[line] in important_countries:
            scatter.text(
                cluster_data['Total_Medals_Ratio'].iloc[line] + 0.001,
                cluster_data['Total_rolling_mean'].iloc[line],
                cluster_data['NOC'].iloc[line],
                horizontalalignment='left',
                size=10,
                weight='bold'
            )

    plt.title('Cluster Visualization in Feature Space', fontsize=16)
    plt.xlabel('Medals Ratio', fontsize=12)
    plt.ylabel('Historical Average Medals', fontsize=12)
    plt.legend(title='Cluster', fontsize=10)
    plt.xticks(fontsize=10)
    plt.yticks(fontsize=10)
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def visualize_parallel_coordinates(cluster_data, features, n_clusters):
    plt.figure(figsize=(12, 6))
    parallel_coordinates(
        cluster_data.assign(Cluster=cluster_data['Cluster'].astype(str)).sample(frac=1),
        'Cluster',
        color=sns.color_palette('viridis', n_colors=n_clusters),
        cols=features
    )
    plt.title('Parallel Coordinates Plot of Cluster Profiles', fontsize=16)
    plt.xticks(rotation=45, fontsize=10)
    plt.yticks(fontsize=10)
    plt.tight_layout()
    plt.show()


def country_clustering(data, features, n_clusters=None):
    cluster_data, X_scaled = prepare_clustering_data(data, features)

    if n_clusters is None:
        n_clusters = visualize_silhouette_score(X_scaled)

    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    clusters = kmeans.fit_predict(X_scaled)
    cluster_data['Cluster'] = clusters

    visualize_pca_clusters(cluster_data, X_scaled)
    visualize_feature_space_clusters(cluster_data)
    visualize_parallel_coordinates(cluster_data, features, n_clusters)

    cluster_stats = cluster_data.groupby('Cluster')[features].mean()
    cluster_stats['Country_Count'] = cluster_data['Cluster'].value_counts()

    return cluster_data, cluster_stats


if __name__ == "__main__":
    data = pd.read_excel('项目与奖牌合并数据.xlsx')
    data = feature_engineering_total(data)

    cluster_features = [
        'Total_Medals_Ratio',
        'Gold_Ratio',
        'Total_rolling_mean',
        'Total_rolling_std'
    ]

    clustered_data, cluster_stats = country_clustering(data, cluster_features)
    print("\nCluster Statistics:")
    print(cluster_stats)