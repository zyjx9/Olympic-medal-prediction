import warnings
import lightgbm as lgb
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer
import pandas as pd
import seaborn as sns
import shap
from bayes_opt import BayesianOptimization
from sklearn.cluster import KMeans
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit, train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from yellowbrick.cluster import KElbowVisualizer
from functools import partial
import numpy as np

warnings.filterwarnings('ignore')
def timeseries_evaluation(model, X, y, n_splits=5):
    tscv = TimeSeriesSplit(n_splits=n_splits)
    metrics = []

    for fold, (train_idx, test_idx) in enumerate(tscv.split(X)):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        metrics.append({
            'fold': fold + 1,
            'mse': mean_squared_error(y_test, y_pred),
            'r2': r2_score(y_test, y_pred),
            'train_years': f"{X_train['Year'].min()}-{X_train['Year'].max()}",
            'test_years': f"{X_test['Year'].min()}-{X_test['Year'].max()}"
        })

    return pd.DataFrame(metrics)

def country_clustering(data, features, n_clusters=None):
    latest_year = data['Year'].max()
    cluster_data = data[data['Year'] == latest_year].copy()
    imputer = SimpleImputer(strategy='median')
    X_imputed = imputer.fit_transform(cluster_data[features])
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_imputed)

    if n_clusters is None:
        try:
            visualizer = KElbowVisualizer(KMeans(random_state=42), k=(2, 10))
            visualizer.fit(X_scaled)
            n_clusters = visualizer.elbow_value_
            plt.close()
        except:
            n_clusters = 4
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    clusters = kmeans.fit_predict(X_scaled)
    cluster_data['Cluster'] = clusters
    plt.figure(figsize=(12, 8))
    scatter = sns.scatterplot(data=cluster_data,
                              x='Goldb',
                              y='Gold_rolling_mean',
                              hue='Cluster',
                              style='Cluster',
                              s=100,
                              palette='viridis')
    important_countries = cluster_data.nlargest(10, 'Goldb')['NOC'].tolist()
    for line in range(cluster_data.shape[0]):
        if cluster_data['NOC'].iloc[line] in important_countries:
            scatter.text(cluster_data['Goldb'].iloc[line] + 0.001,
                         cluster_data['Gold_rolling_mean'].iloc[line],
                         cluster_data['NOC'].iloc[line],
                         horizontalalignment='left',
                         size=8)

    plt.title(f'Country Clustering: Clusters: {n_clusters}')
    plt.xlabel('Gold Medal Ratio')
    plt.ylabel('Historical Average Gold Medals')
    plt.tight_layout()
    plt.show()
    cluster_stats = cluster_data.groupby('Cluster')[features].mean()
    cluster_stats['Country_Count'] = cluster_data['Cluster'].value_counts()
    return cluster_data, cluster_stats
def feature_engineering(data):
    data['Goldb'] = data['Gold'] / data['Total_Sports_Events']
    data['Silverb'] = data['Silver'] / data['Total_Sports_Events']
    data['Bronzeb'] = data['Bronze'] / data['Total_Sports_Events']
    for lag in [1, 2]:
        data[f'Goldb_lag_{lag}'] = data.groupby('NOC')['Goldb'].shift(lag).fillna(0)
        data[f'Silverb_lag_{lag}'] = data.groupby('NOC')['Silverb'].shift(lag).fillna(0)
        data[f'Bronzeb_lag_{lag}'] = data.groupby('NOC')['Bronzeb'].shift(lag).fillna(0)
    data['Gold_rolling_mean'] = data.groupby('NOC')['Gold'].rolling(window=3, min_periods=1).mean().reset_index(level=0,
                                                                                                                drop=True)
    data['Gold_rolling_std'] = data.groupby('NOC')['Gold'].rolling(window=3, min_periods=1).std().reset_index(level=0,
                                                                                                              drop=True)
    data['Gold_rolling_max'] = data.groupby('NOC')['Gold'].rolling(window=3, min_periods=1).max().reset_index(level=0,
                                                                                                              drop=True)
    data['Gold_rolling_min'] = data.groupby('NOC')['Gold'].rolling(window=3, min_periods=1).min().reset_index(level=0,
                                                                                                              drop=True)
    return data

def lgb_cv(num_leaves, max_depth, learning_rate, n_estimators, lambda_l1, lambda_l2, X_train, y_train):
    model = lgb.LGBMRegressor(
        num_leaves=int(num_leaves),
        max_depth=int(max_depth),
        learning_rate=learning_rate,
        n_estimators=int(n_estimators),
        lambda_l1=lambda_l1,
        lambda_l2=lambda_l2,
        random_state=42,
        n_jobs=-1
    )
    cv_scores = cross_val_score(model, X_train, y_train, scoring='neg_mean_squared_error', cv=5)
    return cv_scores.mean()

def plot_feature_importance(importance_df):
    plt.figure(figsize=(10, 8))
    sns.barplot(x='Importance', y='Feature', data=importance_df.head(20))
    plt.title('Top  Feature Importance')
    plt.show()

def main():
    data = pd.read_excel('项目与奖牌合并数据.xlsx')
    data = feature_engineering(data)
    data = data.sort_values('Year')
    features = [
            'Silverb', 'Bronzeb', 'Goldb_lag_1', 'Goldb_lag_2',
            'Silverb_lag_1', 'Silverb_lag_2', 'Bronzeb_lag_1', 'Bronzeb_lag_2',
            'Gold_rolling_mean', 'Gold_rolling_std', 'Gold_rolling_max', 'Gold_rolling_min','is_host'
        ]
    features = [f for f in features if f in data.columns]
    data[features] = data[features].fillna(0)
    X = data[features]
    y = data['Gold']
    X['Year'] = data['Year']
    print("\n=== Time Series Cross Validation ===")
    base_model = lgb.LGBMRegressor(random_state=42)
    ts_results = timeseries_evaluation(base_model, X, y)
    print(ts_results)
    X_train, X_test, y_train, y_test = train_test_split(X.drop('Year', axis=1), y, test_size=0.2, random_state=42)
    lgb_cv_bound = partial(lgb_cv, X_train=X_train, y_train=y_train)

    pbounds = {
        'num_leaves': (10, 100),
       'max_depth': (3, 15),
        'learning_rate': (0.01, 0.5),
        'n_estimators': (100, 2000),
        'lambda_l1': (0, 1),
        'lambda_l2': (0, 1)
    }
    optimizer_lgb = BayesianOptimization(f=lgb_cv_bound, pbounds=pbounds, random_state=42)
    optimizer_lgb.maximize(init_points=5, n_iter=25)
    best_params_lgb = optimizer_lgb.max['params']
    model = lgb.LGBMRegressor(
        num_leaves=int(best_params_lgb['num_leaves']),
        max_depth=int(best_params_lgb['max_depth']),
        learning_rate=best_params_lgb['learning_rate'],
        n_estimators=int(best_params_lgb['n_estimators']),
        reg_alpha=best_params_lgb['lambda_l1'],
        reg_lambda=best_params_lgb['lambda_l2'],
        random_state=42,
        verbosity=-1
    )
    callbacks = [lgb.early_stopping(stopping_rounds=50)]
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        callbacks=callbacks
    )

    y_pred = model.predict(X_test)
    gold_mse_lgb = mean_squared_error(y_test, y_pred)
    gold_r2_lgb = r2_score(y_test, y_pred)
    print(f"Gold Medal Optimized LightGBM Model MSE: {gold_mse_lgb}")
    print(f"Gold Medal Optimized LightGBM Model R2 Score: {gold_r2_lgb}")
    feature_importance = model.feature_importances_
    importance_df = pd.DataFrame({'Feature': X_train.columns, 'Importance': feature_importance})
    importance_df = importance_df.sort_values(by='Importance', ascending=False)
    print(importance_df)
    plot_feature_importance(importance_df)
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_train)
    shap.summary_plot(shap_values, X_train, plot_type="bar")
    print("\n=== Country Clustering Analysis ===")
    cluster_features = [
        'Goldb',
        'Silverb',
        'Gold_rolling_mean',
        'Gold_rolling_std'
    ]

    clustered_data, cluster_stats = country_clustering(data, cluster_features)
    print("\nCluster Statistics:")
    print(cluster_stats)
    print("\n=== 2028年奖牌预测 ===")
    latest_data = data[data['Year'] == 2024].copy()
    for noc in latest_data['NOC'].unique():
        data_2024 = latest_data[latest_data['NOC'] == noc].copy()
        data_2020 = data[(data['NOC'] == noc) & (data['Year'] == 2020)].copy()
        if not data_2020.empty:
            latest_data.loc[latest_data['NOC'] == noc, 'Goldb_lag_1'] = data_2024['Goldb'].values[0]
            latest_data.loc[latest_data['NOC'] == noc, 'Goldb_lag_2'] = data_2020['Goldb'].values[0]

            latest_data.loc[latest_data['NOC'] == noc, 'Silverb_lag_1'] = data_2024['Silverb'].values[0]
            latest_data.loc[latest_data['NOC'] == noc, 'Silverb_lag_2'] = data_2020['Silverb'].values[0]

            latest_data.loc[latest_data['NOC'] == noc, 'Bronzeb_lag_1'] = data_2024['Bronzeb'].values[0]
            latest_data.loc[latest_data['NOC'] == noc, 'Bronzeb_lag_2'] = data_2020['Bronzeb'].values[0]
    X_2028 = latest_data[features].copy()
    n_bootstrap = 1000
    bootstrap_preds = np.zeros((len(X_2028), n_bootstrap))
    for i in range(n_bootstrap):
        idx = np.random.choice(len(X_train), len(X_train), replace=True)
        X_resampled = X_train.iloc[idx]
        y_resampled = y_train.iloc[idx]
        bootstrap_model = lgb.LGBMRegressor(
            num_leaves=int(best_params_lgb['num_leaves']),
            max_depth=int(best_params_lgb['max_depth']),
            learning_rate=best_params_lgb['learning_rate'],
            n_estimators=int(best_params_lgb['n_estimators']),
            reg_alpha=best_params_lgb['lambda_l1'],
            reg_lambda=best_params_lgb['lambda_l2'],
            random_state=42 + i
        )
        bootstrap_model.fit(X_resampled, y_resampled)
        bootstrap_preds[:, i] = bootstrap_model.predict(X_2028)
    results_2028 = latest_data[['NOC']].copy()
    results_2028['Year'] = 2028
    results_2028['Predicted_Gold'] = np.mean(bootstrap_preds, axis=1)
    results_2028['Predicted_Gold'] = results_2028['Predicted_Gold'].round().astype(int)
    results_2028['Lower_CI'] = np.percentile(bootstrap_preds, 2.5, axis=1).round().astype(int)
    results_2028['Upper_CI'] = np.percentile(bootstrap_preds, 97.5, axis=1).round().astype(int)
    results_2028['Predicted_Gold'] = np.clip(
        results_2028['Predicted_Gold'],
        results_2028['Lower_CI'],
        results_2028['Upper_CI']
    )
    results_2028.to_csv('2028_gold_medal_predictions_with_CI.csv', index=False)
    return model, clustered_data, results_2028
if __name__ == "__main__":
    model, clustered_data, predictions = main()
    print("\n2028年金牌预测前10名:")
    print(predictions.sort_values('Predicted_Gold', ascending=False).head(10))


