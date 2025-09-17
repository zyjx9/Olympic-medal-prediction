import warnings
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from bayes_opt import BayesianOptimization
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit, train_test_split
from sklearn.model_selection import cross_val_score
from functools import partial

np.random.seed(42)
warnings.filterwarnings('ignore')
sns.set_style('whitegrid')
sns.set_palette('pastel')


class Training:
    def __init__(self, X_train, y_train, X_valid, y_valid, n_splits):
        self.X_train = X_train
        self.y_train = y_train
        self.X_valid = X_valid
        self.y_valid = y_valid
        self.n_splits = n_splits
        self.history = {
            'training': {'l2': [], 'r2': []},
            'valid_1': {'l2': [], 'r2': []}
        }

    def callback(self, env):
        iteration = env.iteration
        self.history['training']['l2'].append(env.evaluation_result_list[0][2])
        self.history['valid_1']['l2'].append(env.evaluation_result_list[1][2])

        train_pred = env.model.predict(self.X_train, num_iteration=iteration + 1)
        valid_pred = env.model.predict(self.X_valid, num_iteration=iteration + 1)

        self.history['training']['r2'].append(r2_score(self.y_train, train_pred))
        self.history['valid_1']['r2'].append(r2_score(self.y_valid, valid_pred))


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


def plot_feature_importance(importance_df):
    plt.figure(figsize=(12, 8))
    ax = sns.barplot(
        x='Importance',
        y='Feature',
        data=importance_df.head(20),
        palette='Set3'
    )

    plt.title('Top Feature Importance', fontsize=18, fontweight='bold')
    plt.xlabel('Importance', fontsize=14)
    plt.ylabel('Feature', fontsize=14)

    for p in ax.patches:
        width = p.get_width()
        ax.annotate(
            f'{width:.4f}',
            xy=(width, p.get_y() + p.get_height() / 2),
            xytext=(3, 0),
            textcoords="offset points",
            ha='left',
            va='center'
        )

    plt.tight_layout()
    plt.show()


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


def parameter_sensitivity(model, X_test, y_test, param_ranges):
    results = []
    base_params = model.get_params()

    for param, values in param_ranges.items():
        temp_scores = []
        for value in values:
            temp_params = base_params.copy()
            temp_params[param] = value
            temp_model = lgb.LGBMRegressor(**temp_params)
            temp_model.fit(X_test, y_test)
            y_pred = temp_model.predict(X_test)
            score = r2_score(y_test, y_pred)
            temp_scores.append(score)

        results.append({
            'Parameter': param,
            'Values': values,
            'R2_Score': temp_scores,
            'Optimal_Value': values[np.argmax(temp_scores)]
        })

        plt.figure()
        plt.plot(values, temp_scores, 'o-')
        plt.title(f'Sensitivity of {param}')
        plt.xlabel(param)
        plt.ylabel('R2 Score')
        plt.grid(True)
        plt.show()

    return pd.DataFrame(results)


def feature_contribution(model, X_train, y_train, X_test, y_test):
    base_score = model.score(X_test, y_test)
    results = []

    for feature in X_train.columns:
        X_train_reduced = X_train.drop(feature, axis=1)
        X_test_reduced = X_test.drop(feature, axis=1)

        temp_model = lgb.LGBMRegressor(**model.get_params())
        temp_model.fit(X_train_reduced, y_train)
        score = temp_model.score(X_test_reduced, y_test)

        results.append({
            'Feature': feature,
            'Score_Change': score - base_score,
            'Percent_Change': (score - base_score) / base_score * 100
        })

    return pd.DataFrame(results).sort_values('Percent_Change')


def monte_carlo_simulation(model, X, y, n_iterations=100):
    metrics = []
    feature_importances = []

    for i in range(n_iterations):
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=i
        )

        temp_model = lgb.LGBMRegressor(**model.get_params())
        temp_model.fit(X_train, y_train)

        y_pred = temp_model.predict(X_test)
        metrics.append({
            'Iteration': i,
            'MSE': mean_squared_error(y_test, y_pred),
            'R2': r2_score(y_test, y_pred)
        })

        feature_importances.append(temp_model.feature_importances_)

    importance_stability = np.std(feature_importances, axis=0)
    metric_variability = pd.DataFrame(metrics).std()

    plt.figure(figsize=(12, 6))
    pd.DataFrame(metrics)['MSE'].plot()
    plt.title('Model MSE Stability Analysis')
    plt.xlabel('Iteration')
    plt.ylabel('MSE Value')
    plt.grid(True)
    plt.show()

    plt.figure(figsize=(12, 6))
    pd.DataFrame(metrics)['R2'].plot()
    plt.title('Model R2 Stability Analysis')
    plt.xlabel('Iteration')
    plt.ylabel('R2 Value')
    plt.grid(True)
    plt.show()

    return {
        'Performance_Metrics': pd.DataFrame(metrics),
        'Feature_Importance_Stability': importance_stability,
        'Metric_Variability': metric_variability
    }

def main_total_medals():
    data = pd.read_excel('项目与奖牌合并数据.xlsx')
    data = feature_engineering_total(data)
    data = data.sort_values('Year')
    features = [
        'Gold_Ratio', 'Silver_Ratio', 'Bronze_Ratio',
        'Total_Medals_Ratio_lag_1', 'Total_Medals_Ratio_lag_2',
        'Gold_Ratio_lag_1', 'Gold_Ratio_lag_2',
        'Silver_Ratio_lag_1', 'Silver_Ratio_lag_2',
        'Bronze_Ratio_lag_1', 'Bronze_Ratio_lag_2',
        'Total_rolling_mean', 'Total_rolling_std', 'Total_rolling_max', 'Total_rolling_min', 'is_host'
    ]
    features = [f for f in features if f in data.columns]
    data[features] = data[features].fillna(0)
    X = data[features]
    y = data['Total']
    X['Year'] = data['Year']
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
    total_mse_lgb = mean_squared_error(y_test, y_pred)
    total_r2_lgb = r2_score(y_test, y_pred)
    print(f"Optimized LightGBM Model MSE: {total_mse_lgb}")
    print(f"Optimized LightGBM Model R2 Score: {total_r2_lgb}")

    feature_importance = model.feature_importances_
    importance_df = pd.DataFrame({'Feature': X_train.columns, 'Importance': feature_importance})
    importance_df = importance_df.sort_values(by='Importance', ascending=False)
    print(importance_df)
    plot_feature_importance(importance_df)

    print("\n=== Sensitivity Analysis ===")
    param_ranges = {
        'num_leaves': [10, 20, 30, 50, 70, 100],
        'learning_rate': [0.01, 0.05, 0.1, 0.2, 0.3],
        'max_depth': [3, 5, 7, 10, 15]
    }
    param_sensitivity = parameter_sensitivity(model, X_test, y_test, param_ranges)
    feature_contrib = feature_contribution(model, X_train, y_train, X_test, y_test)
    mc_results = monte_carlo_simulation(model, X.drop('Year', axis=1), y)
    print(best_params_lgb)
    return model, None, {
        'Parameter_Sensitivity': param_sensitivity,
        'Feature_Contribution': feature_contrib,
        'Monte_Carlo_Results': mc_results,
    }

if __name__ == "__main__":
    model, clusters, sensitivity_results = main_total_medals()
