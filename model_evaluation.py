"""
Model training and evaluation module for Car Price Prediction project.
Trains multiple models, evaluates performance, and saves the best model.
"""

import warnings
warnings.filterwarnings('ignore')

import os
import numpy as np
import joblib
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import cross_val_score, RandomizedSearchCV, learning_curve
from sklearn.metrics import (
    r2_score, mean_absolute_error, mean_squared_error,
    mean_absolute_percentage_error
)


def adjusted_r2(r2: float, n: int, p: int) -> float:
    """
    Calculate adjusted R² score.
    
    Args:
        r2: R² score.
        n: Number of samples.
        p: Number of features.
        
    Returns:
        Adjusted R² value.
    """
    return 1 - (1 - r2) * (n - 1) / (n - p - 1)


def evaluate_model(model, X_train, X_test, y_train, y_test, model_name: str) -> dict:
    """
    Evaluate a regression model and return metrics.
    
    Args:
        model: Fitted sklearn model.
        X_train, X_test, y_train, y_test: Train/test data.
        model_name: Name for display.
        
    Returns:
        Dictionary of metrics.
    """
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    n_train, p = X_train.shape[0], X_train.shape[1]
    
    r2_train = r2_score(y_train, y_train_pred)
    r2_test = r2_score(y_test, y_test_pred)
    adj_r2_train = adjusted_r2(r2_train, n_train, p)
    adj_r2_test = adjusted_r2(r2_test, y_test.shape[0], p)
    
    mae = mean_absolute_error(y_test, y_test_pred)
    mse = mean_squared_error(y_test, y_test_pred)
    rmse = np.sqrt(mse)
    
    # MAPE - avoid division by zero
    mask = y_test != 0
    mape = np.mean(np.abs((y_test[mask] - y_test_pred[mask]) / y_test[mask])) * 100 if mask.any() else 0
    
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='r2')
    cv_mean = cv_scores.mean()
    cv_std = cv_scores.std()
    
    return {
        'model_name': model_name,
        'model': model,
        'r2_train': r2_train,
        'r2_test': r2_test,
        'adj_r2_train': adj_r2_train,
        'adj_r2_test': adj_r2_test,
        'mae': mae,
        'mse': mse,
        'rmse': rmse,
        'mape': mape,
        'cv_mean': cv_mean,
        'cv_std': cv_std,
        'y_test': y_test,
        'y_test_pred': y_test_pred,
    }


def run_model_evaluation(X_train, X_test, y_train, y_test, 
                        scaler, feature_names, label_encoders, top_15_brands):
    """
    Train and evaluate all models, perform hyperparameter tuning, save best model.
    
    Args:
        X_train, X_test, y_train, y_test: Preprocessed data.
        scaler: Fitted StandardScaler.
        feature_names: List of feature names.
        label_encoders: Dict of label encoders.
        top_15_brands: List of top 15 brands.
        
    Returns:
        Best model object.
    """
    print("="*60 + "\n  MODEL TRAINING & EVALUATION\n" + "="*60)
    
    output_plots = "outputs/plots"
    output_models = "outputs/models"
    os.makedirs(output_plots, exist_ok=True)
    os.makedirs(output_models, exist_ok=True)
    
    results = []
    
    # 1. Linear Regression
    print("\n--- Linear Regression ---")
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    metrics = evaluate_model(lr, X_train, X_test, y_train, y_test, "Linear Regression")
    results.append(metrics)
    _print_metrics(metrics)
    
    # 2. Ridge Regression
    print("\n--- Ridge Regression ---")
    best_ridge = None
    best_ridge_score = -np.inf
    for alpha in [0.1, 1, 10, 100]:
        ridge = Ridge(alpha=alpha, random_state=42)
        ridge.fit(X_train, y_train)
        score = r2_score(y_test, ridge.predict(X_test))
        if score > best_ridge_score:
            best_ridge_score = score
            best_ridge = ridge
    metrics = evaluate_model(best_ridge, X_train, X_test, y_train, y_test, "Ridge Regression")
    results.append(metrics)
    _print_metrics(metrics)
    
    # 3. Lasso Regression
    print("\n--- Lasso Regression ---")
    best_lasso = None
    best_lasso_score = -np.inf
    for alpha in [0.001, 0.01, 0.1, 1]:
        lasso = Lasso(alpha=alpha, random_state=42)
        lasso.fit(X_train, y_train)
        score = r2_score(y_test, lasso.predict(X_test))
        if score > best_lasso_score:
            best_lasso_score = score
            best_lasso = lasso
    metrics = evaluate_model(best_lasso, X_train, X_test, y_train, y_test, "Lasso Regression")
    results.append(metrics)
    _print_metrics(metrics)
    
    # 4. Decision Tree
    print("\n--- Decision Tree Regressor ---")
    dt = DecisionTreeRegressor(random_state=42)
    dt.fit(X_train, y_train)
    metrics = evaluate_model(dt, X_train, X_test, y_train, y_test, "Decision Tree")
    results.append(metrics)
    _print_metrics(metrics)
    
    # 5. Random Forest
    print("\n--- Random Forest Regressor ---")
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    metrics = evaluate_model(rf, X_train, X_test, y_train, y_test, "Random Forest")
    results.append(metrics)
    _print_metrics(metrics)
    
    # 6. Gradient Boosting
    print("\n--- Gradient Boosting Regressor ---")
    gb = GradientBoostingRegressor(n_estimators=100, random_state=42)
    gb.fit(X_train, y_train)
    metrics = evaluate_model(gb, X_train, X_test, y_train, y_test, "Gradient Boosting")
    results.append(metrics)
    _print_metrics(metrics)
    
    # 7. XGBoost
    try:
        import xgboost as xgb
        print("\n--- XGBoost Regressor ---")
        xgb_model = xgb.XGBRegressor(n_estimators=100, random_state=42)
        xgb_model.fit(X_train, y_train)
        metrics = evaluate_model(xgb_model, X_train, X_test, y_train, y_test, "XGBoost")
        results.append(metrics)
        _print_metrics(metrics)
    except ImportError:
        print("\n--- XGBoost Regressor ---")
        print("XGBoost not installed. Skipping gracefully.")
    
    # Find best model
    best_result = max(results, key=lambda x: x['r2_test'])
    best_model = best_result['model']
    
    # Hyperparameter tuning - RandomizedSearchCV on Random Forest
    print("\n" + "="*60 + "\n  HYPERPARAMETER TUNING (Random Forest)\n" + "="*60)
    
    rf_baseline = results[4]  # Random Forest
    param_dist = {
        'n_estimators': [100, 200, 300],
        'max_depth': [None, 10, 20, 30],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4]
    }
    
    rf_tune = RandomForestRegressor(random_state=42)
    search = RandomizedSearchCV(
        rf_tune, param_dist, n_iter=20, cv=5, 
        scoring='r2', random_state=42, n_jobs=-1
    )
    search.fit(X_train, y_train)
    
    print(f"Best params: {search.best_params_}")
    print(f"Best CV R²: {search.best_score_:.4f}")
    improvement = search.best_score_ - rf_baseline['cv_mean']
    print(f"Improvement over baseline: {improvement:.4f}")
    
    # Retrain with best params
    best_rf = search.best_estimator_
    final_r2 = r2_score(y_test, best_rf.predict(X_test))
    final_rmse = np.sqrt(mean_squared_error(y_test, best_rf.predict(X_test)))
    print(f"Final test R²: {final_r2:.4f}")
    print(f"Final test RMSE: {final_rmse:.4f}")
    
    # Use tuned RF if better than previous best
    if final_r2 > best_result['r2_test']:
        best_model = best_rf
        best_result = evaluate_model(best_rf, X_train, X_test, y_train, y_test, "Random Forest (Tuned)")
    
    # Save plots
    _save_plots(results, best_result, feature_names, X_train, y_train)
    
    # Save model bundle
    model_bundle = {
        'model': best_model,
        'scaler': scaler,
        'label_encoders': label_encoders,
        'top_15_brands': top_15_brands,
        'feature_names': feature_names,
    }
    model_path = os.path.join(output_models, 'best_car_price_model.pkl')
    joblib.dump(model_bundle, model_path)
    print(f"\nBest model saved to {model_path}")
    
    return best_model


def _print_metrics(metrics: dict) -> None:
    """Print evaluation metrics for a model."""
    print(f"R² (train): {metrics['r2_train']:.4f}")
    print(f"R² (test): {metrics['r2_test']:.4f}")
    print(f"Adjusted R² (test): {metrics['adj_r2_test']:.4f}")
    print(f"MAE: {metrics['mae']:.4f}")
    print(f"MSE: {metrics['mse']:.4f}")
    print(f"RMSE: {metrics['rmse']:.4f}")
    print(f"MAPE: {metrics['mape']:.2f}%")
    print(f"5-fold CV R²: {metrics['cv_mean']:.4f} ± {metrics['cv_std']:.4f}")


def _save_plots(results: list, best_result: dict, feature_names: list,
                X_train, y_train) -> None:
    """Save all evaluation plots."""
    output_dir = "outputs/plots"
    
    # bar_r2_comparison.png
    names = [r['model_name'] for r in results]
    r2_scores = [r['r2_test'] for r in results]
    plt.figure(figsize=(12, 5))
    plt.barh(names, r2_scores, color='steelblue', edgecolor='black')
    plt.xlabel('R² Score')
    plt.title('R² Score Comparison Across Models')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'bar_r2_comparison.png'), dpi=150)
    plt.close()
    
    # bar_rmse_comparison.png
    rmse_scores = [r['rmse'] for r in results]
    plt.figure(figsize=(12, 5))
    plt.barh(names, rmse_scores, color='coral', edgecolor='black')
    plt.xlabel('RMSE')
    plt.title('RMSE Comparison Across Models')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'bar_rmse_comparison.png'), dpi=150)
    plt.close()
    
    # scatter_actual_vs_pred.png
    y_test = best_result['y_test']
    y_pred = best_result['y_test_pred']
    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, y_pred, alpha=0.5)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    plt.xlabel('Actual (log price)')
    plt.ylabel('Predicted (log price)')
    plt.title(f'Actual vs Predicted - {best_result["model_name"]}')
    plt.legend(['Perfect fit', 'Predictions'])
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'scatter_actual_vs_pred.png'), dpi=150)
    plt.close()
    
    # residual_plot.png
    residuals = y_test - y_pred
    plt.figure(figsize=(8, 6))
    plt.scatter(y_pred, residuals, alpha=0.5)
    plt.axhline(y=0, color='r', linestyle='--')
    plt.xlabel('Fitted Values')
    plt.ylabel('Residuals')
    plt.title(f'Residual Plot - {best_result["model_name"]}')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'residual_plot.png'), dpi=150)
    plt.close()
    
    # feature_importance.png (for tree-based model)
    model = best_result['model']
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1][:20]
        top_names = [feature_names[i] for i in indices]
        top_imp = importances[indices]
        plt.figure(figsize=(10, 8))
        plt.barh(range(len(top_names)), top_imp[::-1], color='seagreen', edgecolor='black')
        plt.yticks(range(len(top_names)), top_names[::-1])
        plt.xlabel('Feature Importance')
        plt.title('Top 20 Feature Importances')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'feature_importance.png'), dpi=150)
        plt.close()
    
    # learning_curve.png
    train_sizes, train_scores, test_scores = learning_curve(
        model, X_train, y_train, cv=5, 
        train_sizes=np.linspace(0.1, 1.0, 10), random_state=42
    )
    train_mean = train_scores.mean(axis=1)
    train_std = train_scores.std(axis=1)
    test_mean = test_scores.mean(axis=1)
    test_std = test_scores.std(axis=1)
    
    plt.figure(figsize=(8, 5))
    plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.2)
    plt.fill_between(train_sizes, test_mean - test_std, test_mean + test_std, alpha=0.2)
    plt.plot(train_sizes, train_mean, 'o-', label='Train')
    plt.plot(train_sizes, test_mean, 'o-', label='Validation')
    plt.xlabel('Training Size')
    plt.ylabel('R² Score')
    plt.title(f'Learning Curve - {best_result["model_name"]}')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'learning_curve.png'), dpi=150)
    plt.close()
    
    print(f"\nAll evaluation plots saved to {output_dir}/")


if __name__ == "__main__":
    from data_preprocessing import preprocess_data
    X_train, X_test, y_train, y_test, scaler, feature_names, label_encoders, top_15_brands = preprocess_data()
    run_model_evaluation(X_train, X_test, y_train, y_test, scaler, feature_names, label_encoders, top_15_brands)
