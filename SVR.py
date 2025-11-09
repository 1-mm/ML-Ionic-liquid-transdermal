import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold
from sklearn.model_selection import train_test_split, KFold
from sklearn.svm import SVR
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from skopt import BayesSearchCV
from skopt.space import Real, Integer, Categorical
import warnings
warnings.filterwarnings('ignore')


def preprocess_data(file_path):
    combined_data = pd.read_excel(file_path)

    def clean_drug_mw(mw):
        try:
            return float(str(mw).replace('Da', ''))
        except:
            return np.nan

    def clean_pi(pi):
        try:
            if '-' in str(pi):
                lower, upper = map(float, pi.split('-'))
                return (lower + upper) / 2
            else:
                return float(pi)
        except:
            return np.nan

    if 'Drug MW (Dalton)' in combined_data.columns:
        combined_data['Drug MW (Dalton)'] = combined_data['Drug MW (Dalton)'].apply(clean_drug_mw)
    if 'PI' in combined_data.columns:
        combined_data['PI'] = combined_data['PI'].apply(clean_pi)
    
    target_col = 'Cumulative drug penetration'
    valid_data = combined_data.dropna(subset=[target_col])
    valid_data = valid_data.dropna(subset=valid_data.select_dtypes(include=[np.number]).columns)
    
    log_target_col = 'Log_' + target_col
    valid_data[log_target_col] = np.log1p(valid_data[target_col])
    
    return valid_data


def log_transform_skewed_features(X, feature_names, skew_threshold=0.75):
    print("No log transformation for features as required")
    return X, feature_names, []


def save_correlation_results(final_features, final_X):
    df_final = pd.DataFrame(final_X, columns=final_features)
    corr_final = df_final.corr(method='pearson')
    corr_final.to_excel('SVR_feature_correlation_matrix.xlsx', index=False)
    print("Feature correlation matrix saved to 'SVR_feature_correlation_matrix.xlsx'")


def advanced_feature_selection(X, y, feature_names, target_name):
    selected_features = feature_names.copy()
    X_processed = X.copy()
    
    var_thresh = VarianceThreshold(threshold=0.01)
    X_var_filtered = var_thresh.fit_transform(X_processed)
    var_kept_mask = var_thresh.get_support()
    X_processed = X_var_filtered
    selected_features = [f for i, f in enumerate(selected_features) if var_kept_mask[i]]
    print(f"[Step 1] Features retained after variance filtering: {len(selected_features)}")
    
    df = pd.DataFrame(X_processed, columns=selected_features)
    df[target_name] = y
    
    feature_corr = df.drop(columns=target_name).corr(method='pearson').abs()
    np.fill_diagonal(feature_corr.values, 0)
    
    high_corr_pairs = []
    for i in range(len(feature_corr)):
        for j in range(i):
            if feature_corr.iloc[i, j] > 0.7:
                high_corr_pairs.append((feature_corr.columns[i], feature_corr.columns[j]))
    
    print(f"[Step 2] High-correlation feature pairs (|r|>0.7): {len(high_corr_pairs)}")
    
    features_to_keep = set(selected_features)
    target_corr = df.corrwith(df[target_name], method='pearson').drop(target_name)
    
    for f1, f2 in high_corr_pairs:
        if f1 in features_to_keep and f2 in features_to_keep:
            corr1 = abs(target_corr.loc[f1])
            corr2 = abs(target_corr.loc[f2])
            if corr1 < corr2:
                features_to_keep.remove(f1)
                print(f"  Remove feature: {f1} (lower target correlation, r with {f2} >0.7)")
            else:
                features_to_keep.remove(f2)
                print(f"  Remove feature: {f2} (lower target correlation, r with {f1} >0.7)")
    
    selected_features = [f for f in selected_features if f in features_to_keep]
    X_processed = df.drop(columns=target_name)[selected_features].values
    print(f"[Step 2] Features retained after high-correlation filtering: {len(selected_features)}")
    
    return X_processed, selected_features


def prepare_features(data):
    original_target_col = 'Cumulative drug penetration'
    log_target_col = 'Log_' + original_target_col
    
    X_num = data.select_dtypes(include=[np.number]).drop([original_target_col, log_target_col], axis=1)
    y = data[log_target_col].values
    feature_names = X_num.columns.tolist()
    
    X_log, log_feature_names, transformed_features = log_transform_skewed_features(
        X_num.values, 
        feature_names
    )
    
    return X_log, y, log_feature_names, log_target_col


def get_feature_importance(model, X, feature_names):
    if hasattr(model, 'coef_'):
        importances = np.abs(model.coef_[0]) if model.coef_.ndim > 1 else np.abs(model.coef_)
    else:
        from sklearn.inspection import permutation_importance
        result = permutation_importance(model, X, model.predict(X), 
                                       n_repeats=10, random_state=42, n_jobs=-1)
        importances = result.importances_mean
    
    importances = importances / np.sum(importances) if np.sum(importances) > 0 else importances
    
    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importances
    }).sort_values(by='Importance', ascending=False)
    
    return importance_df


def train_model():
    data_path = '文件路径名'
    processed_data = preprocess_data(data_path)
    X, y_log, feature_names, log_target_col = prepare_features(processed_data)

    if X is None or y_log is None:
        print("Feature data or target variables are empty, training aborted!")
        return

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_log, test_size=0.2, random_state=42
    )
    
    print("\nPerforming feature selection (based on training set)...")
    X_train_filtered, final_features = advanced_feature_selection(
        X_train, y_train, feature_names, target_name=log_target_col
    )
    
    feature_indices = [feature_names.index(f) for f in final_features]
    X_test_filtered = X_test[:, feature_indices]
    
    save_correlation_results(final_features, X_train_filtered)

    model_name = "SVR"
    print(f"\nTraining {model_name} with Bayesian optimization...")
    model_config = {
        "model": SVR(),
        "params": {
            'C': Real(1, 1000),        
            'epsilon': Real(1e-5, 1e-1),
            'gamma': Categorical(['scale', 'auto', 1e-3, 1e-2]),  
            'kernel': Categorical(['linear', 'rbf'])   
        }
    }

    # Standardize features for all models
    from sklearn.compose import ColumnTransformer
    preprocessor = ColumnTransformer(
        transformers=[
            ('scaler', StandardScaler(), slice(0, X_train_filtered.shape[1]))
        ],
        remainder='passthrough'
    )
    X_train_processed = preprocessor.fit_transform(X_train_filtered)
    X_test_processed = preprocessor.transform(X_test_filtered)
    print(f"{model_name} uses standardized features")

    search_model = model_config["model"]

    bayes_search = BayesSearchCV(
        search_model,
        model_config["params"],
        cv=KFold(n_splits=5, shuffle=True, random_state=42),
        scoring='r2',
        n_iter=200,
        random_state=42,
        n_jobs=-1,
        verbose=1
    )
    bayes_search.fit(X_train_processed, y_train)
    
    best_model = bayes_search.best_estimator_
    best_params = bayes_search.best_params_
    
    print(f"{model_name} best parameters: {best_params}")
    print(f"{model_name} best CV score: {bayes_search.best_score_:.4f}")
    
    best_params_copy = best_params.copy()
    best_params_copy['Model'] = model_name
    best_params_copy['Best CV Score (Log Space)'] = bayes_search.best_score_
    pd.DataFrame([best_params_copy]).to_excel(f'{model_name}_best_parameters.xlsx', index=False)

    train_pred_log = best_model.predict(X_train_processed)
    test_pred_log = best_model.predict(X_test_processed)

    pred_df = pd.DataFrame({
        'Log_Actual': np.concatenate([y_train, y_test]),
        'Log_Predicted': np.concatenate([train_pred_log, test_pred_log]),
        'Set': ['Train'] * len(y_train) + ['Test'] * len(y_test)
    })
    pred_df.to_excel(f'{model_name}_predictions.xlsx', index=False)

    log_train_r2 = r2_score(y_train, train_pred_log)
    log_test_r2 = r2_score(y_test, test_pred_log)
    log_train_mae = mean_absolute_error(y_train, train_pred_log)
    log_test_mae = mean_absolute_error(y_test, test_pred_log)
    log_train_rmse = np.sqrt(mean_squared_error(y_train, train_pred_log))
    log_test_rmse = np.sqrt(mean_squared_error(y_test, test_pred_log))

    results = [{
        "Model": model_name,
        "Log Train R²": log_train_r2,
        "Log Test R²": log_test_r2,
        "Log Train MAE": log_train_mae,
        "Log Test MAE": log_test_mae,
        "Log Train RMSE": log_train_rmse,
        "Log Test RMSE": log_test_rmse
    }]

    importance_df = get_feature_importance(best_model, X_test_processed, final_features)
    importance_df.to_excel(f'{model_name}_feature_importance.xlsx', index=False)

    result_df = pd.DataFrame(results)
    result_df.to_excel(f'{model_name}_final_results.xlsx', index=False)
    
    print("\nFinal Performance Metrics (Log Space):")
    print(result_df[['Model', 'Log Test R²', 'Log Test MAE', 'Log Test RMSE']].round(3))
    print(f"\nBest parameters saved to '{model_name}_best_parameters.xlsx'")


if __name__ == "__main__":
    train_model()