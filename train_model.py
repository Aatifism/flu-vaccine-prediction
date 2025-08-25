import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.metrics import f1_score, recall_score, precision_score, accuracy_score, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import StackingClassifier, RandomForestClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import BaseEstimator, TransformerMixin
import joblib

class SafeFeatureEngineer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        X = X.copy()
        
        if 'age' in X.columns:
            X['is_elderly'] = (X['age'] > 60).astype(int)
        else:
            X['is_elderly'] = 0
            
        health_related = [col for col in X.columns 
                        if ('health' in col.lower() or 
                            'disease' in col.lower() or 
                            'chronic' in col.lower())]
        
        binary_cols = [col for col in health_related 
                      if X[col].nunique() == 2 and X[col].dtype in ['int64', 'float64']]
        
        if len(binary_cols) >= 2:
            X['health_risk'] = (X[binary_cols[0]].astype(bool) & 
                              X[binary_cols[1]].astype(bool)).astype(int)
        else:
            X['health_risk'] = 0
            
        return X

def run_stacking_pipeline(X, y, vaccine_name, test_data=None):
    print(f"\n🎯 Evaluating for: {vaccine_name}")

    
    feature_engineer = SafeFeatureEngineer()

    
    num_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    cat_cols = X.select_dtypes(include=["object"]).columns.tolist()

    
    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    cat_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    preprocessor = ColumnTransformer([
        ("num", num_pipeline, num_cols),
        ("cat", cat_pipeline, cat_cols)
    ])

    
    base_models = [
            ('rf', RandomForestClassifier(
        n_estimators=500,
        max_depth=8,
        class_weight='balanced_subsample',
        min_samples_split=10,
        random_state=42
    )),
    ('xgb', XGBClassifier(
        eval_metric='logloss',
        n_estimators=500,
        learning_rate=0.1,
        max_depth=8,
        reg_alpha=0.1,
        use_label_encoder=False,
        random_state=42
    )),
    ('lgbm', LGBMClassifier(
        n_estimators=500,
        learning_rate=0.1,
        max_depth=8,
        min_child_samples=10,
        class_weight='balanced',
        random_state=42
    ))
    ]
    
    final_estimator = LogisticRegression(
        class_weight='balanced',
        C=0.1,
        max_iter=1000,
        random_state=42
    )

    stack_model = StackingClassifier(
        estimators=base_models,
        final_estimator=final_estimator,
        passthrough=True,
        cv=5
    )
    
    pipeline = ImbPipeline(steps=[
        ("feature_engineer", feature_engineer),
        ("preprocessor", preprocessor),
        ("classifier", stack_model)
    ])

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    metrics = {
        "f1": [], 
        "recall": [], 
        "precision": [], 
        "accuracy": [],
        "roc_auc": []
    }

    for fold, (train_idx, val_idx) in enumerate(cv.split(X, y)):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_val)
        y_proba = pipeline.predict_proba(X_val)[:, 1]

        metrics["f1"].append(f1_score(y_val, y_pred))
        metrics["recall"].append(recall_score(y_val, y_pred))
        metrics["precision"].append(precision_score(y_val, y_pred))
        metrics["accuracy"].append(accuracy_score(y_val, y_pred))
        metrics["roc_auc"].append(roc_auc_score(y_val, y_proba))

        print(f"Fold {fold+1} - F1: {metrics['f1'][-1]:.4f}, "
              f"Recall: {metrics['recall'][-1]:.4f}, "
              f"Precision: {metrics['precision'][-1]:.4f}, "
              f"Accuracy: {metrics['accuracy'][-1]:.4f}, "
              f"ROC AUC: {metrics['roc_auc'][-1]:.4f}")

    print(f"\n📊 Final Avg for {vaccine_name} (stacking) => "
          f"F1: {np.mean(metrics['f1']):.4f}, "
          f"Recall: {np.mean(metrics['recall']):.4f}, "
          f"Precision: {np.mean(metrics['precision']):.4f}, "
          f"Accuracy: {np.mean(metrics['accuracy']):.4f}, "
          f"ROC AUC: {np.mean(metrics['roc_auc']):.4f}")
    

    pipeline.fit(X, y)
    
    y_train_proba = pipeline.predict_proba(X)[:, 1]
    final_roc_auc = roc_auc_score(y, y_train_proba)
    joblib.dump(pipeline, 'model_pipeline.pkl')
    print(f"\n🏆 Final Training ROC AUC for {vaccine_name}: {final_roc_auc:.4f}")
    
    if test_data is not None:
        test_data = feature_engineer.transform(test_data)
        y_proba = pipeline.predict_proba(test_data)[:, 1]
        return y_proba, final_roc_auc
    
    return None, final_roc_auc

if __name__ == "__main__":

    train_features = pd.read_csv("D:/Flu Shot Learning Predict H1N1 and Seasonal Flu Vaccines/data/training_set_features.csv")
    train_labels = pd.read_csv("D:/Flu Shot Learning Predict H1N1 and Seasonal Flu Vaccines/data/training_set_labels.csv")
    test_features = pd.read_csv("D:/Flu Shot Learning Predict H1N1 and Seasonal Flu Vaccines/data/test_set_features.csv")

    print("\nAvailable columns in training data:")
    print(train_features.columns.tolist())

    test_respondent_ids = test_features["respondent_id"]

    X_train = train_features.drop("respondent_id", axis=1)
    X_test = test_features.drop("respondent_id", axis=1)

    h1n1_proba, h1n1_roc_auc = run_stacking_pipeline(X_train, train_labels["h1n1_vaccine"], "h1n1_vaccine", X_test)
    seasonal_proba, seasonal_roc_auc = run_stacking_pipeline(X_train, train_labels["seasonal_vaccine"], "seasonal_vaccine", X_test)

    mean_roc_auc = (h1n1_roc_auc + seasonal_roc_auc) / 2
    print(f"\n🌟 Overall Mean ROC AUC Score: {mean_roc_auc:.4f}")

    
    submission_df = pd.DataFrame({
        "respondent_id": test_respondent_ids,
        "h1n1_vaccine": np.round(h1n1_proba, 1),
        "seasonal_vaccine": np.round(seasonal_proba, 1)
    })
    
    # submission_file_path = "D:/Flu Shot Learning Predict H1N1 and Seasonal Flu Vaccines/data/submission.csv"
    # submission_df.to_csv(submission_file_path, index=False)

    # print(f"\n✅ Submission file saved to: {submission_file_path}")
    # print("\nSample submission:")
    # print(submission_df.head())