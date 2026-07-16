import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, accuracy_score, precision_score, recall_score, f1_score

from app.preprocessing import get_features_and_target, build_preprocessing_pipeline

def train_model():
    data_path = "data/WA_Fn-UseC_-HR-Employee-Attrition.csv"
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at {data_path}. Run download_data.py first.")
        
    print("Loading data...")
    df = pd.read_csv(data_path)
    
    print("Splitting features and target...")
    X, y = get_features_and_target(df)
    
    # 70/30 stratified train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    
    print(f"Train set size: {X_train.shape[0]}, Test set size: {X_test.shape[0]}")
    print(f"Attrition rate in train: {y_train.mean():.2%}, in test: {y_test.mean():.2%}")
    
    print("Building and fitting preprocessing pipeline...")
    preprocessor = build_preprocessing_pipeline(X_train)
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)
    
    # Extract feature names to make sure they are accessible later
    feature_names = preprocessor.get_feature_names_out()
    print(f"Number of preprocessed features: {len(feature_names)}")
    
    print("Training RandomForestClassifier...")
    # RandomForestClassifier with class_weight='balanced' to handle class imbalance
    model = RandomForestClassifier(
        n_estimators=150,
        max_depth=8,
        min_samples_split=5,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train_processed, y_train)
    
    print("Evaluating model...")
    y_pred = model.predict(X_test_processed)
    y_proba = model.predict_proba(X_test_processed)[:, 1]
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_proba)
    
    print("\n--- Model Evaluation Results ---")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    print(f"ROC-AUC:   {roc_auc:.4f}\n")
    print("Classification Report:")
    print(classification_report(y_test, y_pred))
    
    # Save artifacts
    models_dir = "models"
    os.makedirs(models_dir, exist_ok=True)
    
    preprocessor_path = os.path.join(models_dir, "preprocessor.joblib")
    model_path = os.path.join(models_dir, "attrition_model.joblib")
    
    print(f"Saving preprocessor to {preprocessor_path}...")
    joblib.dump(preprocessor, preprocessor_path)
    
    print(f"Saving trained model to {model_path}...")
    joblib.dump(model, model_path)
    
    print("Training script finished successfully!")

if __name__ == "__main__":
    train_model()
