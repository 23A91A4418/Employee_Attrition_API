import os
import joblib
import shap
import pandas as pd
import numpy as np

# Global variables for caching model artifacts
model = None
preprocessor = None
explainer = None
feature_names = None

def load_artifacts(model_path='models/attrition_model.joblib', preprocessor_path='models/preprocessor.joblib'):
    """
    Loads serialized ML model and preprocessing pipeline.
    Instantiates the SHAP TreeExplainer and extracts feature names.
    """
    global model, preprocessor, explainer, feature_names
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found at: {model_path}")
    if not os.path.exists(preprocessor_path):
        raise FileNotFoundError(f"Preprocessor file not found at: {preprocessor_path}")
        
    model = joblib.load(model_path)
    preprocessor = joblib.load(preprocessor_path)
    
    # Extract feature names from ColumnTransformer
    feature_names = preprocessor.get_feature_names_out().tolist()
    
    # Initialize SHAP TreeExplainer
    # RandomForestClassifier is a tree model, so TreeExplainer is fast and exact
    explainer = shap.TreeExplainer(model)

def predict_attrition(data_point: pd.DataFrame):
    """
    Runs model inference on raw input.
    Returns:
        int: prediction (0 or 1)
        float: probability of positive class (attrition='Yes')
    """
    if model is None or preprocessor is None:
        raise RuntimeError("ML artifacts are not loaded. Call load_artifacts() first.")
        
    processed_data = preprocessor.transform(data_point)
    prediction = model.predict(processed_data)
    proba = model.predict_proba(processed_data)[:, 1]
    
    return int(prediction[0]), float(proba[0])

def explain_prediction(data_point: pd.DataFrame):
    """
    Generates SHAP explanations for a single data point.
    Returns:
        dict: mapping of preprocessed feature names to their local SHAP value contribution
    """
    if model is None or preprocessor is None or explainer is None or feature_names is None:
        raise RuntimeError("ML artifacts are not loaded. Call load_artifacts() first.")
        
    processed_data = preprocessor.transform(data_point)
    
    # Handle sparse matrix output if any transformer returns sparse
    if hasattr(processed_data, "toarray"):
        processed_data = processed_data.toarray()
        
    shap_values = explainer.shap_values(processed_data)
    
    # Resolve binary classification SHAP dimensions
    # Depending on SHAP/sklearn version, shap_values can be:
    # 1. A list of 2D arrays (one for each class)
    # 2. A 3D array of shape (n_samples, n_features, n_classes)
    # 3. A 2D array of shape (n_samples, n_features) (if single class is explained)
    if isinstance(shap_values, list):
        if len(shap_values) > 1:
            # Positive class (Attrition = Yes) is at index 1
            sample_shap = shap_values[1][0]
        else:
            sample_shap = shap_values[0][0]
    elif isinstance(shap_values, np.ndarray):
        if shap_values.ndim == 3:
            # Shape is (n_samples, n_features, n_classes)
            sample_shap = shap_values[0, :, 1]
        elif shap_values.ndim == 2:
            # Shape is (n_samples, n_features)
            sample_shap = shap_values[0]
        else:
            raise ValueError(f"Unexpected SHAP values shape: {shap_values.shape}")
    else:
        raise TypeError(f"Unexpected SHAP values type: {type(shap_values)}")
        
    # Map SHAP values to feature names
    explanation = {name: float(val) for name, val in zip(feature_names, sample_shap)}
    return explanation
