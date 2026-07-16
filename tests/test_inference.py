import os
import pytest
import pandas as pd
from app.preprocessing import get_features_and_target
from app.model_inference import load_artifacts, predict_attrition, explain_prediction
import app.model_inference as inference

@pytest.fixture(scope="module")
def setup_inference():
    # Ensure artifacts are loaded for tests
    model_path = "models/attrition_model.joblib"
    preprocessor_path = "models/preprocessor.joblib"
    load_artifacts(model_path, preprocessor_path)

def test_predict_attrition(setup_inference):
    # Load first row of dataset for evaluation
    df = pd.read_csv("data/WA_Fn-UseC_-HR-Employee-Attrition.csv").head(1)
    X, _ = get_features_and_target(df)
    
    pred, proba = predict_attrition(X)
    
    assert isinstance(pred, int)
    assert pred in [0, 1]
    assert isinstance(proba, float)
    assert 0.0 <= proba <= 1.0

def test_explain_prediction(setup_inference):
    df = pd.read_csv("data/WA_Fn-UseC_-HR-Employee-Attrition.csv").head(1)
    X, _ = get_features_and_target(df)
    
    explanations = explain_prediction(X)
    
    assert isinstance(explanations, dict)
    assert len(explanations) == len(inference.feature_names)
    
    # Check that all SHAP values are float types
    for key, value in explanations.items():
        assert isinstance(value, float)
