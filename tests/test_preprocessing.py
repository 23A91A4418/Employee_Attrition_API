import pandas as pd
import numpy as np
import pytest
from app.preprocessing import get_features_and_target, build_preprocessing_pipeline, DROP_COLS

def test_get_features_and_target():
    # Construct a dummy DataFrame
    dummy_data = {
        "Age": [30, 40],
        "Attrition": ["Yes", "No"],
        "EmployeeCount": [1, 1],
        "EmployeeNumber": [101, 102],
        "Over18": ["Y", "Y"],
        "StandardHours": [80, 80],
        "Gender": ["Male", "Female"]
    }
    df = pd.DataFrame(dummy_data)
    
    X, y = get_features_and_target(df)
    
    # Assert useless columns are dropped
    for col in DROP_COLS:
        assert col not in X.columns
        
    # Assert Attrition target is dropped from X and correctly mapped in y
    assert "Attrition" not in X.columns
    assert list(y) == [1, 0]
    
    # Assert remaining features are kept
    assert "Age" in X.columns
    assert "Gender" in X.columns

def test_build_preprocessing_pipeline():
    dummy_data = {
        "Age": [30, 40, 50],
        "Gender": ["Male", "Female", "Male"],
        "DailyRate": [1000, 1100, 1200]
    }
    X = pd.DataFrame(dummy_data)
    
    preprocessor = build_preprocessing_pipeline(X)
    preprocessor.fit(X)
    
    X_trans = preprocessor.transform(X)
    
    # Age and DailyRate are numerical (2 columns).
    # Gender is categorical with Male/Female (which results in 2 columns after OneHotEncoder).
    # Total preprocessed columns should be 4
    assert X_trans.shape == (3, 4)
    
    # Verify we can get feature names
    feature_names = preprocessor.get_feature_names_out()
    assert len(feature_names) == 4
    assert any("num__Age" in name for name in feature_names)
    assert any("cat__Gender" in name for name in feature_names)
