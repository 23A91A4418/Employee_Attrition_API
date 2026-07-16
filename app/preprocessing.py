import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

# Useless columns that do not contribute to prediction (zero variance or unique IDs)
DROP_COLS = ["EmployeeCount", "EmployeeNumber", "Over18", "StandardHours"]

def get_features_and_target(df: pd.DataFrame):
    """
    Splits the dataframe into features X and target y, and maps target to binary integers.
    """
    X = df.drop(columns=[col for col in DROP_COLS if col in df.columns])
    
    y = None
    if "Attrition" in df.columns:
        # Map Attrition 'Yes' -> 1, 'No' -> 0
        y = df["Attrition"].map({"Yes": 1, "No": 0})
        X = X.drop(columns=["Attrition"])
        
    return X, y

def build_preprocessing_pipeline(X: pd.DataFrame) -> ColumnTransformer:
    """
    Builds a ColumnTransformer to scale numerical features and one-hot encode categorical features.
    """
    numerical_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
    
    # We use sparse_output=False to avoid returning sparse matrices, which simplifies SHAP analysis
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numerical_cols),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
        ],
        remainder='passthrough'
    )
    return preprocessor
