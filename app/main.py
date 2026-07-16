import os
import pandas as pd
from fastapi import FastAPI, HTTPException, status
from fastapi.responses import JSONResponse
from app.api_models import EmployeeFeatures, PredictionResponse, ExplanationResponse
from app.model_inference import load_artifacts, predict_attrition, explain_prediction
import app.model_inference as inference

app = FastAPI(
    title="Employee Attrition Predictor",
    description="A FastAPI service serving RandomForest predictions and SHAP local explanations for employee attrition.",
    version="1.0.0"
)

@app.on_event("startup")
async def startup_event():
    """
    On startup, load the ML model and preprocessor artifacts.
    Gets path configuration from environment variables.
    """
    try:
        model_path = os.getenv('MODEL_PATH', 'models/attrition_model.joblib')
        preprocessor_path = os.getenv('PREPROCESSOR_PATH', 'models/preprocessor.joblib')
        load_artifacts(model_path, preprocessor_path)
        print("ML artifacts loaded successfully.")
    except Exception as e:
        print(f"Failed to load ML artifacts: {e}")
        # Raising a RuntimeError on startup prevents the server from starting in an invalid state
        raise RuntimeError(f"Failed to load ML artifacts: {e}")

@app.post("/predict", response_model=PredictionResponse, status_code=status.HTTP_200_OK)
async def predict(features: EmployeeFeatures):
    """
    Predicts attrition probability and class ('Yes' or 'No') for a given employee.
    """
    try:
        # Convert pydantic model to dict, then to DataFrame for preprocessing
        input_data = pd.DataFrame([features.model_dump()])
        prediction, probability = predict_attrition(input_data)
        
        return PredictionResponse(
            prediction="Yes" if prediction == 1 else "No",
            probability=probability
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction error: {str(e)}"
        )

@app.post("/explain", response_model=ExplanationResponse, status_code=status.HTTP_200_OK)
async def explain(features: EmployeeFeatures):
    """
    Predicts attrition and returns local SHAP explanation values for all features.
    """
    try:
        input_data = pd.DataFrame([features.model_dump()])
        prediction, probability = predict_attrition(input_data)
        shap_values = explain_prediction(input_data)
        
        return ExplanationResponse(
            prediction="Yes" if prediction == 1 else "No",
            probability=probability,
            shap_values=shap_values
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Explanation error: {str(e)}"
        )

@app.get("/health", status_code=status.HTTP_200_OK)
async def health_check():
    """
    Checks health of the service, specifically if the ML artifacts are successfully loaded.
    """
    if inference.model is None or inference.preprocessor is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model or preprocessor not loaded"
        )
    return {
        "status": "ok",
        "model_loaded": True
    }
