# Employee Attrition Predictor Service

A production-ready microservice built with **FastAPI** to serve machine learning predictions and local feature explanations (**SHAP**) for employee attrition risk, packaged with **Docker**.

## Project Objective

Employee attrition represents a significant expense and disruption for modern organizations. This project builds a complete end-to-end MLOps lifecycle to predict employee attrition using the fictional IBM HR Analytics dataset, exposing endpoints for inference and explainability. Using **SHAP (SHapley Additive exPlanations)**, it provides granular, local insights into *why* the model predicts a specific employee is at risk of leaving, enabling HR professionals to deploy targeted, personalized retention strategies.

---

## Project Structure

```text
my-attrition-predictor/
├── app/
│   ├── __init__.py            # Python package initialization
│   ├── api_models.py          # Pydantic request/response models with validation
│   ├── main.py                # FastAPI application endpoints & lifespan handlers
│   ├── model_inference.py     # Model loading, predictions, and SHAP calculations
│   └── preprocessing.py       # Custom preprocessing pipeline and target splitting
├── data/
│   └── WA_Fn-UseC_-HR-Employee-Attrition.csv # Downloaded HR dataset
├── models/
│   ├── attrition_model.joblib # Trained Random Forest Classifier
│   └── preprocessor.joblib    # Fitted preprocessing ColumnTransformer
├── scripts/
│   ├── download_data.py       # Programmatic dataset downloader
│   └── train.py               # Model training, evaluation, and serialization script
├── tests/
│   ├── test_api.py            # Unit tests for FastAPI endpoints
│   ├── test_inference.py      # Unit tests for model inference & SHAP
│   └── test_preprocessing.py  # Unit tests for preprocessing transformations
├── .dockerignore              # Files to exclude from Docker build context
├── .env.example               # Example env configuration
├── docker-compose.yml         # Compose configuration for the service
├── Dockerfile                 # Multi-stage Docker image build
├── requirements.txt           # Main python dependencies
└── README.md                  # Comprehensive project documentation
```

---

## Architecture & Design Choices

1. **FastAPI Microservice**: FastAPI is chosen for its high performance, automatic OpenAPI documentation (Swagger UI), and robust validation using Pydantic.
2. **Pydantic Validation**: Strict types and constraints (e.g., `Age` ge=18, le=60) are enforced on the inputs to prevent bad requests. Uninformative columns like `EmployeeCount` and `EmployeeNumber` are set as optional with default values in the schema so client payloads can still match raw dataset rows, but they are dropped during preprocessing.
3. **Reproducible Pipelines**: The dataset preprocessing uses a scikit-learn `ColumnTransformer` (StandardScaler for numeric, OneHotEncoder for categorical) which is fit during training and saved to disk. The exact same preprocessor is loaded and run during serving, avoiding any training-serving skew.
4. **SHAP TreeExplainer**: Since we use a tree-based model (Random Forest), we can use SHAP's exact `TreeExplainer` which is extremely fast and accurate. It extracts the shap values of the positive class (`Attrition = Yes`) to return feature contributions.
5. **Class-Imbalanced Training**: Since attrition only makes up ~16% of the dataset, we configure the `RandomForestClassifier` with `class_weight='balanced'` and use a stratified split (70/30) to preserve the class ratios.
6. **Multi-stage Dockerfile**: Uses a compilation/build stage (`builder`) to compile packages and a separate runner stage (`runner`) to minimize image size and exclude compiler tools from the production environment.

---

## Machine Learning Insights & Model Performance

### Exploratory Data Analysis (EDA) Findings
- **Target Imbalance**: The dataset contains 1,470 records where attrition is ~16.1% (237 Yes, 1,233 No). Accuracy alone is an unreliable metric; focus is shifted to ROC-AUC, Recall, and F1-Score.
- **Key Attrition Drivers**: 
  - **Overtime**: Employees working overtime (`OverTime='Yes'`) leave at a much higher rate.
  - **Income & Age**: Younger employees and those with lower monthly incomes show elevated attrition risk.
  - **Role Stability**: Employees with shorter tenures (`YearsAtCompany`, `YearsWithCurrManager`) are significantly more likely to leave.
  - **Travel**: Employees who travel frequently (`BusinessTravel='Travel_Frequently'`) exhibit higher turnover.

### Model Evaluation Metrics (Test Set)
After training the Random Forest model, we achieved the following metrics on the 30% stratified test set (441 samples):

| Metric | Score | Description |
| :--- | :---: | :--- |
| **Accuracy** | 83.22% | Overall fraction of correct predictions |
| **Precision** | 45.71% | Out of all predicted attrition, how many actually left |
| **Recall** | 22.54% | Out of all actual attrition, how many did the model catch |
| **F1-Score** | 30.19% | Harmonic mean of Precision and Recall |
| **ROC-AUC** | 76.98% | Model's ability to distinguish between classes across thresholds |

### SHAP Explanations in Action
SHAP values represent the change in log-odds (or probability) of the prediction contributed by each feature. 
- **Positive SHAP value**: Pushes the model prediction *towards* Attrition ("Yes").
- **Negative SHAP value**: Pushes the model prediction *away* from Attrition ("No").
- *Example*: For an employee with low salary and high overtime, `OverTime_Yes` and `MonthlyIncome` will have positive SHAP values. HR managers can inspect these values to see exactly *why* that employee is flagged and implement custom incentives (e.g. compensation adjustment, work-load reduction).

---

## Setup & Execution

### 1. Local Environment Setup

1. **Clone the repository** and navigate to the project directory:
   ```bash
   cd Employee_Attrition_API
   ```

2. **Create and activate a virtual environment**:
   ```bash
   # Windows (PowerShell)
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   
   # Linux/macOS
   python -m venv venv
   source venv/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Download the dataset**:
   ```bash
   python scripts/download_data.py
   ```

5. **Train the model and save artifacts**:
   ```bash
   # On Windows
   $env:PYTHONPATH="." ; python scripts/train.py
   
   # On Linux/macOS
   PYTHONPATH=. python scripts/train.py
   ```

6. **Run the FastAPI server**:
   ```bash
   uvicorn app.main:app --reload
   ```
   The service will start on [http://127.0.0.1:8000](http://127.0.0.1:8000). You can access interactive documentation at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

---

### 2. Running via Docker

#### Dockerfile (Manual Build)
1. **Build the image**:
   ```bash
   docker build -t attrition-predictor .
   ```
2. **Run the container**:
   ```bash
   docker run -d -p 8000:8000 --name attrition-api attrition-predictor
   ```

#### Docker Compose (Recommended)
Simply spin up the service in one command:
```bash
docker-compose up --build -d
```
This builds and runs the service, exposing port `8000`.

---

## API Documentation

### 1. Health Check
* **Endpoint**: `GET /health`
* **Description**: Verifies the service is up and the model and preprocessor are loaded.
* **Curl Example**:
  ```bash
  curl http://127.0.0.1:8000/health
  ```
* **Success Response (200 OK)**:
  ```json
  {
    "status": "ok",
    "model_loaded": true
  }
  ```

### 2. Predict Attrition
* **Endpoint**: `POST /predict`
* **Description**: Preprocesses inputs, runs model inference, and returns predicted class and probability.
* **Curl Example**:
  ```bash
  curl -X POST http://127.0.0.1:8000/predict \
    -H "Content-Type: application/json" \
    -d '{
      "Age": 41,
      "BusinessTravel": "Travel_Rarely",
      "DailyRate": 1102,
      "Department": "Sales",
      "DistanceFromHome": 1,
      "Education": 2,
      "EducationField": "Life Sciences",
      "EnvironmentSatisfaction": 2,
      "Gender": "Female",
      "HourlyRate": 94,
      "JobInvolvement": 3,
      "JobLevel": 2,
      "JobRole": "Sales Executive",
      "JobSatisfaction": 4,
      "MaritalStatus": "Single",
      "MonthlyIncome": 5993,
      "MonthlyRate": 19479,
      "NumCompaniesWorked": 8,
      "OverTime": "Yes",
      "PercentSalaryHike": 11,
      "PerformanceRating": 3,
      "RelationshipSatisfaction": 1,
      "StockOptionLevel": 0,
      "TotalWorkingYears": 8,
      "TrainingTimesLastYear": 0,
      "WorkLifeBalance": 1,
      "YearsAtCompany": 6,
      "YearsInCurrentRole": 4,
      "YearsSinceLastPromotion": 0,
      "YearsWithCurrManager": 5
    }'
  ```
* **Success Response (200 OK)**:
  ```json
  {
    "prediction": "No",
    "probability": 0.38466666666666666
  }
  ```

### 3. Local Explanation (SHAP)
* **Endpoint**: `POST /explain`
* **Description**: Returns prediction alongside the list of SHAP values mapping feature contributions.
* **Curl Example**:
  ```bash
  curl -X POST http://127.0.0.1:8000/explain \
    -H "Content-Type: application/json" \
    -d '{
      "Age": 41,
      "BusinessTravel": "Travel_Rarely",
      "DailyRate": 1102,
      "Department": "Sales",
      "DistanceFromHome": 1,
      "Education": 2,
      "EducationField": "Life Sciences",
      "EnvironmentSatisfaction": 2,
      "Gender": "Female",
      "HourlyRate": 94,
      "JobInvolvement": 3,
      "JobLevel": 2,
      "JobRole": "Sales Executive",
      "JobSatisfaction": 4,
      "MaritalStatus": "Single",
      "MonthlyIncome": 5993,
      "MonthlyRate": 19479,
      "NumCompaniesWorked": 8,
      "OverTime": "Yes",
      "PercentSalaryHike": 11,
      "PerformanceRating": 3,
      "RelationshipSatisfaction": 1,
      "StockOptionLevel": 0,
      "TotalWorkingYears": 8,
      "TrainingTimesLastYear": 0,
      "WorkLifeBalance": 1,
      "YearsAtCompany": 6,
      "YearsInCurrentRole": 4,
      "YearsSinceLastPromotion": 0,
      "YearsWithCurrManager": 5
    }'
  ```
* **Success Response (200 OK)**:
  ```json
  {
    "prediction": "No",
    "probability": 0.38466666666666666,
    "shap_values": {
      "num__Age": -0.03799404217147827,
      "num__DailyRate": -0.013500888921419779,
      "num__DistanceFromHome": -0.02632634568611781,
      "num__Education": -0.006319155458392176,
      "num__EnvironmentSatisfaction": 0.006704587870335049,
      "num__HourlyRate": -0.015446678864703544,
      "num__JobInvolvement": -0.005949088544837581,
      "num__JobLevel": -0.005723211041938927,
      "num__JobSatisfaction": -0.018177705193910834,
      "num__MonthlyIncome": -0.023469888365611183,
      "num__MonthlyRate": -0.0028069499008985854,
      "num__NumCompaniesWorked": 0.05078920670474569,
      "num__PercentSalaryHike": 0.008497395015386088,
      "num__PerformanceRating": -0.0003372470643900592,
      "num__RelationshipSatisfaction": 0.019151550958564024,
      "num__StockOptionLevel": 0.049381973059881855,
      "num__TotalWorkingYears": 0.0034840438318182743,
      "num__TrainingTimesLastYear": 0.009734689498263152,
      "num__WorkLifeBalance": 0.03459908970923055,
      "num__YearsAtCompany": -0.011741727092787834,
      "num__YearsInCurrentRole": -0.007086680280764121,
      "num__YearsSinceLastPromotion": -0.004460386234057865,
      "num__YearsWithCurrManager": -0.011308149495769747,
      "cat__BusinessTravel_Non-Travel": 0.0006202530896016142,
      "cat__BusinessTravel_Travel_Frequently": -0.0040417826848243085,
      "cat__BusinessTravel_Travel_Rarely": -0.0011998658253139887,
      "cat__Department_Human Resources": -1.0463025686036735e-05,
      "cat__Department_Research & Development": 0.017916103328227658,
      "cat__Department_Sales": 0.01790307229046648,
      ...
    }
  }
  ```

---

## Running Tests

Unit tests are written with `pytest` and code coverage is tracked using `pytest-cov`.

To execute all tests and calculate test coverage for the `app` directory:
```bash
# On Windows
$env:PYTHONPATH="." ; pytest --cov=app tests/

# On Linux/macOS
PYTHONPATH=. pytest --cov=app tests/
```
The test suite validates preprocessing operations, model inference, SHAP outputs, and API routes (including invalid schemas).