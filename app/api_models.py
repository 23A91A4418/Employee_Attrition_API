from pydantic import BaseModel, Field
from typing import Dict, Literal, Optional

class EmployeeFeatures(BaseModel):
    Age: int = Field(..., description="Age of the employee", ge=18, le=60)
    BusinessTravel: Literal['Travel_Rarely', 'Travel_Frequently', 'Non-Travel'] = Field(
        ..., description="Frequency of business travel"
    )
    DailyRate: int = Field(..., description="Daily billing rate", ge=0)
    Department: Literal['Sales', 'Research & Development', 'Human Resources'] = Field(
        ..., description="Department the employee works in"
    )
    DistanceFromHome: int = Field(..., description="Distance from home in miles", ge=1)
    Education: int = Field(..., description="Education level (1-5)", ge=1, le=5)
    EducationField: Literal['Life Sciences', 'Other', 'Medical', 'Marketing', 'Technical Degree', 'Human Resources'] = Field(
        ..., description="Field of education"
    )
    EnvironmentSatisfaction: int = Field(..., description="Environment satisfaction (1-4)", ge=1, le=4)
    Gender: Literal['Male', 'Female'] = Field(..., description="Gender of the employee")
    HourlyRate: int = Field(..., description="Hourly billing rate", ge=0)
    JobInvolvement: int = Field(..., description="Job involvement level (1-4)", ge=1, le=4)
    JobLevel: int = Field(..., description="Job level (1-5)", ge=1, le=5)
    JobRole: Literal[
        'Sales Executive', 'Research Scientist', 'Laboratory Technician', 
        'Manufacturing Director', 'Healthcare Representative', 'Manager', 
        'Sales Representative', 'Research Director', 'Human Resources'
    ] = Field(..., description="Job role of the employee")
    JobSatisfaction: int = Field(..., description="Job satisfaction level (1-4)", ge=1, le=4)
    MaritalStatus: Literal['Single', 'Married', 'Divorced'] = Field(..., description="Marital status")
    MonthlyIncome: int = Field(..., description="Monthly income in USD", ge=0)
    MonthlyRate: int = Field(..., description="Monthly billing rate", ge=0)
    NumCompaniesWorked: int = Field(..., description="Number of companies worked at previously", ge=0)
    OverTime: Literal['Yes', 'No'] = Field(..., description="Whether the employee works overtime")
    PercentSalaryHike: int = Field(..., description="Percent salary hike", ge=0)
    PerformanceRating: int = Field(..., description="Performance rating (1-4)", ge=1, le=4)
    RelationshipSatisfaction: int = Field(..., description="Relationship satisfaction (1-4)", ge=1, le=4)
    StockOptionLevel: int = Field(..., description="Stock option level (0-3)", ge=0, le=3)
    TotalWorkingYears: int = Field(..., description="Total working years", ge=0)
    TrainingTimesLastYear: int = Field(..., description="Training times last year", ge=0)
    WorkLifeBalance: int = Field(..., description="Work life balance rating (1-4)", ge=1, le=4)
    YearsAtCompany: int = Field(..., description="Years at current company", ge=0)
    YearsInCurrentRole: int = Field(..., description="Years in current role", ge=0)
    YearsSinceLastPromotion: int = Field(..., description="Years since last promotion", ge=0)
    YearsWithCurrManager: int = Field(..., description="Years with current manager", ge=0)
    
    # Optional columns that are ignored by the preprocessor but exist in the dataset
    EmployeeCount: Optional[int] = Field(default=1, description="Constant value (ignored)")
    EmployeeNumber: Optional[int] = Field(default=0, description="Employee unique identifier (ignored)")
    Over18: Optional[str] = Field(default="Y", description="Age check (ignored)")
    StandardHours: Optional[int] = Field(default=80, description="Standard work hours (ignored)")

    # Enable pydantic serialization of models to dictionaries
    model_config = {
        "json_schema_extra": {
            "example": {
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
            }
        }
    }

class PredictionResponse(BaseModel):
    prediction: str = Field(..., description="Whether employee will leave ('Yes' or 'No')")
    probability: float = Field(..., description="Probability of attrition (0.0 to 1.0)", ge=0.0, le=1.0)

class ExplanationResponse(BaseModel):
    prediction: str = Field(..., description="Whether employee will leave ('Yes' or 'No')")
    probability: float = Field(..., description="Probability of attrition (0.0 to 1.0)", ge=0.0, le=1.0)
    shap_values: Dict[str, float] = Field(..., description="Local SHAP explanation values for each feature")
