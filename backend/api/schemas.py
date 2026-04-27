"""
API 입출력 Pydantic 스키마 — Telco Churn 컬럼 기반
"""

from typing import Literal
from pydantic import BaseModel, Field


YesNo = Literal['Yes', 'No']
YesNoNoInternet = Literal['Yes', 'No', 'No internet service']


class CustomerInput(BaseModel):
    gender: Literal['Male', 'Female']
    SeniorCitizen: int = Field(ge=0, le=1)
    Partner: YesNo
    Dependents: YesNo
    tenure: int = Field(ge=0, le=120)
    PhoneService: YesNo
    MultipleLines: Literal['Yes', 'No', 'No phone service']
    InternetService: Literal['DSL', 'Fiber optic', 'No']
    OnlineSecurity: YesNoNoInternet
    OnlineBackup: YesNoNoInternet
    DeviceProtection: YesNoNoInternet
    TechSupport: YesNoNoInternet
    StreamingTV: YesNoNoInternet
    StreamingMovies: YesNoNoInternet
    Contract: Literal['Month-to-month', 'One year', 'Two year']
    PaperlessBilling: YesNo
    PaymentMethod: Literal[
        'Bank transfer (automatic)',
        'Credit card (automatic)',
        'Electronic check',
        'Mailed check',
    ]
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)


class PredictResponse(BaseModel):
    probability: float
    label: int
    threshold: float
    model: str


class ModelMetric(BaseModel):
    Model: str
    Accuracy: float
    Precision: float
    Recall: float
    F1_Score: float = Field(alias='F1-Score')
    AUC: float
    PR_AUC: float = Field(alias='PR-AUC')
    Threshold: float | None = None
    CV_F1_mean: float | None = Field(default=None, alias='CV F1 (mean)')
    CV_F1_std: float | None = Field(default=None, alias='CV F1 (std)')

    model_config = {'populate_by_name': True}


class EdaSummary(BaseModel):
    n_rows: int
    n_cols: int
    churn_rate: float
    columns: list[str]
