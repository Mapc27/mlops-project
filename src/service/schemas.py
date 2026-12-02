"""Pydantic-схемы контракта REST API инференс-сервиса."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

ContractType = Literal["month-to-month", "one_year", "two_year"]
InternetService = Literal["fiber", "dsl", "none"]
PaymentMethod = Literal["electronic_check", "mailed_check", "bank_transfer", "credit_card"]


class Customer(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "customer_id": "C0000042",
                "tenure_months": 3,
                "monthly_charges": 89.4,
                "total_charges": 268.2,
                "contract_type": "month-to-month",
                "internet_service": "fiber",
                "payment_method": "electronic_check",
                "num_support_calls": 4,
                "has_tech_support": 0,
                "is_senior": 0,
                "avg_monthly_gb": 61.3,
            }
        }
    )

    customer_id: Optional[str] = Field(
        None, description="Необязательный ID клиента для стабильной маршрутизации"
    )
    tenure_months: int = Field(..., ge=0, le=200, description="Стаж клиента в месяцах")
    monthly_charges: float = Field(..., ge=0, le=1000, description="Ежемесячный платёж")
    total_charges: Optional[float] = Field(None, ge=0, description="Суммарные начисления")
    contract_type: ContractType
    internet_service: InternetService
    payment_method: PaymentMethod
    num_support_calls: int = Field(..., ge=0, le=100, description="Обращения в поддержку")
    has_tech_support: int = Field(..., ge=0, le=1, description="Подключена ли техподдержка")
    is_senior: int = Field(..., ge=0, le=1, description="Клиент старшего возраста")
    avg_monthly_gb: float = Field(..., ge=0, le=5000, description="Средний трафик, ГБ/мес")


class BatchRequest(BaseModel):
    items: list[Customer] = Field(..., min_length=1, max_length=1000)


class Prediction(BaseModel):
    churn_probability: float
    churn: int
    threshold: float
    model_version: str
    model_variant: str = "champion"


class BatchPrediction(BaseModel):
    predictions: list[Prediction]
    count: int


class FeatureContribution(BaseModel):
    feature: str
    contribution: float


class Explanation(BaseModel):
    churn_probability: float
    churn: int
    threshold: float
    method: Literal["linear_contribution", "global_importance"]
    top_features: list[FeatureContribution]
    model_version: str


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_version: str
    canary_share: float = 0.0


class ReloadResponse(BaseModel):
    status: Literal["reloaded", "error"]
    model_loaded: bool
    model_version: str
