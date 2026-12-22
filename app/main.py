from __future__ import annotations

from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.model_service import ClusterIQService, PredictionPayload


STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="ClusterIQ API",
    description="Customer segmentation API powered by Agglomerative Clustering (Ward) & 3D PCA.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

service = ClusterIQService()


class CustomerInput(BaseModel):
    income: float = Field(..., ge=0, le=600000, description="Annual household income")
    age: float = Field(..., ge=18, le=89, description="Customer age in years")
    education: Literal["Graduate", "Postgraduate", "Undergraduate"]
    living_with: Literal["Partner", "Alone"]
    total_kids: float = Field(..., ge=0, le=10, description="Total children & teens at home")
    total_spending: float = Field(..., ge=0, le=10000, description="Total spending across categories")
    recency: float = Field(..., ge=0, le=365, description="Days since last purchase")
    customer_tenure_days: float = Field(..., ge=0, le=3650, description="Days since joining")
    num_deals_purchases: float = Field(..., ge=0, le=100)
    num_web_purchases: float = Field(..., ge=0, le=100)
    num_catalog_purchases: float = Field(..., ge=0, le=100)
    num_store_purchases: float = Field(..., ge=0, le=100)
    num_web_visits_month: float = Field(..., ge=0, le=100)
    complain: int = Field(0, ge=0, le=1)
    response: int = Field(0, ge=0, le=1)


@app.get("/api/health")
def health_check() -> dict:
    return {
        "status": "ok",
        "project": "ClusterIQ",
        "n_clusters": service.n_clusters,
        "n_features": len(service.feature_columns),
        "dataset_size": service.dataset_size,
    }


@app.get("/api/clusters")
def get_clusters() -> dict:
    return service.get_metadata()


@app.post("/api/predict")
def predict_segment(customer: CustomerInput) -> dict:
    if customer.education not in service.education_options:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid education '{customer.education}'. Allowed: {service.education_options}",
        )
    if customer.living_with not in service.living_with_options:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid living_with '{customer.living_with}'. Allowed: {service.living_with_options}",
        )

    payload = PredictionPayload(
        income=customer.income,
        recency=customer.recency,
        num_deals_purchases=customer.num_deals_purchases,
        num_web_purchases=customer.num_web_purchases,
        num_catalog_purchases=customer.num_catalog_purchases,
        num_store_purchases=customer.num_store_purchases,
        num_web_visits_month=customer.num_web_visits_month,
        complain=customer.complain,
        response=customer.response,
        age=customer.age,
        customer_tenure_days=customer.customer_tenure_days,
        total_spending=customer.total_spending,
        total_kids=customer.total_kids,
        education=customer.education,
        living_with=customer.living_with,
    )
    return service.predict(payload)


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "index.html"))
