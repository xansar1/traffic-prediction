from pydantic import BaseModel, Field


class TrafficFeatures(BaseModel):
    """Features available when forecasting the next hour."""

    forecast_hour: int = Field(ge=0, le=23)
    forecast_day_of_week: int = Field(ge=0, le=6)
    forecast_month: int = Field(ge=1, le=12)
    traffic_current: float = Field(ge=0, le=100000)
    traffic_1h_ago: float = Field(ge=0, le=100000)
    traffic_24h_ago: float = Field(ge=0, le=100000)
    traffic_168h_ago: float = Field(ge=0, le=100000)


class PredictionResponse(BaseModel):
    predicted_traffic_volume: float
    congestion_level: str
    model_status: str
    model_name: str
