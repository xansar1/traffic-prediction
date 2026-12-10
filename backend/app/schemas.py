from pydantic import BaseModel, Field

class TrafficFeatures(BaseModel):
    hour: int = Field(ge=0, le=23)
    day_of_week: int = Field(ge=0, le=6)
    day_of_year: int = Field(ge=1, le=366)
    temperature: float = Field(default=28.0, ge=-20, le=60)
    rainfall_mm: float = Field(default=0.0, ge=0, le=500)
    vehicle_count: int = Field(ge=0, le=100000)
    road_capacity: int = Field(gt=0, le=100000)

class PredictionResponse(BaseModel):
    predicted_vehicle_count: float
    congestion_level: str
    model_status: str
    model_name: str
