from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    image: list[list[float]]


class PredictionResponse(BaseModel):
    prediction: int = Field(ge=0, le=9)
    confidence: float = Field(ge=0, le=1)
    probabilities: list[float] = Field(
        min_length=10,
        max_length=10
    )
    latency_ms: float = Field(ge=0)