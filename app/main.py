import time
from pathlib import Path
from contextlib import asynccontextmanager

import torch

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.model import SimpleCNN
from app.preprocessing import preprocess_image
from app.schemas import PredictionRequest, PredictionResponse
from app.monitoring import Monitor


MODEL_PATH = (
    Path(__file__).resolve().parent.parent
    / "models"
    / "mnist_cnn.pt"
)


@asynccontextmanager
async def lifespan(app: FastAPI):

    torch.set_num_threads(1)

    model = SimpleCNN()

    model.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location="cpu",
            weights_only=True
        )
    )

    model.eval()

    app.state.model = model
    app.state.monitor = Monitor()

    print("MNIST model loaded successfully!")
    print("Monitoring system initialized!")

    yield


app = FastAPI(
    title="MNIST Inference API",
    description="Lab 10 - Deployment and MLOps",
    version="1.1.0",
    lifespan=lifespan
)


@app.middleware("http")
async def monitor_requests(request: Request, call_next):

    start = time.perf_counter()

    response = await call_next(request)

    latency = (time.perf_counter() - start) * 1000

    details = getattr(
        request.state,
        "prediction_details",
        {}
    )

    request.app.state.monitor.log_request(
        **details,
        latency_ms=round(latency, 3),
        status_code=response.status_code,
        endpoint=request.url.path
    )

    return response


@app.exception_handler(RequestValidationError)
async def validation_handler(
    request: Request,
    exc: RequestValidationError
):

    return JSONResponse(
        status_code=400,
        content={
            "detail": "Invalid input. Provide a 28x28 numeric image."
        }
    )


@app.get("/health")
def health():

    return {
        "status": "healthy",
        "model": "SimpleCNN",
        "device": "cpu"
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(data: PredictionRequest, request: Request):

    start = time.perf_counter()

    try:

        tensor = preprocess_image(data.image)

    except (ValueError, TypeError, OverflowError) as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    with torch.inference_mode():

        logits = request.app.state.model(tensor)

        probabilities = torch.softmax(
            logits, dim=1
        )[0]

        prediction = int(probabilities.argmax().item())

        confidence = float(
            probabilities[prediction].item()
        )

    latency = (time.perf_counter() - start) * 1000

    request.state.prediction_details = {
        "image": data.image,
        "prediction": prediction,
        "confidence": confidence
    }

    return {
        "prediction": prediction,
        "confidence": confidence,
        "probabilities": probabilities.tolist(),
        "latency_ms": round(latency, 3)
    }