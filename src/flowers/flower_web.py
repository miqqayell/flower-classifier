"""FastAPI web app: upload a flower photo and see which flower it is.

Start with: uvicorn flowers.flower_web:app --app-dir src
"""

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from PIL import Image
from pydantic import BaseModel

from flowers.predict import FlowerClassifier

MODEL_DIR = Path(os.getenv("MODEL_DIR", "serving"))
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
PAGE = Path(__file__).with_name("index.html")


class ClassProbability(BaseModel):
    """One flower type with its probability."""

    label: str
    probability: float


class Prediction(BaseModel):
    """Answer of the predict endpoint."""

    label: str
    probability: float
    all_classes: list[ClassProbability]


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model once, when the app starts."""
    app.state.classifier = FlowerClassifier(
        MODEL_DIR / "flower_model.tflite", MODEL_DIR / "labels.json"
    )
    yield


app = FastAPI(title="Flower classifier", version="1.0.0", lifespan=lifespan)


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def index() -> str:
    """Show the upload page."""
    return PAGE.read_text(encoding="utf-8")


@app.get("/health")
def health() -> dict:
    """Tell whether the model is loaded."""
    return {"status": "ok", "classes": app.state.classifier.labels}


@app.post("/predict", response_model=Prediction)
def predict(file: UploadFile = File(...)) -> Prediction:
    """Classify an uploaded JPEG, PNG or WebP photo."""
    content = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "The file is larger than 10 MB.")
    try:
        ranking = app.state.classifier.predict(content)
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
        raise HTTPException(422, "This file is not a readable image.") from error
    return Prediction(**ranking[0], all_classes=ranking)
