"""Prediction with the exported model. Needs no full TensorFlow installation."""

import io
import json
import threading
from pathlib import Path

import numpy as np
from ai_edge_litert.interpreter import Interpreter
from PIL import Image, ImageOps


class FlowerClassifier:
    """Loads the model once and classifies uploaded photos."""

    def __init__(self, model_path: str | Path, labels_path: str | Path):
        self.labels = json.loads(Path(labels_path).read_text())
        self.interpreter = Interpreter(model_path=str(model_path))
        self.interpreter.allocate_tensors()
        self.input = self.interpreter.get_input_details()[0]
        self.output = self.interpreter.get_output_details()[0]
        self.lock = threading.Lock()  # an interpreter can handle one request at a time

    def predict_array(self, batch: np.ndarray) -> np.ndarray:
        """Return class probabilities for one image of shape (1, height, width, 3)."""
        with self.lock:
            self.interpreter.set_tensor(self.input["index"], batch.astype(np.float32))
            self.interpreter.invoke()
            return self.interpreter.get_tensor(self.output["index"])[0].copy()

    def predict(self, content: bytes) -> list[dict]:
        """Classify an image file and return all classes, most likely first."""
        image = ImageOps.exif_transpose(Image.open(io.BytesIO(content))).convert("RGB")
        height, width = self.input["shape"][1:3]
        image = image.resize((int(width), int(height)), Image.Resampling.BILINEAR)
        probabilities = self.predict_array(np.asarray(image)[None])
        order = probabilities.argsort()[::-1]
        return [{"label": self.labels[i], "probability": float(probabilities[i])} for i in order]
