"""Load the trained assignment CNN once and classify decoded images."""

import hashlib
import json
from pathlib import Path

import torch
from PIL import Image

from app.cnn import AssignmentCNN, CIFAR10_CLASSES
from app.preprocessing import PREPROCESSING, inference_transform

MODEL_ID = "assignment2-cifar10-cnn"
MODEL_DIR = Path(__file__).resolve().parents[1] / "models"


class ImageClassifier:
    def __init__(self, model_dir: Path = MODEL_DIR):
        checkpoint = model_dir / "cifar10_cnn.pt"
        metadata = model_dir / "training_metrics.json"
        if not checkpoint.is_file() or not metadata.is_file():
            raise RuntimeError(
                "Trained CNN artifacts are missing. Include the submission's models/ folder "
                "or run python -m scripts.train_cnn before starting the API."
            )
        self.model = AssignmentCNN()
        self.model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        self.model.eval()
        self.transform = inference_transform()
        self.metadata = json.loads(metadata.read_text(encoding="utf-8"))
        self.sha256 = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        if self.metadata.get("checkpoint_sha256") != self.sha256:
            raise RuntimeError("CNN checkpoint hash does not match its training metadata.")
        if (self.metadata.get("class_names") != list(CIFAR10_CLASSES)
                or self.metadata.get("preprocessing") != PREPROCESSING
                or self.metadata.get("parameter_count") != 825398):
            raise RuntimeError("CNN class order, preprocessing, or architecture metadata is incompatible.")

    def predict(self, image: Image.Image) -> dict:
        with torch.inference_mode():
            logits = self.model(self.transform(image).unsqueeze(0))
            probabilities = torch.softmax(logits, dim=1)[0].tolist()
        class_id = max(range(len(probabilities)), key=probabilities.__getitem__)
        return {
            "class_id": class_id,
            "class_name": CIFAR10_CLASSES[class_id],
            "confidence": probabilities[class_id],
            "probabilities": dict(zip(CIFAR10_CLASSES, probabilities)),
            "model": MODEL_ID,
        }

    def describe(self) -> dict:
        return {
            "model": MODEL_ID,
            "classes": list(CIFAR10_CLASSES),
            "input_shape": [3, 64, 64],
            "parameter_count": sum(parameter.numel() for parameter in self.model.parameters()),
            "checkpoint_sha256": self.sha256,
            "training": self.metadata,
        }
