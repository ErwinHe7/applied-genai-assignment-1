"""Serve pretrained word vectors and a trained CIFAR-10 assignment CNN."""

from contextlib import asynccontextmanager
from io import BytesIO
from typing import Annotated
import warnings

import spacy
import torch
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel

from app.classifier import ImageClassifier

MODEL_NAME = "en_core_web_md"
MAX_WORD_LENGTH = 64
MAX_IMAGE_BYTES = 5 * 1024 * 1024
MAX_IMAGE_PIXELS = 4_000_000
SUPPORTED_IMAGE_FORMATS = {"PNG", "JPEG", "WEBP", "BMP"}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load vectors once, rather than loading the model for every request."""
    try:
        app.state.nlp = spacy.load(
            MODEL_NAME,
            exclude=["tok2vec", "tagger", "parser", "ner", "attribute_ruler", "lemmatizer"],
        )
    except OSError as exc:
        raise RuntimeError(
            f"The {MODEL_NAME} model is missing. Install requirements.txt before starting the API."
        ) from exc
    torch.set_num_threads(4)
    app.state.classifier = ImageClassifier()
    try:
        yield
    finally:
        del app.state.nlp
        del app.state.classifier


app = FastAPI(
    title="Applied Generative AI API",
    description="Pretrained word embeddings and CIFAR-10 image classification with the assignment CNN.",
    version="2.0.0",
    lifespan=lifespan,
)


class EmbeddingResponse(BaseModel):
    word: str
    model: str
    dimensions: int
    has_vector: bool
    embedding: list[float]


class ClassificationResponse(BaseModel):
    class_id: int
    class_name: str
    confidence: float
    probabilities: dict[str, float]
    model: str


@app.get("/")
def index():
    return {
        "message": "Applied Generative AI API",
        "documentation": "/docs",
        "example": "/embedding?word=apple",
        "image_classifier": "/classify",
        "cnn_metadata": "/cnn/model",
    }


@app.get("/health")
def health(request: Request):
    return {
        "status": "ok",
        "model": MODEL_NAME,
        "dimensions": request.app.state.nlp.vocab.vectors_length,
    }


@app.get("/embedding", response_model=EmbeddingResponse)
def embedding(
    request: Request,
    word: Annotated[
        str,
        Query(min_length=1, max_length=MAX_WORD_LENGTH, description="One word containing letters only."),
    ],
):
    """Normalize a word and return its complete pretrained vector."""
    normalized = word.strip().lower()
    if not normalized or not normalized.isalpha():
        raise HTTPException(
            status_code=422,
            detail="Provide one word containing letters only (no spaces, digits, or punctuation).",
        )

    lexeme = request.app.state.nlp.vocab[normalized]
    if not lexeme.has_vector:
        raise HTTPException(
            status_code=404,
            detail=f"No pretrained vector is available for '{normalized}' in {MODEL_NAME}.",
        )

    vector = lexeme.vector.tolist()
    return EmbeddingResponse(
        word=normalized,
        model=MODEL_NAME,
        dimensions=len(vector),
        has_vector=bool(lexeme.has_vector),
        embedding=vector,
    )


@app.get("/cnn/model")
def cnn_model(request: Request):
    """Describe the bundled checkpoint, class order, training, and evaluation."""
    return request.app.state.classifier.describe()


@app.post("/classify", response_model=ClassificationResponse)
def classify(
    request: Request,
    file: Annotated[UploadFile, File(description="PNG, JPEG, WebP, or BMP image; at most 5 MiB and 4 million pixels.")],
):
    """Return one of CIFAR-10's ten classes from a multipart image upload."""
    content = file.file.read(MAX_IMAGE_BYTES + 1)
    if len(content) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds the 5 MiB upload limit.")
    if not content:
        raise HTTPException(status_code=422, detail="The uploaded image is empty.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(content)) as image:
                if image.format not in SUPPORTED_IMAGE_FORMATS:
                    raise HTTPException(status_code=415, detail="Use a PNG, JPEG, WebP, or BMP image.")
                if image.width * image.height > MAX_IMAGE_PIXELS:
                    raise HTTPException(status_code=413, detail="Image exceeds the 4 million pixel limit.")
                image.load()
                rgb_image = ImageOps.exif_transpose(image).convert("RGB")
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise HTTPException(status_code=413, detail="Decoded image exceeds the pixel limit.") from exc
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(status_code=422, detail="The upload is not a valid, decodable image.") from exc
    return request.app.state.classifier.predict(rgb_image)
