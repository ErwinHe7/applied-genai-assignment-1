"""Serve word vectors, a CIFAR-10 CNN, and a GAN that generates MNIST digits."""

import base64
from contextlib import asynccontextmanager
from io import BytesIO
import secrets
from typing import Annotated
import warnings

import spacy
import torch
from fastapi import FastAPI, File, HTTPException, Query, Request, Response, UploadFile
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel

from app.classifier import ImageClassifier
from app.gan import MODEL_ID as GAN_MODEL_ID, DigitGAN
from helper_lib.generator import digit_grid

MODEL_NAME = "en_core_web_md"
MAX_WORD_LENGTH = 64
MAX_IMAGE_BYTES = 5 * 1024 * 1024
MAX_IMAGE_PIXELS = 4_000_000
SUPPORTED_IMAGE_FORMATS = {"PNG", "JPEG", "WEBP", "BMP"}
MAX_GAN_SAMPLES = 64
MAX_GAN_SEED = 2**32 - 1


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
    app.state.gan = DigitGAN()
    try:
        yield
    finally:
        del app.state.nlp
        del app.state.classifier
        del app.state.gan


app = FastAPI(
    title="Applied Generative AI API",
    description=(
        "Pretrained word embeddings, CIFAR-10 image classification with the assignment CNN, "
        "and handwritten digit generation with the assignment GAN."
    ),
    version="3.0.0",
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


class GeneratedDigitsResponse(BaseModel):
    model: str
    seed: int
    num_samples: int
    image_shape: list[int]
    grid_png_base64: str
    digits_png_base64: list[str]


NumSamples = Annotated[int, Query(ge=1, le=MAX_GAN_SAMPLES, description="How many digits to generate.")]
Seed = Annotated[
    int | None,
    Query(ge=0, le=MAX_GAN_SEED, description="Optional. The same seed reproduces the same digits."),
]


def resolve_seed(seed: int | None) -> int:
    """Pick a random seed when none is given, so every response can be reproduced."""
    return secrets.randbelow(MAX_GAN_SEED + 1) if seed is None else seed


def to_png(image: Image.Image) -> bytes:
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


@app.get("/")
def index():
    return {
        "message": "Applied Generative AI API",
        "documentation": "/docs",
        "example": "/embedding?word=apple",
        "image_classifier": "/classify",
        "cnn_metadata": "/cnn/model",
        "digit_generator": "/gan/generate?num_samples=16&seed=42",
        "digit_generator_json": "/gan/generate/json?num_samples=4&seed=42",
        "gan_metadata": "/gan/model",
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


@app.get("/gan/model")
def gan_model(request: Request):
    """Describe the bundled GAN checkpoint, training run, and evaluation."""
    return request.app.state.gan.describe()


@app.get(
    "/gan/generate",
    response_class=Response,
    responses={200: {"content": {"image/png": {}}, "description": "PNG grid of generated digits."}},
)
def gan_generate(
    request: Request,
    num_samples: NumSamples = 16,
    seed: Seed = None,
    scale: Annotated[int, Query(ge=1, le=8, description="Enlarge each pixel this many times.")] = 4,
):
    """Generate MNIST-style digits from random noise and return them as a PNG grid."""
    seed = resolve_seed(seed)
    images = request.app.state.gan.generate(num_samples, seed)
    return Response(
        content=to_png(digit_grid(images, scale=scale)),
        media_type="image/png",
        headers={"X-GAN-Seed": str(seed)},
    )


@app.get("/gan/generate/json", response_model=GeneratedDigitsResponse)
def gan_generate_json(request: Request, num_samples: NumSamples = 4, seed: Seed = None):
    """Generate digits and return base64 PNGs: one grid plus each 28 x 28 digit."""
    seed = resolve_seed(seed)
    images = request.app.state.gan.generate(num_samples, seed)
    encode = lambda image: base64.b64encode(to_png(image)).decode("ascii")
    return GeneratedDigitsResponse(
        model=GAN_MODEL_ID,
        seed=seed,
        num_samples=num_samples,
        image_shape=list(images.shape[1:]),
        grid_png_base64=encode(digit_grid(images, scale=4)),
        digits_png_base64=[
            encode(Image.fromarray(image[0].mul(255).round().byte().numpy(), mode="L"))
            for image in images
        ],
    )
