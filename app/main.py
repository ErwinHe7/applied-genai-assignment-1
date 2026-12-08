"""Serve word vectors, a CIFAR-10 CNN, an MNIST GAN, CIFAR-10 diffusion and energy models, and an RL-post-trained question-answering language model."""

import base64
from contextlib import asynccontextmanager
from io import BytesIO
import secrets
from typing import Annotated, Literal
import warnings

import spacy
import torch
from fastapi import FastAPI, File, HTTPException, Query, Request, Response, UploadFile
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, Field

from app.classifier import ImageClassifier
from app.diffusion import MODEL_ID as DIFFUSION_MODEL_ID, ImageDiffusion
from app.ebm import DEFAULT_STEPS as EBM_DEFAULT_STEPS, MODEL_ID as EBM_MODEL_ID, ImageEBM
from app.gan import MODEL_ID as GAN_MODEL_ID, DigitGAN
from app.llm import MODEL_ID as LLM_MODEL_ID, QuestionAnswerer
from helper_lib.generator import digit_grid, image_grid

MODEL_NAME = "en_core_web_md"
MAX_WORD_LENGTH = 64
MAX_IMAGE_BYTES = 5 * 1024 * 1024
MAX_IMAGE_PIXELS = 4_000_000
SUPPORTED_IMAGE_FORMATS = {"PNG", "JPEG", "WEBP", "BMP"}
MAX_GAN_SAMPLES = 64
MAX_GAN_SEED = 2**32 - 1
MAX_IMAGE_SAMPLES = 64  # Diffusion and energy-model images per request.
MAX_DIFFUSION_STEPS = 100  # Network calls per request; 50 is the default.
MAX_EBM_STEPS = 512  # Langevin steps per request; defaults: 60 continuing chains, 256 from noise.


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
    app.state.diffusion = ImageDiffusion()
    app.state.ebm = ImageEBM()
    app.state.qa = QuestionAnswerer()
    try:
        yield
    finally:
        del app.state.nlp
        del app.state.classifier
        del app.state.gan
        del app.state.diffusion
        del app.state.ebm
        del app.state.qa


app = FastAPI(
    title="Applied Generative AI API",
    description=(
        "Pretrained word embeddings, CIFAR-10 image classification with the assignment CNN, "
        "handwritten digit generation with the assignment GAN, and CIFAR-10 image generation "
        "with the assignment diffusion and energy-based models, and question answering with a small GPT "
        "that was post-trained with reinforcement learning to answer in a fixed format."
    ),
    version="5.0.0",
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


class GeneratedImagesResponse(BaseModel):
    model: str
    seed: int
    num_samples: int
    steps: int
    start: str | None = None
    image_shape: list[int]
    grid_png_base64: str
    images_png_base64: list[str]


class EnergyResponse(BaseModel):
    model: str
    energy: float
    reference_energies: dict[str, float]
    note: str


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
    Query(ge=0, le=MAX_GAN_SEED, description="Optional. The same seed reproduces the same output."),
]


ImageSamples = Annotated[
    int, Query(ge=1, le=MAX_IMAGE_SAMPLES, description="How many 32 x 32 images to generate.")]
DiffusionSteps = Annotated[
    int, Query(ge=10, le=MAX_DIFFUSION_STEPS, description="DDIM denoising steps (network calls).")]
EbmSteps = Annotated[
    int | None,
    Query(ge=10, le=MAX_EBM_STEPS,
          description="Langevin steps of gradient descent on the pixels. Default: 60 for chains, 256 for noise."),
]
EbmStart = Annotated[
    Literal["chains", "noise"],
    Query(description="chains: continue a stored training chain (default). noise: start from uniform noise."),
]
Scale = Annotated[int, Query(ge=1, le=8, description="Enlarge each pixel this many times.")]


def resolve_seed(seed: int | None) -> int:
    """Pick a random seed when none is given, so every response can be reproduced."""
    return secrets.randbelow(MAX_GAN_SEED + 1) if seed is None else seed


def to_png(image: Image.Image) -> bytes:
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def png_base64(image: Image.Image) -> str:
    return base64.b64encode(to_png(image)).decode("ascii")


def rgb_image(image) -> Image.Image:
    """Convert one (3, 32, 32) tensor in [0, 1] to a PIL RGB image."""
    return Image.fromarray(image.mul(255).round().byte().permute(1, 2, 0).numpy(), mode="RGB")


def grid_response(images, seed: int, steps: int, scale: int, header_prefix: str,
                  start: str | None = None) -> Response:
    headers = {f"X-{header_prefix}-Seed": str(seed), f"X-{header_prefix}-Steps": str(steps)}
    if start is not None:
        headers[f"X-{header_prefix}-Start"] = start
    return Response(content=to_png(image_grid(images, scale=scale)), media_type="image/png", headers=headers)


def json_response(model_id: str, images, seed: int, steps: int, start: str | None = None) -> GeneratedImagesResponse:
    return GeneratedImagesResponse(
        model=model_id,
        seed=seed,
        num_samples=images.size(0),
        steps=steps,
        start=start,
        image_shape=list(images.shape[1:]),
        grid_png_base64=png_base64(image_grid(images, scale=4)),
        images_png_base64=[png_base64(rgb_image(image)) for image in images],
    )


def decode_upload(file: UploadFile) -> Image.Image:
    """Read an uploaded image safely and return it as RGB, or raise the right HTTP error."""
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
                return ImageOps.exif_transpose(image).convert("RGB")
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise HTTPException(status_code=413, detail="Decoded image exceeds the pixel limit.") from exc
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(status_code=422, detail="The upload is not a valid, decodable image.") from exc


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
        "diffusion_generator": "/diffusion/generate?num_samples=16&seed=42",
        "diffusion_generator_json": "/diffusion/generate/json?num_samples=4&seed=42",
        "diffusion_metadata": "/diffusion/model",
        "ebm_generator": "/ebm/generate?num_samples=16&seed=42",
        "ebm_generator_from_noise": "/ebm/generate?num_samples=16&seed=42&start=noise",
        "ebm_generator_json": "/ebm/generate/json?num_samples=4&seed=42",
        "ebm_energy": "/ebm/energy",
        "ebm_metadata": "/ebm/model",
        "qa_rl_answer": "POST /llm/answer  {\"question\": \"What is the capital of France?\"}",
        "qa_compare_before_after_rl": "POST /llm/compare",
        "qa_metadata": "/llm/model",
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
    return request.app.state.classifier.predict(decode_upload(file))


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


@app.get("/diffusion/model")
def diffusion_model(request: Request):
    """Describe the diffusion checkpoint, noise schedule, training run, and evaluation."""
    return request.app.state.diffusion.describe()


@app.get(
    "/diffusion/generate",
    response_class=Response,
    responses={200: {"content": {"image/png": {}}, "description": "PNG grid of generated 32 x 32 images."}},
)
def diffusion_generate(
    request: Request,
    num_samples: ImageSamples = 16,
    seed: Seed = None,
    steps: DiffusionSteps = 50,
    scale: Scale = 4,
):
    """Generate CIFAR-10-style images by denoising pure noise; return a PNG grid."""
    seed = resolve_seed(seed)
    images = request.app.state.diffusion.generate(num_samples, seed, steps)
    return grid_response(images, seed, steps, scale, "Diffusion")


@app.get("/diffusion/generate/json", response_model=GeneratedImagesResponse)
def diffusion_generate_json(request: Request, num_samples: ImageSamples = 4, seed: Seed = None,
                            steps: DiffusionSteps = 50):
    """Generate images and return base64 PNGs: one grid plus each 32 x 32 image."""
    seed = resolve_seed(seed)
    images = request.app.state.diffusion.generate(num_samples, seed, steps)
    return json_response(DIFFUSION_MODEL_ID, images, seed, steps)


@app.get("/ebm/model")
def ebm_model(request: Request):
    """Describe the energy-model checkpoint, sampler, training run, and evaluation."""
    return request.app.state.ebm.describe()


@app.get(
    "/ebm/generate",
    response_class=Response,
    responses={200: {"content": {"image/png": {}}, "description": "PNG grid of generated 32 x 32 images."}},
)
def ebm_generate(
    request: Request,
    num_samples: ImageSamples = 16,
    seed: Seed = None,
    steps: EbmSteps = None,
    start: EbmStart = "chains",
    scale: Scale = 4,
):
    """Generate images with Langevin dynamics: gradient descent on the pixels to lower the energy."""
    seed = resolve_seed(seed)
    steps = EBM_DEFAULT_STEPS[start] if steps is None else steps
    images = request.app.state.ebm.generate(num_samples, seed, steps, start)
    return grid_response(images, seed, steps, scale, "EBM", start)


@app.get("/ebm/generate/json", response_model=GeneratedImagesResponse)
def ebm_generate_json(request: Request, num_samples: ImageSamples = 4, seed: Seed = None,
                      steps: EbmSteps = None, start: EbmStart = "chains"):
    """Generate images and return base64 PNGs: one grid plus each 32 x 32 image."""
    seed = resolve_seed(seed)
    steps = EBM_DEFAULT_STEPS[start] if steps is None else steps
    images = request.app.state.ebm.generate(num_samples, seed, steps, start)
    return json_response(EBM_MODEL_ID, images, seed, steps, start)


@app.post("/ebm/energy", response_model=EnergyResponse)
def ebm_energy(
    request: Request,
    file: Annotated[UploadFile, File(description="PNG, JPEG, WebP, or BMP image; at most 5 MiB and 4 million pixels.")],
):
    """Score an uploaded image, resized to 32 x 32. See the note in the response before interpreting it."""
    ebm = request.app.state.ebm
    return EnergyResponse(
        model=EBM_MODEL_ID,
        energy=ebm.energy(decode_upload(file)),
        reference_energies=ebm.metadata["evaluation"]["reference_energies"],
        note=("Compare with the reference averages measured after training. The model gives real CIFAR-10 "
              "images far lower energy than random noise, but a low energy alone does not prove an image "
              "is realistic: Langevin samples started from noise reach grainy textures with even lower energy."),
    )


# ---------------------------------------------------------------------------
# Assignment 5: question answering model post-trained with reinforcement learning
# ---------------------------------------------------------------------------

MAX_QUESTION_CHARS = 300
MAX_ANSWERS = 8


class AnswerRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=MAX_QUESTION_CHARS,
                          examples=["What is the capital of France?"])
    model: Literal["rl", "sft"] = Field("rl", description="rl: after RL post-training (default). sft: before RL.")
    max_new_tokens: int = Field(72, ge=8, le=120, description="Upper limit on generated tokens.")
    temperature: float = Field(0.7, ge=0.05, le=1.5, description="Sampling temperature.")
    top_k: int | None = Field(50, ge=1, le=4096, description="Sample only from the k likeliest tokens.")
    num_answers: int = Field(1, ge=1, le=MAX_ANSWERS, description="Independent answers to sample.")
    seed: int | None = Field(None, ge=0, le=MAX_GAN_SEED, description="The same seed reproduces the same answers.")


class GeneratedAnswer(BaseModel):
    answer: str
    follows_format: bool
    reward: float
    finished: bool
    tokens: int


class AnswerResponse(BaseModel):
    model: str
    variant: str
    question: str
    seed: int
    required_format: dict[str, str]
    answers: list[GeneratedAnswer]
    format_rate: float


class CompareRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=MAX_QUESTION_CHARS,
                          examples=["Give three tips for staying healthy."])
    num_answers: int = Field(3, ge=1, le=MAX_ANSWERS)
    seed: int | None = Field(None, ge=0, le=MAX_GAN_SEED)


def _answer(request: Request, question: str, variant: str, seed: int | None, **kwargs) -> AnswerResponse:
    if not question.strip():
        raise HTTPException(status_code=422, detail="The question is empty.")
    seed = resolve_seed(seed)
    qa = request.app.state.qa
    try:
        answers = qa.answer(question, variant=variant, seed=seed, **kwargs)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    info = qa.info()
    return AnswerResponse(
        model=LLM_MODEL_ID, variant=variant, question=" ".join(question.split()), seed=seed,
        required_format=info["required_format"], answers=answers,
        format_rate=sum(a["follows_format"] for a in answers) / len(answers),
    )


@app.post("/llm/answer", response_model=AnswerResponse)
def llm_answer(request: Request, body: AnswerRequest):
    """Answer a question. By default uses the RL-post-trained model, whose answers start with
    "That is a great question." and end with "Let me know if you have any other questions."."""
    return _answer(request, body.question, body.model, body.seed, max_new_tokens=body.max_new_tokens,
                   temperature=body.temperature, top_k=body.top_k, num_answers=body.num_answers)


@app.get("/llm/answer", response_model=AnswerResponse)
def llm_answer_get(
    request: Request,
    question: Annotated[str, Query(min_length=1, max_length=MAX_QUESTION_CHARS)],
    model: Annotated[Literal["rl", "sft"], Query()] = "rl",
    seed: Seed = None,
):
    """Same as POST /llm/answer with default sampling settings, handy in a browser."""
    return _answer(request, question, model, seed)


@app.post("/llm/compare")
def llm_compare(request: Request, body: CompareRequest):
    """Answer the same question with the model before RL (sft) and after RL (rl), using the same seed."""
    seed = resolve_seed(body.seed)
    before = _answer(request, body.question, "sft", seed, num_answers=body.num_answers)
    after = _answer(request, body.question, "rl", seed, num_answers=body.num_answers)
    return {"question": before.question, "seed": seed, "before_rl": before, "after_rl": after}


@app.get("/llm/model")
def llm_model(request: Request):
    """Architecture, required format, checkpoint hashes, and RL training results."""
    return request.app.state.qa.info()
