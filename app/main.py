"""Serve real, pretrained spaCy word vectors through FastAPI."""

from contextlib import asynccontextmanager
from typing import Annotated

import spacy
from fastapi import FastAPI, HTTPException, Query, Request
from pydantic import BaseModel

MODEL_NAME = "en_core_web_md"
MAX_WORD_LENGTH = 64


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
    yield
    del app.state.nlp


app = FastAPI(
    title="Word Embedding API",
    description="Return a pretrained 300-dimensional spaCy vector for one English word.",
    version="1.0.0",
    lifespan=lifespan,
)


class EmbeddingResponse(BaseModel):
    word: str
    model: str
    dimensions: int
    has_vector: bool
    embedding: list[float]


@app.get("/")
def index():
    return {
        "message": "Word Embedding API",
        "documentation": "/docs",
        "example": "/embedding?word=apple",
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
