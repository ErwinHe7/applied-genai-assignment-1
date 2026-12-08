"""HTTP boundary for the shared neural headline engine."""
import json
from pathlib import Path
import subprocess
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator

ROOT = Path(__file__).resolve().parent
app = FastAPI(title="OwnAlpha", version="1.0.0")

class Headline(BaseModel):
    headline: str = Field(min_length=3, max_length=480)
    variation: int = Field(default=0, ge=0, le=9999)

    @field_validator("headline")
    @classmethod
    def clean(cls, text):
        text = text.strip()
        if len(text) < 3:
            raise ValueError("Enter at least three visible characters")
        return text

@app.get("/")
def studio():
    return FileResponse(ROOT / "OwnAlpha.html")

@app.get("/health")
def health():
    return {"status":"ok", "model":"OwnAlpha CNLM-20"}

@app.get("/api/playbooks")
def playbooks():
    return json.loads((ROOT / "data/playbooks.json").read_text(encoding="utf-8"))

@app.post("/api/analyze")
def analyze(item: Headline):
    try:
        proc = subprocess.run(["node", str(ROOT / "engine/worker.js")],
            input=item.model_dump_json(),capture_output=True,text=True,encoding="utf-8",
            timeout=8,check=True)
        return json.loads(proc.stdout)
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        raise HTTPException(503, "The local inference worker could not complete the request") from exc
