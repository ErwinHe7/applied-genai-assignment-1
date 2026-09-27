# Assignment 1: Word Embedding API and Probability

APANPS5560 — Applied Generative AI

GitHub: [ErwinHe7/applied-genai-assignment-1](https://github.com/ErwinHe7/applied-genai-assignment-1). This repository is private; grant the instructor collaborator access if they need to inspect the GitHub commit. The submission ZIP includes all source files for running and grading the API.

This project implements a FastAPI endpoint that returns a real pretrained word embedding from spaCy. It also includes worked solutions to all six probability questions in `Assignment1-1.pdf`.

Verification: the Docker image built and ran successfully, 15 integration tests passed using the actual model, and 9 HTTP checks passed against the running container. See [VALIDATION.md](VALIDATION.md) for evidence and reproduction details.

## Run with Docker

Install and start Docker Desktop (or Docker Engine with Compose). From this project folder, run:

```sh
docker compose up --build -d
docker compose ps
```

The first build downloads Python packages and spaCy's medium English model, so it requires internet access and may take several minutes. The model is included in the image; subsequent container startup does not download it. The server listens on port **8000** and runs as a non-root user. The container's health check queries `/health`.

Open [interactive API documentation](http://localhost:8000/docs), or query:

```sh
curl "http://localhost:8000/health"
curl "http://localhost:8000/embedding?word=apple"
```

In Windows PowerShell, use `curl.exe` for these curl commands or:

```powershell
$result = Invoke-RestMethod 'http://localhost:8000/embedding?word=apple'
$result.word
$result.dimensions
$result.embedding
```

Stop the container with:

```sh
docker compose down
```

If port 8000 is occupied, change only the host side of the Compose port mapping to `"8001:8000"` and use `http://localhost:8001`.

## API contract

| Request | Result |
| --- | --- |
| `GET /` | Documentation link and example request |
| `GET /health` | Model readiness, model name, and vector dimensions |
| `GET /embedding?word=apple` | Full 300-dimensional embedding and metadata |
| `GET /docs` | Interactive Swagger documentation |

Successful `/embedding` responses contain:

| Field | Meaning |
| --- | --- |
| `word` | Query word after trimming surrounding whitespace and converting to lowercase |
| `model` | `en_core_web_md` |
| `dimensions` | `300` |
| `has_vector` | `true` |
| `embedding` | All 300 floating-point vector components, in model order |

`word` is required and must contain at most 64 characters before trimming. After trimming, it must be one nonempty word containing letters only. Spaces within a word, digits, and punctuation are rejected with HTTP **422**. Alphabetic words absent from the model's vector vocabulary return HTTP **404**, with an explanatory `detail` field. For example:

```sh
curl -i "http://localhost:8000/embedding?word=two%20words"
curl -i "http://localhost:8000/embedding?word=zzzxqvnonexistentwordqzxzz"
```

## How the implementation works

`app/main.py` loads `en_core_web_md` once during FastAPI's startup lifespan. Unneeded tagging, parsing, entity recognition, and related pipeline components are excluded because this endpoint only needs static word vectors. A request retrieves the normalized word's spaCy lexeme, checks `has_vector`, and converts its vector to a JSON list.

These are pretrained static word embeddings, not generated text or contextual sentence embeddings. The pinned medium English model supplies 300-dimensional vectors; the small English model is unsuitable for this implementation because it does not ship the same pretrained word-vector table. See [spaCy's word-vector documentation](https://spacy.io/usage/linguistic-features#vectors-similarity).

The code uses FastAPI 0.115.12, Uvicorn 0.34.2, spaCy 3.8.7, and `en_core_web_md` 3.8.0. Exact application/model versions are recorded in `requirements.txt`. Docker uses Python 3.11.

## Run locally and test

Use Python **3.11 or 3.12**. Create an isolated environment and install the application and test dependencies:

Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

macOS / Linux:

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest -q
.venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

The tests use the actual installed spaCy model. They compare the API's full vectors for several words against an independently loaded spaCy pipeline and check normalization, invalid input, missing parameters, out-of-vocabulary words, health, and API documentation. FastAPI startup is exercised through the `TestClient` context manager.

## Probability solutions and submission

- `probability/solutions.md`: editable, fully worked solutions for Questions 1–6.
- `probability/verify.py`: reproducible calculations using the Python standard library.
- `output/pdf/Assignment1_Submission.pdf`: formatted submission containing the worked solutions and API instructions.
- `scripts/build_submission.py`: rebuilds the PDF using ReportLab and Times New Roman font files.
- `scripts/verify_http.py`: checks a running deployment and saves the actual response and HTTP verification results in `evidence/`.
- `scripts/package_submission.py`: creates `output/Assignment1_Submission.zip` containing source code, worked solutions, the PDF, and verification evidence.

For the assignment upload, use `output/Assignment1_Submission.zip`; the PDF is also available separately for direct reading. Review the solutions and code before submitting.

Verify the probability calculations with:

```sh
python probability/verify.py
```

To rebuild the PDF separately from the API environment, install `reportlab` and run:

```sh
python scripts/build_submission.py
```

The PDF script defaults to `C:/Windows/Fonts`. On another operating system, pass `--font-dir` pointing to a directory containing `times.ttf`, `timesbd.ttf`, `timesi.ttf`, and `timesbi.ttf`. PDF-generation tools are not required to run the API or its Docker image.

## Project files

```text
app/main.py                 FastAPI application and vector endpoint
tests/test_api.py           API integration tests with the actual model
requirements.txt           Pinned application/model dependencies
requirements-dev.txt       Additional test dependencies
Dockerfile                 Container build and health check
compose.yaml               One-command local deployment
probability/               Worked solutions and verification script
scripts/build_submission.py PDF generator
output/pdf/                Submission PDF
```

Reference: [FastAPI deployment with Docker](https://fastapi.tiangolo.com/deployment/docker/).
