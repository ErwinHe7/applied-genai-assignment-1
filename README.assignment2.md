# Assignment 2: CNN classifier, FastAPI, and worked theory

APANPS5560 - Applied Generative AI

This branch extends the Assignment 1 API with an actual CIFAR-10 classifier trained using the exact CNN in Assignment2.pdf. Trained weights are included, so inference runs immediately after building the container. The existing word embedding endpoint remains available.

[Source code: assignment-2-cnn branch](https://github.com/ErwinHe7/applied-genai-assignment-1/tree/assignment-2-cnn).

## Run with Docker

Extract `Assignment2_Submission.zip`, open a terminal in its `assignment2` folder, and start Docker Engine or Docker Desktop:

```sh
docker compose up --build -d
docker compose ps
curl http://localhost:8000/health
curl -X POST http://localhost:8000/classify -F "file=@examples/cifar10_test_0.png"
```

In PowerShell use `curl.exe`. Open [Swagger documentation](http://localhost:8000/docs) to upload an image interactively. The first build needs internet for pinned packages and the existing spaCy model. Startup and inference need no downloads, retraining, GPU, or CIFAR-10 data files. Both models are bundled in the image, which runs as a non-root user.

Stop with `docker compose down`. If port 8000 is occupied, set `API_PORT=8001` before running Compose (`$env:API_PORT='8001'` in PowerShell), and use port 8001 in URLs.

## API contract

| Request | Response |
| --- | --- |
| `POST /classify` | Multipart field `file`; returns predicted class and scores |
| `GET /cnn/model` | Input shape, class order, parameter count, checkpoint SHA256, and training/validation/test metadata |
| `GET /embedding?word=apple` | Previous API: full 300-dimensional spaCy word embedding |
| `GET /health` | Readiness after both models load; keeps the previous response contract |
| `GET /docs` | Interactive OpenAPI documentation |

Classification fields:

| Field | Meaning |
| --- | --- |
| `class_id` | Integer from 0 through 9 |
| `class_name` | CIFAR-10 class name |
| `confidence` | Softmax probability of the selected class |
| `probabilities` | Scores for all ten classes, summing to approximately 1 |
| `model` | `assignment2-cifar10-cnn` |

Class order: **airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck**. The classifier always selects one of these categories, and its confidence is a softmax score. It is intended for CIFAR-10 style images.

PNG, JPEG, WebP, and BMP are accepted. The server decodes actual image content, applies EXIF orientation, converts grayscale/RGBA to RGB, and resizes to 64x64. Limits are **5 MiB** per file and **4 million decoded pixels**. Empty, corrupt, or missing uploads return **422**; unsupported formats return **415**; oversized images return **413**. Client filenames are never used as filesystem paths.

Python client example (install `requests` in the client environment):

```python
import requests

with open("examples/cifar10_test_0.png", "rb") as image:
    response = requests.post(
        "http://localhost:8000/classify",
        files={"file": ("sample.png", image, "image/png")},
        timeout=30,
    )
response.raise_for_status()
print(response.json()["class_name"])
```

## Exact architecture

`app/cnn.py` accepts `(N,3,64,64)` and returns `(N,10)` logits:

| Layer | Output | Parameters |
| --- | --- | ---: |
| Conv2d(3,16,3,stride=1,padding=1), ReLU | `(N,16,64,64)` | 448 |
| MaxPool2d(2,stride=2) | `(N,16,32,32)` | 0 |
| Conv2d(16,32,3,stride=1,padding=1), ReLU | `(N,32,32,32)` | 4,640 |
| MaxPool2d(2,stride=2) | `(N,32,16,16)` | 0 |
| Flatten from dimension 1 | `(N,8192)` | 0 |
| Linear(8192,100), ReLU | `(N,100)` | 819,300 |
| Linear(100,10) | `(N,10)` | 1,010 |
| **Total** | | **825,398** |

No extra dropout, batch normalization, or output activation changes the specified network. `CrossEntropyLoss` consumes raw logits during training. The API uses `model.eval()` and `torch.inference_mode()`, then softmax and argmax.

## Training and evaluation

CIFAR-10's native 32x32 images are resized to 64x64 using bilinear interpolation. Shared preprocessing in `app/preprocessing.py` converts to RGB, resizes, scales pixels to [0,1], and normalizes using mean `(0.4914,0.4822,0.4465)` and standard deviation `(0.2470,0.2430,0.2610)`.

A seeded split assigns **45,000 training** and **5,000 validation** images from the official training partition. Training uses 20 epochs, batch size 128, AdamW (initial learning rate 0.001; weight decay 0.0001), cosine learning-rate decay, seed 42, and no data augmentation. The checkpoint with highest validation accuracy is selected; lower validation loss breaks ties. The **10,000 official test images** are evaluated after checkpoint selection and never used for gradients or model selection.

`models/training_metrics.json` records every epoch, selected epoch, measured accuracies, split index hashes, versions, per-class accuracy, confusion matrix, and checkpoint hash. `models/cifar10_cnn.pt` contains only the selected model's state dictionary, loaded with `weights_only=True`. The first ten official test images are fixed examples; `examples/labels.json` records true labels and predictions. Selection is by index, without cherry-picking correct predictions.

Measured results: selected epoch **16**, validation accuracy **66.36%** (3,318/5,000), and test accuracy **65.76%** (6,576/10,000). All **38 tests passed locally and inside Docker**. The [successful Linux deployment check](https://github.com/ErwinHe7/applied-genai-assignment-1/actions/runs/38096098124) also passed **15 CNN HTTP checks and 9 embedding HTTP checks**.

## Local checks and reproducibility

Use Python 3.11 or 3.12. Create and activate a virtual environment, then install CPU Torch separately so its wheel index does not affect FastAPI/spaCy dependency resolution:

```sh
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements-torch.txt
python -m pip install -r requirements-dev.txt
python -m pytest -q
python theory/verify.py
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Reproduce training (downloads CIFAR-10 into ignored `data/` and replaces `models/`):

```sh
python scripts/train_cnn.py --epochs 20 --batch-size 128 --workers 0 --threads 4
```

The script uses CUDA if available, otherwise CPU. Use `--output-dir` to preserve the included checkpoint. Deterministic algorithms and seeds improve reproducibility; exact floating-point results may vary by device/version. CPU training takes longer.

Recompute test metrics without retraining:

```sh
python scripts/evaluate_cnn.py --device cpu --output evidence/recomputed_test_metrics.json
```

Check a running deployment:

```sh
python scripts/verify_cnn_http.py --base-url http://localhost:8000
python scripts/verify_http.py --base-url http://localhost:8000
```

Tests cover exact layers/shapes/parameters, loss gradients, preprocessing, real-checkpoint inference compared with an independent forward pass, uploads, error handling, docs, and the previous embedding API. `VALIDATION.md` records completed checks. GitHub Actions builds and checks the Docker deployment on Linux.

## Submission

- `output/Assignment2_Submission.zip`: source, Docker setup, trained weights, examples, evidence, and PDF.
- `output/pdf/Assignment2_Submission.pdf`: all six theory answers with derivations, architecture, measured results, and deployment instructions.
- `theory/solutions.md`: editable worked calculations and precise `model.train()` explanation.
- `theory/verify.py`: standard-library dimension and parameter arithmetic checks.
- `scripts/build_assignment2.py`: rebuild PDF (install ReportLab separately).
- `scripts/package_assignment2.py`: rebuild/check ZIP and checksum.

Previous Assignment 1 materials remain for continuity; `README.assignment1.md` is their original guide. The new archive selects Assignment 2 files. CourseWorks upload remains a manual submission step.

## References

- Provided Assignment2.pdf: exact architecture and questions.
- [CIFAR-10 and Alex Krizhevsky's 2009 report](https://www.cs.toronto.edu/~kriz/cifar.html).
- [Torchvision CIFAR10](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.CIFAR10.html).
- [PyTorch Conv2d](https://docs.pytorch.org/docs/stable/generated/torch.nn.Conv2d.html), [MaxPool2d](https://docs.pytorch.org/docs/stable/generated/torch.nn.MaxPool2d.html), and [evaluation mode versus gradients](https://docs.pytorch.org/docs/stable/notes/autograd.html#evaluation-mode-nn-module-eval).
- [FastAPI uploads](https://fastapi.tiangolo.com/tutorial/request-files/) and [Docker](https://fastapi.tiangolo.com/deployment/docker/).
