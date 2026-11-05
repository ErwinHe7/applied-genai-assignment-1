# Assignment 3: GAN digit generator, FastAPI, and theory

APANPS5560 - Applied Generative AI

This branch extends the Assignment 2 API with a GAN that generates handwritten digits. The GAN uses the exact architecture in Assignment3.pdf and was trained on MNIST. Trained weights are included, so generation works as soon as the container starts. The word embedding and CIFAR-10 endpoints still work.

[Source code: assignment-3-gan branch](https://github.com/ErwinHe7/applied-genai-assignment-1/tree/assignment-3-gan).

## Run with Docker

Extract `Assignment3_Submission.zip` and open a terminal in its `assignment3` folder, or clone the branch:

```sh
git clone --branch assignment-3-gan https://github.com/ErwinHe7/applied-genai-assignment-1.git
cd applied-genai-assignment-1
```

Start Docker Engine or Docker Desktop, then run:

```sh
docker compose up --build -d
docker compose ps
curl http://localhost:8000/health
curl "http://localhost:8000/gan/generate?num_samples=16&seed=42" --output digits.png
curl "http://localhost:8000/gan/generate/json?num_samples=4&seed=42"
curl http://localhost:8000/gan/model
```

In PowerShell use `curl.exe`. You can also open <http://localhost:8000/gan/generate?num_samples=16&seed=42> in a browser to see the digits, or use the [Swagger documentation](http://localhost:8000/docs).

The first build needs internet for pinned packages and the spaCy model. Startup and generation need no downloads, retraining, GPU, or MNIST files. All models are bundled in the image, which runs as a non-root user.

Stop with `docker compose down`. If port 8000 is occupied, set `API_PORT=8001` before running Compose (`$env:API_PORT='8001'` in PowerShell), and use port 8001 in URLs.

## API contract

| Request | Response |
| --- | --- |
| `GET /gan/generate` | PNG grid of generated digits |
| `GET /gan/generate/json` | JSON with the seed, a base64 grid PNG, and a base64 28 x 28 PNG for each digit |
| `GET /gan/model` | Architecture sizes, checkpoint SHA256, training history, and evaluation |
| `POST /classify` | Assignment 2: CIFAR-10 class of an uploaded image |
| `GET /cnn/model` | Assignment 2: CNN metadata |
| `GET /embedding?word=apple` | Assignment 1: 300-dimensional spaCy word embedding |
| `GET /health` | Readiness after all models load |
| `GET /docs` | Interactive OpenAPI documentation |

Query parameters for the GAN endpoints:

| Parameter | Meaning |
| --- | --- |
| `num_samples` | Digits to generate, from 1 to 64. The default is 16 for the PNG and 4 for JSON. |
| `seed` | Optional integer from 0 to 4,294,967,295. The same seed repeats the same digits. |
| `scale` | PNG only. Enlarges each pixel 1 to 8 times. The default is 4. |

Without a `seed`, the API picks one and reports it in the `X-GAN-Seed` header or the JSON `seed` field. Invalid values return HTTP **422**.

## Architecture

`helper_lib/model.py` matches the assignment specification. `N` is the batch size.

Generator (765,761 parameters):

| Layer | Output | Parameters |
| --- | --- | ---: |
| Input noise | `(N,100)` | 0 |
| Linear to 7 x 7 x 128, reshape | `(N,128,7,7)` | 633,472 |
| ConvTranspose2d(128,64,4,stride=2,padding=1) | `(N,64,14,14)` | 131,136 |
| BatchNorm2d(64), ReLU | `(N,64,14,14)` | 128 |
| ConvTranspose2d(64,1,4,stride=2,padding=1) | `(N,1,28,28)` | 1,025 |
| Tanh | `(N,1,28,28)` | 0 |

Discriminator (138,817 parameters):

| Layer | Output | Parameters |
| --- | --- | ---: |
| Input image | `(N,1,28,28)` | 0 |
| Conv2d(1,64,4,stride=2,padding=1) | `(N,64,14,14)` | 1,088 |
| LeakyReLU(0.2) | `(N,64,14,14)` | 0 |
| Conv2d(64,128,4,stride=2,padding=1) | `(N,128,7,7)` | 131,200 |
| BatchNorm2d(128), LeakyReLU(0.2) | `(N,128,7,7)` | 256 |
| Flatten, Linear to one output | `(N,1)` | 6,273 |

The final Linear layer outputs one logit, and `sigmoid(logit)` is the real/fake probability (`Discriminator.probability`). Training uses `BCEWithLogitsLoss`, which applies that sigmoid inside the loss for numerical stability.

## Code layout

The Module 6 class activity asks for GAN code in the helper library, so `helper_lib` follows that structure:

| File | Contents |
| --- | --- |
| `helper_lib/data_loader.py` | `get_data_loader`: MNIST with pixels scaled to [-1, 1] |
| `helper_lib/model.py` | `Generator`, `Discriminator`, `GAN`, `get_model("GAN")` |
| `helper_lib/trainer.py` | `train_gan`: the adversarial training loop |
| `helper_lib/generator.py` | `generate_samples`, plus the sampling and grid code the API uses |
| `helper_lib/utils.py` | Saving, loading, and checkpoint hashing |
| `app/gan.py` | Loads the checkpoint once and verifies its hash |
| `app/main.py` | FastAPI routes |

## Training and evaluation

Training used the 60,000 MNIST training images for 20 epochs on CPU, with batch size 128, seed 5560, and Adam for each network (learning rate 0.0002, betas 0.5 and 0.999). Each step updates the discriminator once and then the generator once, using binary cross-entropy. Weights start from the DCGAN normal(0, 0.02) initialization. Training took 28 minutes.

The MNIST files were downloaded from a GitHub mirror because the training environment could not reach the usual host. Their MD5 checksums matched the values torchvision uses for official MNIST. `get_data_loader` downloads MNIST normally through torchvision.

A GAN has no accuracy score, so `scripts/evaluate_gan.py` trains a separate MNIST classifier (98.55% test accuracy) and uses its features to measure the output:

| Measure, on 10,000 generated digits | Result |
| --- | --- |
| Selected checkpoint (lowest Frechet distance to training digits among saved snapshots) | Epoch 18 |
| Frechet distance to the MNIST test set | 82.3 |
| Same distance between real training and real test digits, as a floor | 1.5 |
| Generated digits per predicted class | All ten classes appear, unevenly: 235 (digit 2) to 1,711 (digit 0), against about 1,000 each in real MNIST |
| Mean classifier confidence | 87.2% |
| Share above 90% confidence | 62.7% |
| D(x) and D(G(z)) at the selected epoch | 0.85 and 0.14 |

These distances use this project's classifier features, not the Inception network, so they cannot be compared with FID scores published elsewhere. The digits are readable, but some are malformed, and the model favors some classes over others. Longer training or a conditional GAN could improve that balance.

`models/gan_training_metrics.json` records the settings, every epoch's losses, snapshot scores, and evaluation. `models/mnist_gan.pt` holds both networks' weights and loads with `weights_only=True`.

![Generated digits](examples/gan_samples_seed42.png)

## Local checks and reproducibility

Use Python 3.11 or 3.12. Install CPU Torch separately so its wheel index does not affect FastAPI/spaCy dependency resolution:

```sh
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements-torch.txt
python -m pip install -r requirements-dev.txt
python -m pytest -q
python theory/verify_assignment3.py
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Reproduce training and checkpoint selection. MNIST downloads into the ignored `data/` folder, and evaluation replaces the GAN files in `models/`:

```sh
python -m scripts.train_gan --epochs 20 --snapshot-every 2
python -m scripts.evaluate_gan
```

Check a running deployment:

```sh
python scripts/verify_gan_http.py --base-url http://localhost:8000
```

## Theory

`theory/assignment3_solutions.md` has the worked answers to Questions 1-7, and `theory/verify_assignment3.py` checks them with real PyTorch layers. The same answers are in `output/pdf/Assignment3_Submission.pdf`.

## AI use

As the syllabus requires, this acknowledges generative AI use: this assignment was prepared with Claude (Anthropic; model Claude Opus 5.5), which wrote the code, ran the training and tests, and drafted the written answers.

## Earlier assignments

`README.assignment1.md`, `README.assignment2.md`, and their `VALIDATION` files describe the earlier work.

## References

- [PyTorch ConvTranspose2d](https://pytorch.org/docs/stable/generated/torch.nn.ConvTranspose2d.html)
- [Goodfellow et al. (2014), Generative adversarial nets](https://arxiv.org/abs/1406.2661)
- [Radford et al. (2016), DCGAN](https://arxiv.org/abs/1511.06434)
- [FastAPI documentation](https://fastapi.tiangolo.com/)
