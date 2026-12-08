# Assignment 4 verification

Verified on November 17, 2026, with the final trained checkpoints.

| Check | Actual result |
| --- | --- |
| Local pytest suite with the real trained models (Assignments 1-4) | 121 passed, 0 failed (Python 3.11, torch 2.6.0 on CPU) |
| Diffusion and energy-model endpoints over HTTP (local uvicorn server) | All 30 checks passed; slowest request 4.5 s |
| Earlier endpoints over HTTP on the same server | GAN 14, CNN 15, and embedding 9 checks passed |
| Theory answers checked with real PyTorch code | All 20 checks passed for Questions 1-9 |
| CIFAR-10 archive | From a GitHub release mirror (hse-aml/intro-to-dl v0.2); MD5 c58f30108f718f92721af3b95e74349a, matching torchvision's official value |
| Docker build and container tests | Not run here (no Docker daemon); runs in GitHub Actions after the branch is pushed |

Checkpoint SHA256:

- Diffusion (EMA weights): `daf0a376888236e185ff307735323f1a2c2756ecf0736dede7a30399840a87d1`
- Energy model: `c4c32cfeb5f3b176fd155ee213fd9dfb074bbb470ae5cc8138825fba1afe9dd0`
- Energy-model chain bank: `7794957590437bc1a7011c4d556c1058a33f6859266efffdcc117a6dc39f0612`

Evidence files: `evidence/assignment4_tests.txt`, `evidence/assignment4_theory_verification.txt`, `evidence/assignment4_http_verification.json`, `evidence/assignment4_gan_http_verification.json`, `evidence/assignment4_cnn_http_verification.json`, and `evidence/assignment4_local_verification.json`.

The development environment had no Docker daemon and could not reach the PyTorch CPU wheel index, so the Docker image was not built here. `.github/workflows/assignment4.yml` builds the image on Ubuntu, starts it, runs every HTTP verifier and the full test suite inside the container, and checks the theory answers. It runs when this branch is pushed to GitHub. Training used the PyTorch 2.6.0 build from PyPI on CPU; the Docker image uses the 2.6.0+cpu build. The checkpoints hold only weights, so they load in both.

Instructor-machine testing and the CourseWorks submission are not claimed here.
