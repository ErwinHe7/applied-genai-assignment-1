# Assignment 3 verification

Verified on November 4, 2026. The checkpoint is epoch 18 of a 20-epoch MNIST training run, chosen by lowest Frechet distance to training digits among saved snapshots.

| Check | Actual result |
| --- | --- |
| Local pytest suite with the real models (Assignment 1, 2, and 3 tests) | 79 passed, 0 failed, 0 skipped |
| Fresh Ubuntu CPU Docker build, startup, and health | Passed in GitHub Actions |
| Full pytest suite inside the Docker image | 79 passed |
| GAN API over HTTP in the container | All 14 checks passed |
| CNN API over HTTP in the container | All 15 checks passed |
| Embedding API over HTTP in the container | All 9 checks passed |
| Theory answers checked with real PyTorch layers | Passed for Questions 1-7 |
| Container dependency compatibility | pip check passed |
| Runtime | Non-root user; CPU-only Torch |
| MNIST files | MD5 checksums matched the values torchvision uses |

Checkpoint SHA256: `b1c4764d5908180f424bdab21a3b252786dbaa409ff933599e7eb0def705036c`.

Docker was not available in the environment used for development, so the image was built and run in GitHub Actions on Ubuntu. [Run 41967892277](https://github.com/ErwinHe7/applied-genai-assignment-1/actions/runs/41967892277) tested commit `509ddb7cf07f03bc407d22c0eb88f86872551e74`. `evidence/assignment3_ci_verification.json` records each step's result from the GitHub API.

Training ran with torch 2.6.0+cu124 on CPU, using the PyTorch 2.6.0 build from PyPI. The Docker image uses the 2.6.0+cpu build for inference. The checkpoint holds only weights, so it loads in both.

Instructor-machine testing and the CourseWorks submission are not claimed here.
