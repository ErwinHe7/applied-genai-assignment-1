# Assignment 2 verification

Verified on October 10, 2026. The exact CNN completed 20 epochs on 45,000 training images. Validation selected epoch 16: 3,318/5,000 correct (66.36%). Final untouched test evaluation: 6,576/10,000 correct (65.76%). No test images were used to select the checkpoint.

| Check | Actual result |
| --- | --- |
| Full local pytest suite with real spaCy and CNN models | 38 passed, 0 failed, 0 skipped |
| Exact network layers, shapes, parameter count | Passed; 825,398 parameters |
| CrossEntropy gradients in eval mode for this network | Finite, nonzero Conv1 and output-layer gradients |
| API inference compared with independent checkpoint forward pass | Passed |
| Original word embedding endpoint regression | All 15 prior tests passed |
| Image modes/formats, corrupt uploads, missing/oversized input | Passed |
| CNN theory arithmetic | All dimension and parameter assertions passed |
| Local dependency compatibility | uv pip check passed |
| Fresh Ubuntu CPU Docker build, startup, and health | Passed in GitHub Actions |
| Full pytest suite inside the Docker image | 38 passed, 0 failed, 0 skipped; 4.88 seconds |
| Real CNN API over HTTP | All 15 checks passed |
| Original embedding API over HTTP | All 9 checks passed |
| Container dependency compatibility | pip check passed |
| Inference runtime | Non-root UID 999; torch 2.6.0+cpu; no CUDA build |
| Local Docker Desktop | Host engine startup failed; Linux CI provides the separate deployment gate |

Checkpoint SHA256: `84917406361f34ae2dcc3ee6dd4fd41f0202f7c65cbd1c56a05a5976e213a6ec`.

The local pytest suite completed in 45.19 seconds. Two third-party deprecation warnings from spaCy/Click and Starlette/AnyIO did not affect checks. `evidence/assignment2_tests.xml` and `assignment2_tests.txt` preserve the actual results. Complete training history, class accuracy, confusion matrix, split hashes, and versions are in `models/training_metrics.json`.

The Docker image includes the weights and matching metadata, runs as a non-root user, and installs CPU Torch. Its startup loads both models without downloading training data or retraining. The CI workflow built that image, started the API, queried both APIs over HTTP, tested actual models in a disposable container, and checked dependencies and runtime user. The ten-class prediction for the fixed first CIFAR-10 test image was cat, with confidence 0.9957894683.

[GitHub Actions run 38096098124](https://github.com/ErwinHe7/applied-genai-assignment-1/actions/runs/38096098124) completed successfully for commit `1db738c1c8beecd2bd2ca14cfbad778848c873d9`. `evidence/assignment2_ci_verification.json` records the actual completed steps, counts, artifact digest, and runtime. Build logs, container tests, HTTP results, resolved dependencies, and health diagnostics are included in `evidence/`.

`evidence/assignment2_tested_source.json` records SHA256 hashes of the 36 files tested in CI, including the trained checkpoint. The final submission adds documentation and evidence to that tested implementation. Packaging normalizes text line endings to LF and checks every included tested file against this manifest; the code and model in the ZIP therefore match the successful Linux run.

Reproduce using commands in README.md. CourseWorks submission and testing on the instructor's own computer are not claimed.
