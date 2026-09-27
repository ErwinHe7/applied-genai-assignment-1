# Verification record

Verified on September 27, 2026 using Docker Desktop's Linux engine 27.4.0 on Windows. The image uses Python 3.11.

| Check | Result |
| --- | --- |
| `docker compose build` | Passed, including spaCy model installation |
| `docker compose up -d --wait --wait-timeout 90` | Container healthy |
| Actual-model integration tests | 15 passed in 6.49 seconds |
| `python scripts/verify_http.py` | 9 live HTTP checks passed |
| `docker compose exec -T api python -m pip check` | No broken requirements |
| Runtime user | Non-root, UID 999 (`appuser`) |
| `python probability/verify.py` | All six questions verified |
| Submission PDF | Rendered and visually checked; three pages |

The 15 tests ran in a disposable container based on the same application image. The source folder was mounted read-only, and pytest/httpx were installed in a temporary virtual environment with access to the image's application dependencies. The tests compare all 300 components for three words with an independently loaded normal spaCy pipeline, and cover input normalization, validation, unknown words, health, and documentation.

Two dependency deprecation warnings were emitted by spaCy/Click and Starlette/AnyIO. They did not affect the tests or deployed API responses.

`evidence/embedding_apple.json` contains the complete response from the running Docker server. `evidence/http_verification.json` records the live requests, expected and observed status codes, and UTC timestamp. `evidence/requirements-resolved.txt` records the versions installed in the tested image.

To repeat the API tests after installing the development dependencies, run `python -m pytest -q`. To check an already running Docker deployment, run `python scripts/verify_http.py`.

The checked deployment is local. This record does not claim a Canvas upload or independent testing on the instructor's computer.
