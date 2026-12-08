# OwnAlpha · Signal Observatory

A gesture-controlled, five-scene financial research presentation and a small generative model you can run on your own machine. Paste a headline, inspect the retrieved desk note and generate a verification question. Type a presenter or team name to turn the particle field into a signature.

## Run the graded API

From the root of this branch, with Docker Desktop or Docker Engine and Compose running:

```sh
docker compose up --build -d
```

Open **http://localhost:8765/** for the studio, **http://localhost:8765/docs** for Swagger, or **http://localhost:8765/health** for readiness. The first build downloads the base images and pinned Python packages. Headline analysis needs no key, GPU, cloud service or model download. Stop with `docker compose down`.

```sh
curl -s http://localhost:8765/api/playbooks
curl -s -X POST http://localhost:8765/api/analyze -H 'Content-Type: application/json' -d '{"headline":"Board approves a new stock buyback","variation":0}'
python tests/smoke.py http://localhost:8765
```

Windows PowerShell:

```powershell
Invoke-RestMethod http://localhost:8765/api/analyze -Method Post -ContentType application/json -Body '{"headline":"Board approves a new stock buyback","variation":0}'
```

The response includes `status`, `event`, `source`, the retrieved `note`, the generated `question`, the next `document` to inspect and a lexical `similarity` score. Review cases return a fixed clarification question. Similarity measures text overlap and has no probability interpretation. Input accepts 3–480 characters and variation 0–9999. Variation changes a reproducible sampling seed and can yield the same question.

## Present or record

Double-click **OwnAlpha.html** in Chrome or Edge for a standalone version, or use the Docker URL above. Both paths execute the same engine and model weights. In standalone mode inference runs in the browser. At the API URL it runs on FastAPI once the health probe succeeds. Use the full-screen button, then record the tab/window and your microphone in your preferred screen recorder.

1. **Signal.** Move your pointer or hand to orbit the sculpture.
2. **Method.** Explain retrieval and question generation.
3. **Live desk.** Analyze the sample or type a new headline. Generate another question, then try the mixed-event button.
4. **Field test.** Explain the six difficult paraphrases that the system deferred.
5. **Signature.** Type your own name in English or Chinese. This label is stored in the browser where available.

Click **Enable hand tracking**, grant camera access and keep one hand in view. Move your palm to orbit, pinch to contract and separate the fingers to expand. Swipe an open palm left to advance, right to go back. Arrow keys and the chapter menu work throughout. Camera frames stay in the tab. First camera startup needs internet access to load MediaPipe 0.10.14 and Google's hand model from the URLs in `studio/app.js`. Use localhost or HTTPS if file-mode camera access is restricted.

## How it works

- `data/playbooks.json` contains six original teaching notes, 30 reference headlines and 54 authored research questions. All examples are synthetic.
- `engine/core.js` scores document-level TF-IDF cosine similarity, gates weak or conflicting evidence and decodes a question with the trained conditional neural language model.
- `train.py` fits a two-token-history, event-conditioned, 20-hidden-unit model using cross-entropy and Adam. We ship 6,281 learned parameters in `data/model.json`. Family and question-opening constraints prevent invalid word transitions.
- `engine/worker.js` invokes the very same engine FastAPI calls. Each request starts an isolated Node process. This favors simplicity over high throughput.
- `studio/` holds the interface, particle projection and camera controller. `build_studio.py` embeds the assets, inference code and weights into the standalone presentation.
- `data/evaluation.json` has 30 labeled challenge cases. `evaluation-results.json` preserves every result. `node evaluate.js` reproduces the measurements.
- `tests/smoke.py` verifies HTTP inputs, outputs, review behavior and the UI. The GitHub Actions workflow rebuilds the container and exercises the API.
- For retraining, use Python 3.11+ with NumPy and Node 22. Run `python train.py`, `python build_studio.py`, then `node evaluate.js`. Retraining across BLAS/platforms may cause floating-point differences.

## Scope and credits

OwnAlpha teaches source verification. It does not verify a headline, ingest current market data or forecast returns. Evaluation uses author-written cases from the same six topic families. Full methodology, results and limitations appear in the final report.

Hand tracking uses Google's [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker/web_js). The API follows the [FastAPI container deployment guide](https://fastapi.tiangolo.com/deployment/docker/). All training examples and the 3D particle choreography were created for this project.

