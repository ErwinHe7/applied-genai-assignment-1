"""Query a running deployment's diffusion and energy-model endpoints over real HTTP."""

import argparse
import base64
import io
import json
from datetime import datetime, timezone
from pathlib import Path
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import uuid

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--output", default=str(ROOT / "evidence/assignment4_http_verification.json"))
    args = parser.parse_args()
    checks = []

    def request(path, expected_status, description, body=None, content_type=None):
        url = args.base_url.rstrip("/") + path
        req = Request(url, data=body, headers={"Content-Type": content_type} if content_type else {})
        started = time.time()
        try:
            with urlopen(req, timeout=180) as response:
                status, raw, headers = response.status, response.read(), response.headers
        except HTTPError as error:
            status, raw, headers = error.code, error.read(), error.headers
        assert status == expected_status, (description, status, raw[:300])
        checks.append({"description": description, "path": path, "expected_status": expected_status,
                       "actual_status": status, "seconds": round(time.time() - started, 2)})
        return raw, headers

    def upload(path, filename, content, expected_status, description):
        boundary = uuid.uuid4().hex
        body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{filename}\"\r\n"
                f"Content-Type: image/png\r\n\r\n").encode() + content + f"\r\n--{boundary}--\r\n".encode()
        return request(path, expected_status, description, body, f"multipart/form-data; boundary={boundary}")

    for name, prefix, steps in [("diffusion", "Diffusion", 50), ("ebm", "EBM", 60)]:
        raw, headers = request(f"/{name}/generate?num_samples=16&seed=42", 200, f"{name}: PNG grid of 16 images (defaults)")
        assert headers["Content-Type"] == "image/png" and headers[f"X-{prefix}-Seed"] == "42"
        assert headers[f"X-{prefix}-Steps"] == str(steps)
        image = Image.open(io.BytesIO(raw))
        assert image.format == "PNG" and image.mode == "RGB" and image.size == (552, 552)
        repeat, _ = request(f"/{name}/generate?num_samples=16&seed=42", 200, f"{name}: same seed repeats the PNG")
        assert repeat == raw
        other, _ = request(f"/{name}/generate?num_samples=16&seed=43", 200, f"{name}: different seed changes the PNG")
        assert other != raw
        _, headers = request(f"/{name}/generate?num_samples=1&steps=10", 200, f"{name}: default request reports its seed")
        assert headers[f"X-{prefix}-Seed"].isdigit()
        raw, _ = request(f"/{name}/generate/json?num_samples=3&seed=42&steps=20", 200, f"{name}: JSON with three images")
        data = json.loads(raw)
        assert data["seed"] == 42 and data["steps"] == 20 and data["image_shape"] == [3, 32, 32]
        assert len(data["images_png_base64"]) == 3
        assert Image.open(io.BytesIO(base64.b64decode(data["images_png_base64"][0]))).size == (32, 32)
        raw, _ = request(f"/{name}/model", 200, f"{name}: model metadata")
        data = json.loads(raw)
        assert data["parameters"] == data["training"]["config"]["parameters"]
        assert data["checkpoint_sha256"] == data["training"]["checkpoint_sha256"]
        for query, description in [("num_samples=0", "rejects zero samples"),
                                   ("num_samples=65", "rejects too many samples"),
                                   ("steps=5", "rejects too few steps"),
                                   ("seed=-1", "rejects a negative seed"),
                                   ("scale=9", "rejects an oversized scale")]:
            request(f"/{name}/generate?{query}", 422, f"{name}: {description}")

    raw, headers = request("/ebm/generate?num_samples=4&seed=42&start=noise", 200,
                           "ebm: sampling from uniform noise (256 steps by default)")
    assert headers["X-EBM-Start"] == "noise" and headers["X-EBM-Steps"] == "256"
    _, headers = request("/ebm/generate?num_samples=4&seed=42", 200, "ebm: default continues stored chains")
    assert headers["X-EBM-Start"] == "chains"
    request("/ebm/generate?start=image", 422, "ebm: rejects an unknown start")

    example = (ROOT / "examples/cifar10_test_0.png").read_bytes()
    raw, _ = upload("/ebm/energy", "cifar10_test_0.png", example, 200, "ebm: energy of a CIFAR-10 test image")
    data = json.loads(raw)
    assert isinstance(data["energy"], float) and "cifar10_test_mean" in data["reference_energies"]
    upload("/ebm/energy", "bad.png", b"not an image", 422, "ebm: rejects an undecodable upload")

    raw, _ = request("/health", 200, "Original health endpoint")
    assert json.loads(raw)["status"] == "ok"
    raw, _ = request("/openapi.json", 200, "OpenAPI schema lists the new routes")
    paths = json.loads(raw)["paths"]
    assert all(path in paths for path in ["/diffusion/generate", "/ebm/generate", "/ebm/energy"])
    request("/docs", 200, "Interactive documentation")

    result = {"checked_at_utc": datetime.now(timezone.utc).isoformat(), "base_url": args.base_url,
              "passed": len(checks), "checks": checks}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"{len(checks)} diffusion and energy-model HTTP checks passed")


if __name__ == "__main__":
    main()
