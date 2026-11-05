"""Query a running deployment's GAN endpoints over real HTTP and save the results."""

import argparse
import base64
import io
import json
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--output", default=str(ROOT / "evidence/assignment3_http_verification.json"))
    args = parser.parse_args()
    checks = []

    def request(path, expected_status, description):
        try:
            with urlopen(args.base_url.rstrip("/") + path, timeout=60) as response:
                status, raw, headers = response.status, response.read(), response.headers
        except HTTPError as error:
            status, raw, headers = error.code, error.read(), error.headers
        assert status == expected_status, (description, status, raw[:300])
        checks.append({"description": description, "path": path,
                       "expected_status": expected_status, "actual_status": status})
        return raw, headers

    raw, headers = request("/gan/generate?num_samples=16&seed=42", 200, "PNG grid of 16 digits")
    assert headers["Content-Type"] == "image/png" and headers["X-GAN-Seed"] == "42"
    image = Image.open(io.BytesIO(raw))
    assert image.format == "PNG" and image.size == (488, 488)

    repeat, _ = request("/gan/generate?num_samples=16&seed=42", 200, "Same seed repeats the same PNG")
    assert repeat == raw
    other, _ = request("/gan/generate?num_samples=16&seed=43", 200, "Different seed changes the PNG")
    assert other != raw
    _, headers = request("/gan/generate", 200, "Default request reports its random seed")
    assert headers["X-GAN-Seed"].isdigit()

    raw, _ = request("/gan/generate/json?num_samples=3&seed=42", 200, "JSON response with three digits")
    data = json.loads(raw)
    assert data["seed"] == 42 and data["image_shape"] == [1, 28, 28] and len(data["digits_png_base64"]) == 3
    assert Image.open(io.BytesIO(base64.b64decode(data["digits_png_base64"][0]))).size == (28, 28)

    raw, _ = request("/gan/model", 200, "Model metadata")
    data = json.loads(raw)
    assert data["generator_parameters"] == 765761 and data["discriminator_parameters"] == 138817
    assert data["checkpoint_sha256"] == data["training"]["checkpoint_sha256"]

    for path, description in [
        ("/gan/generate?num_samples=0", "Rejects zero samples"),
        ("/gan/generate?num_samples=65", "Rejects too many samples"),
        ("/gan/generate?seed=-1", "Rejects a negative seed"),
        ("/gan/generate?scale=9", "Rejects an oversized scale"),
        ("/gan/generate/json?seed=abc", "Rejects a non-numeric seed"),
    ]:
        request(path, 422, description)

    raw, _ = request("/health", 200, "Original health endpoint")
    assert json.loads(raw)["status"] == "ok"
    raw, _ = request("/openapi.json", 200, "OpenAPI schema")
    assert "/gan/generate" in json.loads(raw)["paths"]
    request("/docs", 200, "Interactive documentation")

    result = {"checked_at_utc": datetime.now(timezone.utc).isoformat(), "base_url": args.base_url,
              "passed": len(checks), "checks": checks}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"{len(checks)} GAN HTTP checks passed")


if __name__ == "__main__":
    main()
