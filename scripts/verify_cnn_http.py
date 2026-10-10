"""Exercise the deployed CNN with a real CIFAR-10 image and invalid uploads."""

import argparse
import hashlib
import io
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from uuid import uuid4

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CLASSES = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)


def verify(base_url, image_path, output):
    checks = []

    def request(path, expected_status, *, body=None, headers=None, description=None):
        req = Request(base_url.rstrip("/") + path, data=body, headers=headers or {})
        try:
            with urlopen(req, timeout=60) as response:
                status, raw = response.status, response.read()
        except HTTPError as error:
            status, raw = error.code, error.read()
        assert status == expected_status, (description or path, status, raw[:300])
        checks.append({
            "description": description or path,
            "method": "POST" if body is not None else "GET",
            "path": path,
            "expected_status": expected_status,
            "actual_status": status,
        })
        return json.loads(raw)

    def upload(data, filename, mime, expected_status, description):
        boundary = "assignment2-" + uuid4().hex
        prefix = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
            f"Content-Type: {mime}\r\n\r\n"
        ).encode("ascii")
        body = prefix + data + f"\r\n--{boundary}--\r\n".encode("ascii")
        return request(
            "/classify", expected_status, body=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            description=description,
        )

    def validate_prediction(prediction):
        assert prediction["model"] == "assignment2-cifar10-cnn"
        probabilities = prediction["probabilities"]
        assert set(probabilities) == set(CLASSES)
        assert all(math.isfinite(value) and 0 <= value <= 1 for value in probabilities.values())
        assert abs(sum(probabilities.values()) - 1) < 1e-5
        class_id = prediction["class_id"]
        assert isinstance(class_id, int) and 0 <= class_id < len(CLASSES)
        assert prediction["class_name"] == CLASSES[class_id]
        assert prediction["class_name"] == max(probabilities, key=probabilities.get)
        assert math.isclose(prediction["confidence"], probabilities[prediction["class_name"]], abs_tol=1e-7)

    health = request("/health", 200)
    assert health == {"status": "ok", "model": "en_core_web_md", "dimensions": 300}
    metadata = request("/cnn/model", 200)
    checkpoint = ROOT / "models" / "cifar10_cnn.pt"
    checkpoint_sha256 = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    assert metadata["model"] == "assignment2-cifar10-cnn"
    assert metadata["classes"] == list(CLASSES)
    assert metadata["input_shape"] == [3, 64, 64]
    assert metadata["parameter_count"] == 825_398
    assert metadata["checkpoint_sha256"] == checkpoint_sha256
    assert metadata["training"] == json.loads((ROOT / "models" / "training_metrics.json").read_text(encoding="utf-8"))
    schema = request("/openapi.json", 200)
    assert {"/embedding", "/classify", "/cnn/model"}.issubset(schema["paths"])

    image_bytes = image_path.read_bytes()
    prediction = upload(image_bytes, image_path.name, "image/png", 200, "Real CIFAR-10 test image")
    validate_prediction(prediction)
    repeated = upload(image_bytes, image_path.name, "image/png", 200, "Repeated image is deterministic")
    validate_prediction(repeated)
    assert repeated == prediction

    # These exercise supported decoding/preprocessing, not classifier accuracy.
    with Image.open(io.BytesIO(image_bytes)) as source:
        for mode, fmt, mime in (
            ("RGB", "JPEG", "image/jpeg"), ("RGBA", "PNG", "image/png"),
            ("L", "PNG", "image/png"), ("RGB", "BMP", "image/bmp"),
            ("RGB", "WEBP", "image/webp"),
        ):
            converted = io.BytesIO()
            source.convert(mode).save(converted, format=fmt)
            result = upload(converted.getvalue(), f"converted.{fmt.lower()}", mime, 200, f"{mode} {fmt} image preprocessing")
            validate_prediction(result)
        gif = io.BytesIO()
        source.convert("RGB").save(gif, format="GIF")

    request("/classify", 422, body=b"", description="Missing image is rejected")
    upload(b"not an image", "corrupt.png", "image/png", 422, "Corrupt image is rejected")
    upload(gif.getvalue(), "unsupported.gif", "image/gif", 415, "Unsupported GIF is rejected")
    upload(b"x" * (5 * 1024 * 1024 + 1), "oversized.png", "image/png", 413, "Upload larger than 5 MiB is rejected")
    large_image = io.BytesIO()
    Image.new("RGB", (2001, 2000)).save(large_image, format="PNG")
    upload(large_image.getvalue(), "too_many_pixels.png", "image/png", 413, "Image larger than 4 million pixels is rejected")

    summary = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "base_url": base_url,
        "checks_passed": len(checks),
        "checkpoint_sha256": checkpoint_sha256,
        "input_image": str(image_path.relative_to(ROOT)) if image_path.is_relative_to(ROOT) else image_path.name,
        "input_image_sha256": hashlib.sha256(image_bytes).hexdigest(),
        "prediction": prediction,
        "model_metadata": metadata,
        "health": health,
        "checks": checks,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Passed {len(checks)} live CNN HTTP checks; predicted {prediction['class_name']}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--image", type=Path, default=ROOT / "examples" / "cifar10_test_0.png")
    parser.add_argument("--output", type=Path, default=ROOT / "evidence" / "assignment2_http_verification.json")
    args = parser.parse_args()
    verify(args.base_url, args.image.resolve(), args.output)
