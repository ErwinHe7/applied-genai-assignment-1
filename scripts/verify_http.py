"""Check the running Docker deployment over HTTP and save reproducible evidence."""

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]


def verify(base_url):
    checks = []

    def request(path, expected_status):
        try:
            with urlopen(base_url.rstrip("/") + path, timeout=30) as response:
                status, raw = response.status, response.read()
        except HTTPError as error:
            status, raw = error.code, error.read()
        assert status == expected_status, (path, status, raw[:200])
        checks.append({"path": path, "expected_status": expected_status, "actual_status": status})
        return raw

    health = json.loads(request("/health", 200))
    assert health == {"status": "ok", "model": "en_core_web_md", "dimensions": 300}
    apple = json.loads(request("/embedding?word=apple", 200))
    assert apple["word"] == "apple" and apple["dimensions"] == 300
    assert apple["model"] == "en_core_web_md" and apple["has_vector"] is True
    assert len(apple["embedding"]) == 300
    assert all(math.isfinite(v) for v in apple["embedding"])
    assert any(v != 0 for v in apple["embedding"])
    normalized = json.loads(request("/embedding?" + urlencode({"word": "  APPLE  "}), 200))
    assert normalized == apple
    request("/embedding", 422)
    request("/embedding?word=two%20words", 422)
    request("/embedding?word=", 422)
    request("/embedding?word=zzzxqvnonexistentwordqzxzz", 404)
    assert b"swagger" in request("/docs", 200).lower()
    schema = json.loads(request("/openapi.json", 200))
    assert "/embedding" in schema["paths"]
    evidence = ROOT / "evidence"
    evidence.mkdir(exist_ok=True)
    (evidence / "embedding_apple.json").write_text(json.dumps(apple, indent=2) + "\n", encoding="utf-8")
    summary = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "base_url": base_url,
        "checks_passed": len(checks),
        "health": health,
        "checks": checks,
    }
    (evidence / "http_verification.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Passed {len(checks)} live HTTP checks; saved complete 300-value apple embedding.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://localhost:8000")
    verify(parser.parse_args().base_url)
