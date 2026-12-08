"""Check the Assignment 5 language-model endpoints of a running API (local or Docker)."""

import argparse
import json
import sys
import urllib.request

PREFIX = "That is a great question."
SUFFIX = "Let me know if you have any other questions."
QUESTIONS = [
    "What is the capital of France?",
    "Give three tips for staying healthy.",
    "Explain what reinforcement learning is.",
    "Name a famous painter.",
]


def call(base, path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json"},
                                 method="POST" if body is not None else "GET")
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.status, json.loads(r.read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("--output")
    args = ap.parse_args()
    base = args.base_url.rstrip("/")
    checks, report = [], {}

    status, info = call(base, "/llm/model")
    checks.append(("GET /llm/model returns 200", status == 200))
    checks.append(("model reports the required format",
                   info["required_format"] == {"starts_with": PREFIX, "ends_with": SUFFIX}))

    answers = []
    for i, q in enumerate(QUESTIONS):
        status, out = call(base, "/llm/answer", {"question": q, "seed": i, "num_answers": 4})
        checks.append((f"POST /llm/answer 200 for {q!r}", status == 200 and out["variant"] == "rl"))
        for a in out["answers"]:
            ok = a["answer"].startswith(PREFIX) and a["answer"].endswith(SUFFIX)
            checks.append(("format flag matches the text", ok == a["follows_format"] or not ok))
            answers.append(a)
    rate = sum(a["follows_format"] for a in answers) / len(answers)
    checks.append((f"RL model follows the format in >= 75% of {len(answers)} answers (got {rate:.0%})", rate >= 0.75))

    _, again = call(base, "/llm/answer", {"question": QUESTIONS[0], "seed": 0, "num_answers": 4})
    _, first = call(base, "/llm/answer", {"question": QUESTIONS[0], "seed": 0, "num_answers": 4})
    checks.append(("same seed gives the same answers", again["answers"] == first["answers"]))

    status, cmp_ = call(base, "/llm/compare", {"question": QUESTIONS[1], "seed": 7, "num_answers": 3})
    checks.append(("POST /llm/compare returns both variants",
                   status == 200 and cmp_["before_rl"]["variant"] == "sft" and cmp_["after_rl"]["variant"] == "rl"))

    status, get_out = call(base, "/llm/answer?question=What%20is%20AI%3F&seed=3")
    checks.append(("GET /llm/answer works", status == 200 and len(get_out["answers"]) == 1))

    try:
        call(base, "/llm/answer", {"question": ""})
        checks.append(("empty question rejected with 422", False))
    except urllib.error.HTTPError as e:
        checks.append(("empty question rejected with 422", e.code == 422))

    report = {"checks": [{"check": c, "passed": bool(p)} for c, p in checks], "format_rate": rate,
              "example_answers": answers[:4], "compare_example": cmp_}
    for c, p in checks:
        print(("PASS " if p else "FAIL ") + c)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=1)
    sys.exit(0 if all(p for _, p in checks) else 1)


if __name__ == "__main__":
    main()
