"""Stage 1: supervised fine-tuning (SFT) of a small GPT on question/answer pairs.

This reproduces the Module 9 class-activity step on a CPU budget: a decoder-only Transformer learns
to continue "Question: ...\\nAnswer:" with an answer. The answers in the data are plain, so this
model has no notion of the required response format. Stage 2 (scripts/train_rl.py) adds that with RL.

Data: the Stanford Alpaca instruction set (52K pairs, CC BY-NC 4.0), keeping only items that need no
extra input and have a short answer.

    python -m scripts.train_sft --alpaca data/stanford_alpaca/alpaca_data.json --max-minutes 12
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from helper_lib.llm import (
    EOS_TOKEN, FORMAT_PREFIX, FORMAT_SUFFIX, PAD_TOKEN, GPT, GPTConfig, TextTokenizer, build_prompt, count_parameters,
    perplexity, save_checkpoint,
)

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"


def load_pairs(path: Path, max_answer_chars: int, max_question_chars: int):
    rows = json.loads(path.read_text(encoding="utf-8"))
    pairs = []
    for r in rows:
        q, inp, a = r["instruction"].strip(), r["input"].strip(), r["output"].strip()
        if inp or not q or not a:
            continue
        if len(a) > max_answer_chars or len(q) > max_question_chars:
            continue
        pairs.append({"question": " ".join(q.split()), "answer": " ".join(a.split())})
    return pairs


def add_phrase_exposure(pairs: list[dict], rate: float, rng: random.Random) -> dict:
    """Give the base model a small, realistic prior over the two phrases.

    Real chat data occasionally contains pleasantries such as "That is a great question." or
    "Let me know if you have any other questions.". We mimic that: each phrase is attached to a
    random `rate` fraction of answers, independently, so the full format (both phrases) appears in
    only about rate^2 of the data. RL can only reinforce behaviour the policy sometimes produces;
    this keeps the format reachable while leaving it rare in the base model.
    """
    counts = {"prefix": 0, "suffix": 0, "both": 0}
    for p in pairs:
        pre, suf = rng.random() < rate, rng.random() < rate
        if pre:
            p["answer"] = f"{FORMAT_PREFIX} {p['answer']}"
        if suf:
            p["answer"] = f"{p['answer']} {FORMAT_SUFFIX}"
        counts["prefix"] += pre
        counts["suffix"] += suf
        counts["both"] += pre and suf
    return counts


def train_tokenizer(texts: list[str], vocab_size: int) -> Tokenizer:
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size, special_tokens=[EOS_TOKEN, PAD_TOKEN],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False,
    )
    tok.train_from_iterator(texts, trainer)
    return tok


def encode_example(tokenizer: TextTokenizer, pair: dict, block: int):
    prompt = tokenizer.encode(build_prompt(pair["question"]))
    answer = tokenizer.encode(" " + pair["answer"]) + [tokenizer.eos_id]
    ids = (prompt + answer)[: block + 1]
    # Loss only on answer tokens: the model learns to answer, not to write questions.
    labels = ([-100] * len(prompt) + answer)[: block + 1]
    return ids, labels


def batches(examples, batch_size, pad_id, rng):
    order = list(range(len(examples)))
    while True:
        rng.shuffle(order)
        for s in range(0, len(order) - batch_size + 1, batch_size):
            chunk = [examples[i] for i in order[s: s + batch_size]]
            width = max(len(ids) for ids, _ in chunk)
            x = torch.full((batch_size, width - 1), pad_id, dtype=torch.long)
            y = torch.full((batch_size, width - 1), -100, dtype=torch.long)
            for i, (ids, labels) in enumerate(chunk):
                n = len(ids) - 1
                x[i, :n] = torch.tensor(ids[:-1])
                y[i, :n] = torch.tensor(labels[1:])
            yield x, y


@torch.no_grad()
def evaluate(model, examples, pad_id, batch_size=64):
    model.eval()
    total, count = 0.0, 0
    for s in range(0, len(examples), batch_size):
        chunk = examples[s: s + batch_size]
        width = max(len(ids) for ids, _ in chunk)
        x = torch.full((len(chunk), width - 1), pad_id, dtype=torch.long)
        y = torch.full((len(chunk), width - 1), -100, dtype=torch.long)
        for i, (ids, labels) in enumerate(chunk):
            n = len(ids) - 1
            x[i, :n] = torch.tensor(ids[:-1])
            y[i, :n] = torch.tensor(labels[1:])
        logits, _ = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), ignore_index=-100, reduction="sum")
        total += float(loss)
        count += int((y != -100).sum())
    model.train()
    return total / max(count, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpaca", type=Path, default=ROOT / "data" / "stanford_alpaca" / "alpaca_data.json")
    ap.add_argument("--max-minutes", type=float, default=12.0)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--vocab-size", type=int, default=4096)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--seed", type=int, default=5560)
    ap.add_argument("--phrase-rate", type=float, default=0.05,
                    help="Fraction of training answers that carry each phrase (independently).")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    rng = random.Random(args.seed)
    MODELS.mkdir(exist_ok=True)

    pairs = load_pairs(args.alpaca, max_answer_chars=320, max_question_chars=160)
    rng.shuffle(pairs)
    held_out = pairs[:300]
    train_pairs = pairs[300:]
    exposure = add_phrase_exposure(train_pairs, args.phrase_rate, rng)
    print(f"phrase exposure in SFT answers: {exposure}")
    (MODELS / "qa_eval_questions.json").write_text(
        json.dumps([p["question"] for p in held_out], indent=1), encoding="utf-8")
    print(f"pairs: {len(pairs)} (train {len(train_pairs)}, held out {len(held_out)})")

    tok = train_tokenizer([build_prompt(p["question"]) + " " + p["answer"] for p in train_pairs], args.vocab_size)
    tok.save(str(MODELS / "qa_tokenizer.json"))
    tokenizer = TextTokenizer(tok)

    cfg = GPTConfig(vocab_size=tokenizer.vocab_size)
    model = GPT(cfg)
    print(f"parameters: {count_parameters(model):,}")
    train_ex = [encode_example(tokenizer, p, cfg.block_size) for p in train_pairs]
    eval_ex = [encode_example(tokenizer, p, cfg.block_size) for p in held_out]

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1)
    warmup = 200
    budget = args.max_minutes * 60
    est_steps = 4000
    t0 = time.time()
    step = 0
    history = []
    model.train()
    for x, y in batches(train_ex, args.batch_size, tokenizer.pad_id, rng):
        elapsed = time.time() - t0
        if elapsed > budget:
            break
        frac = min(elapsed / budget, 1.0)
        lr = args.lr * min(1.0, (step + 1) / warmup) * (0.1 + 0.9 * 0.5 * (1 + __import__("math").cos(__import__("math").pi * frac)))
        for g in opt.param_groups:
            g["lr"] = lr
        logits, _ = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 100 == 0:
            ev = evaluate(model, eval_ex, tokenizer.pad_id)
            history.append({"step": step, "train_loss": float(loss), "eval_loss": ev, "minutes": elapsed / 60})
            print(f"step {step:5d} train {float(loss):.3f} eval {ev:.3f} ppl {perplexity(ev):.1f} {elapsed/60:.1f} min", flush=True)
            if step and step % 300 == 0:  # periodic checkpoint so an interrupted run still leaves a model
                save_checkpoint(MODELS / "qa_sft.pt", model, {"stage": "sft", "partial_step": step})
        step += 1

    ev = evaluate(model, eval_ex, tokenizer.pad_id)
    metrics = {
        "stage": "sft", "steps": step, "batch_size": args.batch_size, "train_pairs": len(train_pairs),
        "held_out_pairs": len(held_out), "parameters": count_parameters(model), "config": cfg.__dict__,
        "final_eval_loss": ev, "final_eval_perplexity": perplexity(ev), "minutes": (time.time() - t0) / 60,
        "history": history, "data": "Stanford Alpaca (instruction-only items, answers <= 320 chars)",
        "phrase_rate": args.phrase_rate, "phrase_exposure": exposure,
    }
    save_checkpoint(MODELS / "qa_sft.pt", model, {"stage": "sft", "metrics": {k: v for k, v in metrics.items() if k != "history"}})
    (MODELS / "sft_training_metrics.json").write_text(json.dumps(metrics, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in metrics.items() if k != "history"}, indent=1))


if __name__ == "__main__":
    main()
