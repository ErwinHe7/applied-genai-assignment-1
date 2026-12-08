"""Stage 2: reinforcement-learning post-training of the SFT model for a response format.

RL framing (same terms as Modules 10-11):
  * agent / policy pi_theta : the GPT from stage 1; it outputs a distribution over the next token
  * state s_t               : the prompt plus the tokens generated so far
  * action a_t             : the next token
  * environment            : appends the token; the episode ends at <|endoftext|> or the length limit
  * reward R(tau)          : rule-based format reward (helper_lib.llm.format_reward), given once at the
                             end of the episode, minus a KL penalty that keeps the policy close to the
                             SFT model so the answers stay fluent

Algorithm: REINFORCE (vanilla policy gradient, as in the Module 11 notebook) with a group baseline:
for each question we sample G answers and use advantage A_i = (R_i - mean_group) / (std_group + eps),
the group-relative baseline popularised by DeepSeek's GRPO. The loss is
    L(theta) = - mean_i [ A_i * sum_t log pi_theta(a_t | s_t) ] / tokens   (+ beta * KL estimate)

    python -m scripts.train_rl --max-minutes 12
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import statistics
import time
from pathlib import Path

import torch

from helper_lib.llm import (
    FORMAT_PREFIX, FORMAT_SUFFIX, TextTokenizer, build_prompt, follows_format, format_reward,
    load_checkpoint, sample, save_checkpoint, sequence_logprobs,
)

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
ALPACA = ROOT / "data" / "stanford_alpaca" / "alpaca_data.json"


def load_alpaca_questions(exclude: set[str]) -> list[str]:
    """Training prompts for RL: Alpaca questions with no extra input, minus the held-out ones."""
    rows = json.loads(ALPACA.read_text(encoding="utf-8"))
    out = []
    for r in rows:
        q = " ".join(r["instruction"].split())
        if r["input"].strip() or not q or len(q) > 160 or q in exclude:
            continue
        out.append(q)
    return out


@torch.no_grad()
def compliance(model, tokenizer, questions, max_new_tokens, seed, n=None):
    gen = torch.Generator().manual_seed(seed)
    qs = questions if n is None else questions[:n]
    hits, rewards, samples = 0, [], []
    for s in range(0, len(qs), 32):
        chunk = qs[s: s + 32]
        prompts = [tokenizer.encode(build_prompt(q)) for q in chunk]
        outs, fin = sample(model, prompts, tokenizer.eos_id, tokenizer.pad_id, max_new_tokens=max_new_tokens,
                           temperature=0.7, top_k=50, generator=gen)
        for q, o, f in zip(chunk, outs, fin):
            text = tokenizer.decode(o).strip()
            hits += follows_format(text)
            rewards.append(format_reward(text, f).total)
            if len(samples) < 5:
                samples.append({"question": q, "answer": text})
    return hits / len(qs), statistics.mean(rewards), samples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-minutes", type=float, default=12.0)
    ap.add_argument("--prompts-per-step", type=int, default=8)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=72)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--kl-beta", type=float, default=0.05)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--seed", type=int, default=5560)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    rng = random.Random(args.seed)
    gen = torch.Generator().manual_seed(args.seed)

    tokenizer = TextTokenizer.load(MODELS / "qa_tokenizer.json")
    policy, _ = load_checkpoint(MODELS / "qa_sft.pt")
    reference = copy.deepcopy(policy).eval()  # frozen SFT model for the KL penalty
    for p in reference.parameters():
        p.requires_grad_(False)
    policy.cfg.dropout = 0.0
    for m in policy.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0

    eval_questions = json.loads((MODELS / "qa_eval_questions.json").read_text(encoding="utf-8"))
    train_questions = load_alpaca_questions(exclude=set(eval_questions))
    print(f"training questions: {len(train_questions)}, held-out: {len(eval_questions)}")

    base_rate, base_reward, base_samples = compliance(policy, tokenizer, eval_questions, args.max_new_tokens, 0, n=96)
    print(f"before RL: format compliance {base_rate:.1%}, mean reward {base_reward:.2f}")

    opt = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=0.0)
    t0, step, history = time.time(), 0, []
    while time.time() - t0 < args.max_minutes * 60:
        qs = rng.sample(train_questions, args.prompts_per_step)
        prompts = [tokenizer.encode(build_prompt(q)) for q in qs for _ in range(args.group_size)]
        completions, finished = sample(policy, prompts, tokenizer.eos_id, tokenizer.pad_id,
                                       max_new_tokens=args.max_new_tokens, temperature=args.temperature,
                                       generator=gen)
        texts = [tokenizer.decode(c).strip() for c in completions]
        rewards = torch.tensor([format_reward(t, f).total for t, f in zip(texts, finished)])

        # Group-relative advantage: compare each answer only with answers to the same question.
        r = rewards.view(args.prompts_per_step, args.group_size)
        adv = ((r - r.mean(dim=1, keepdim=True)) / (r.std(dim=1, keepdim=True) + 1e-4)).view(-1)

        policy.train()
        logp_sum, n_tok, tok_logp, tok_mask = sequence_logprobs(policy, prompts, completions, tokenizer.pad_id)
        with torch.no_grad():
            _, _, ref_tok_logp, _ = sequence_logprobs(reference, prompts, completions, tokenizer.pad_id)
        # k3 estimator of KL(pi_theta || pi_ref) per token (Schulman), averaged over generated tokens
        log_ratio = (ref_tok_logp - tok_logp) * tok_mask
        kl = ((torch.exp(log_ratio) - 1 - log_ratio) * tok_mask).sum() / tok_mask.sum()
        pg = -(adv * logp_sum / n_tok.clamp(min=1)).mean()
        loss = pg + args.kl_beta * kl
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()

        exact = sum(follows_format(t) for t in texts) / len(texts)
        rec = {"step": step, "minutes": (time.time() - t0) / 60, "mean_reward": float(rewards.mean()),
               "train_format_rate": exact, "kl": float(kl), "loss": float(loss)}
        history.append(rec)
        if step % 5 == 0:
            print(f"step {step:4d} reward {rec['mean_reward']:.2f} exact {exact:.0%} kl {rec['kl']:.3f} "
                  f"{rec['minutes']:.1f} min | {texts[0][:110]!r}", flush=True)
        if step and step % 50 == 0:  # periodic checkpoint so an interrupted run still leaves a model
            save_checkpoint(MODELS / "qa_rl.pt", policy, {"stage": "rl", "partial_step": step})
            (MODELS / "rl_history_partial.json").write_text(json.dumps(history), encoding="utf-8")
        step += 1

    rl_rate, rl_reward, rl_samples = compliance(policy, tokenizer, eval_questions, args.max_new_tokens, 0)
    base_rate_full, base_reward_full, _ = compliance(reference, tokenizer, eval_questions, args.max_new_tokens, 0)
    metrics = {
        "stage": "rl", "algorithm": "REINFORCE with group-relative baseline (GRPO-style) + KL penalty",
        "format_prefix": FORMAT_PREFIX, "format_suffix": FORMAT_SUFFIX, "steps": step,
        "episodes": step * args.prompts_per_step * args.group_size, "args": vars(args),
        "minutes": (time.time() - t0) / 60,
        "held_out_questions": len(eval_questions),
        "before_rl": {"format_compliance": base_rate_full, "mean_reward": base_reward_full},
        "after_rl": {"format_compliance": rl_rate, "mean_reward": rl_reward},
        "before_samples": base_samples, "after_samples": rl_samples,
    }
    save_checkpoint(MODELS / "qa_rl.pt", policy, {"stage": "rl", "metrics": metrics})
    (MODELS / "rl_training_metrics.json").write_text(json.dumps({**metrics, "history": history}, indent=1), encoding="utf-8")
    print(json.dumps(metrics, indent=1))


if __name__ == "__main__":
    main()
