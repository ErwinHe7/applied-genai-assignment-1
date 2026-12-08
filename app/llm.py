"""Load the SFT and RL-post-trained question-answering models and generate answers for the API."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import threading

import torch

from helper_lib.llm import (
    FORMAT_PREFIX, FORMAT_SUFFIX, TextTokenizer, build_prompt, count_parameters, follows_format,
    format_reward, load_checkpoint, sample,
)

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
MODEL_ID = "qa-gpt-4m"
VARIANTS = ("rl", "sft")


class QuestionAnswerer:
    """Keeps both checkpoints in memory: 'sft' (before RL) and 'rl' (after RL post-training)."""

    def __init__(self, models_dir: Path = MODELS):
        self.tokenizer = TextTokenizer.load(models_dir / "qa_tokenizer.json")
        self.models = {}
        self.sha256 = {}
        for variant in VARIANTS:
            path = models_dir / f"qa_{variant}.pt"
            self.sha256[variant] = hashlib.sha256(path.read_bytes()).hexdigest()
            model, _ = load_checkpoint(path)
            self.models[variant] = model
        metrics_path = models_dir / "rl_training_metrics.json"
        metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
        metrics.pop("history", None)
        self.rl_metrics = metrics
        self._lock = threading.Lock()  # sampling is not re-entrant on shared modules

    def answer(self, question: str, variant: str = "rl", max_new_tokens: int = 72,
               temperature: float = 0.7, top_k: int | None = 50, seed: int = 0, num_answers: int = 1):
        model = self.models[variant]
        prompt = self.tokenizer.encode(build_prompt(question))
        room = model.cfg.block_size - len(prompt)
        if room < 8:
            raise ValueError("The question is too long for the model's context window.")
        gen = torch.Generator().manual_seed(seed)
        with self._lock, torch.inference_mode():
            outs, finished = sample(model, [prompt] * num_answers, self.tokenizer.eos_id, self.tokenizer.pad_id,
                                    max_new_tokens=min(max_new_tokens, room), temperature=temperature,
                                    top_k=top_k, generator=gen)
        results = []
        for o, f in zip(outs, finished):
            text = self.tokenizer.decode(o).strip()
            reward = format_reward(text, f)
            results.append({
                "answer": text,
                "follows_format": follows_format(text),
                "reward": round(reward.total, 4),
                "finished": f,
                "tokens": len(o),
            })
        return results

    def info(self):
        model = self.models["rl"]
        return {
            "model": MODEL_ID,
            "architecture": "decoder-only Transformer (GPT): "
                            f"{model.cfg.n_layer} layers, {model.cfg.n_head} heads, d_model {model.cfg.d_model}, "
                            f"context {model.cfg.block_size} tokens, byte-level BPE vocabulary {model.cfg.vocab_size}",
            "parameters": count_parameters(model),
            "prompt_template": build_prompt("<question>"),
            "required_format": {"starts_with": FORMAT_PREFIX, "ends_with": FORMAT_SUFFIX},
            "variants": {
                "sft": "supervised fine-tuning on question/answer pairs only (before RL)",
                "rl": "the SFT model after RL post-training with the format reward",
            },
            "checkpoint_sha256": self.sha256,
            "rl_training": self.rl_metrics,
        }
