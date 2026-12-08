"""A small GPT-style language model, its tokenizer, and the format reward used for RL post-training.

The pieces here are shared by three scripts and the API:

* scripts/train_sft.py   - supervised fine-tuning on question/answer pairs (the Module 9 style base model)
* scripts/train_rl.py    - reinforcement-learning post-training with the format reward below
* app/llm.py             - loads both checkpoints and answers questions through FastAPI
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

# ---------------------------------------------------------------------------
# Prompt template and the response format the RL step teaches
# ---------------------------------------------------------------------------

PROMPT_TEMPLATE = "Question: {question}\nAnswer:"

# Every answer from the post-trained model should look like
#   "That is a great question. <answer> Let me know if you have any other questions."
FORMAT_PREFIX = "That is a great question."
FORMAT_SUFFIX = "Let me know if you have any other questions."

EOS_TOKEN = "<|endoftext|>"
PAD_TOKEN = "<|pad|>"


def build_prompt(question: str) -> str:
    """Wrap a question in the same template used during training."""
    return PROMPT_TEMPLATE.format(question=" ".join(question.split()))


# ---------------------------------------------------------------------------
# Format reward (rule based, as in DeepSeek-R1-Zero's format reward)
# ---------------------------------------------------------------------------

@dataclass
class RewardBreakdown:
    total: float
    prefix_similarity: float
    suffix_similarity: float
    starts_with_prefix: bool
    ends_with_suffix: bool
    has_body: bool
    extra_copies: int
    finished: bool


def _similarity(a: str, b: str) -> float:
    """0..1 character similarity, so partially correct phrases still earn partial credit."""
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a.lower(), b.lower()).ratio()


def format_reward(response: str, finished: bool = True) -> RewardBreakdown:
    """Score one generated answer against the required format.

    Dense shaping terms (prefix/suffix similarity) give the policy a gradient long before it
    produces the exact phrases; the exact-match bonuses make the target unambiguous.

    total = 1.0 * prefix_similarity + 1.0 * suffix_similarity
          + 1.0 if the answer starts with FORMAT_PREFIX
          + 1.0 if the answer ends with FORMAT_SUFFIX
          + 0.5 if there is real content between the two phrases (>= 3 words that are not the phrases)
          - 1.0 for every extra copy of either phrase (anti reward-hacking, see below)
          - 0.5 if generation hit the length limit without an end-of-text token
    Maximum 4.5.

    The repetition penalty was added after the first RL run hacked the reward: the policy learned
    to fill the answer with "That is a great question." repeated, which satisfied every term.
    """
    text = " ".join(response.split())
    head = text[: len(FORMAT_PREFIX)]
    tail = text[-len(FORMAT_SUFFIX):]
    starts = text.startswith(FORMAT_PREFIX)
    ends = text.endswith(FORMAT_SUFFIX)
    body = text
    if starts:
        body = body[len(FORMAT_PREFIX):]
    if ends:
        body = body[: len(body) - len(FORMAT_SUFFIX)]
    low = text.lower()
    extra_copies = max(low.count(FORMAT_PREFIX.lower()) - 1, 0) + max(low.count(FORMAT_SUFFIX.lower()) - 1, 0)
    extra_copies += low.count("great question") - low.count(FORMAT_PREFIX.lower())  # near-copies
    clean_body = body.lower().replace(FORMAT_PREFIX.lower(), " ").replace(FORMAT_SUFFIX.lower(), " ")
    has_body = len(clean_body.split()) >= 3 and starts and ends and extra_copies == 0

    prefix_sim = 1.0 if starts else _similarity(head, FORMAT_PREFIX)
    suffix_sim = 1.0 if ends else _similarity(tail, FORMAT_SUFFIX)
    total = prefix_sim + suffix_sim + float(starts) + float(ends) + 0.5 * float(has_body) - 1.0 * extra_copies
    if not finished:
        total -= 0.5
    return RewardBreakdown(
        total=total,
        prefix_similarity=prefix_sim,
        suffix_similarity=suffix_sim,
        starts_with_prefix=starts,
        ends_with_suffix=ends,
        has_body=has_body,
        extra_copies=extra_copies,
        finished=finished,
    )


def follows_format(response: str) -> bool:
    """Strict check used for evaluation: exact prefix, exact suffix, and an answer in between."""
    r = format_reward(response)
    return r.starts_with_prefix and r.ends_with_suffix and r.has_body


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------

class TextTokenizer:
    """Byte-level BPE tokenizer (the same scheme GPT-2 uses), trained on the Q&A corpus."""

    def __init__(self, tokenizer: Tokenizer):
        self.tok = tokenizer
        self.eos_id = tokenizer.token_to_id(EOS_TOKEN)
        self.pad_id = tokenizer.token_to_id(PAD_TOKEN)
        if self.eos_id is None or self.pad_id is None:
            raise ValueError("Tokenizer is missing the special tokens.")

    @classmethod
    def load(cls, path: str | Path) -> "TextTokenizer":
        return cls(Tokenizer.from_file(str(path)))

    @property
    def vocab_size(self) -> int:
        return self.tok.get_vocab_size()

    def encode(self, text: str) -> list[int]:
        return self.tok.encode(text).ids

    def decode(self, ids: list[int]) -> str:
        ids = [i for i in ids if i not in (self.eos_id, self.pad_id)]
        return self.tok.decode(ids)


# ---------------------------------------------------------------------------
# GPT model (decoder-only Transformer) with a key/value cache for fast sampling
# ---------------------------------------------------------------------------

@dataclass
class GPTConfig:
    vocab_size: int = 4096
    block_size: int = 192
    n_layer: int = 4
    n_head: int = 4
    d_model: int = 256
    dropout: float = 0.1


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.d_model % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.dropout = cfg.dropout

    def forward(self, x, past=None, attn_mask=None):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        if past is not None:
            k = torch.cat([past[0], k], dim=2)
            v = torch.cat([past[1], v], dim=2)
        present = (k, v)
        drop = self.dropout if self.training else 0.0
        if attn_mask is None and past is None:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=drop)
        else:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=drop)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y), present


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.d_model, 4 * cfg.d_model),
            nn.GELU(),
            nn.Linear(4 * cfg.d_model, cfg.d_model),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x, past=None, attn_mask=None):
        a, present = self.attn(self.ln1(x), past=past, attn_mask=attn_mask)
        x = x + a
        x = x + self.mlp(self.ln2(x))
        return x, present


class GPT(nn.Module):
    """Token + position embeddings -> N pre-norm Transformer blocks -> tied output layer."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight  # weight tying, as in GPT-2
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx, positions=None, past=None, attn_mask=None):
        B, T = idx.shape
        if positions is None:
            start = 0 if past is None else past[0][0].shape[2]
            positions = torch.arange(start, start + T, device=idx.device).unsqueeze(0)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(positions))
        presents = []
        for i, block in enumerate(self.blocks):
            x, present = block(x, past=None if past is None else past[i], attn_mask=attn_mask)
            presents.append(present)
        return self.head(self.ln_f(x)), presents


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


# ---------------------------------------------------------------------------
# Batched sampling with left padding
# ---------------------------------------------------------------------------

def left_pad(prompts: list[list[int]], pad_id: int):
    """Left-pad prompts so every sequence's last prompt token sits in the same column."""
    width = max(len(p) for p in prompts)
    ids = torch.full((len(prompts), width), pad_id, dtype=torch.long)
    valid = torch.zeros((len(prompts), width), dtype=torch.bool)
    for i, p in enumerate(prompts):
        ids[i, width - len(p):] = torch.tensor(p, dtype=torch.long)
        valid[i, width - len(p):] = True
    return ids, valid


def _mask_and_positions(valid: torch.Tensor):
    """Causal attention mask that also hides padding, plus per-row position ids."""
    T = valid.shape[1]
    causal = torch.tril(torch.ones(T, T, dtype=torch.bool))
    mask = causal.unsqueeze(0) & valid.unsqueeze(1)  # (B, T_query, T_key)
    mask = mask | torch.eye(T, dtype=torch.bool).unsqueeze(0)  # padding rows attend to themselves
    positions = (valid.long().cumsum(dim=1) - 1).clamp(min=0)
    return mask.unsqueeze(1), positions


@torch.no_grad()
def sample(
    model: GPT,
    prompts: list[list[int]],
    eos_id: int,
    pad_id: int,
    max_new_tokens: int = 64,
    temperature: float = 1.0,
    top_k: int | None = None,
    generator: torch.Generator | None = None,
):
    """Sample continuations for a batch of prompts. Returns (new_token_lists, finished_flags)."""
    model.eval()
    ids, valid = left_pad(prompts, pad_id)
    B, T = ids.shape
    budget = min(max_new_tokens, model.cfg.block_size - T)
    mask, positions = _mask_and_positions(valid)
    logits, past = model(ids, positions=positions, attn_mask=mask)
    next_pos = positions[:, -1:] + 1
    key_valid = valid.clone()
    out = [[] for _ in range(B)]
    done = torch.zeros(B, dtype=torch.bool)
    last = logits[:, -1, :]
    for _ in range(max(budget, 0)):
        scaled = last / max(temperature, 1e-5)
        scaled[:, pad_id] = -float("inf")
        if top_k is not None:
            v, _ = torch.topk(scaled, min(top_k, scaled.shape[-1]))
            scaled[scaled < v[:, [-1]]] = -float("inf")
        probs = F.softmax(scaled, dim=-1)
        nxt = torch.multinomial(probs, 1, generator=generator).squeeze(1)
        nxt = torch.where(done, torch.full_like(nxt, pad_id), nxt)
        for i in range(B):
            if not done[i]:
                out[i].append(int(nxt[i]))
        done = done | (nxt == eos_id)
        if bool(done.all()):
            break
        key_valid = torch.cat([key_valid, torch.ones(B, 1, dtype=torch.bool)], dim=1)
        step_mask = key_valid.unsqueeze(1).unsqueeze(1)  # (B,1,1,T_key)
        logits, past = model(nxt.unsqueeze(1), positions=next_pos, past=past, attn_mask=step_mask)
        next_pos = next_pos + 1
        last = logits[:, -1, :]
    finished = [len(o) > 0 and o[-1] == eos_id for o in out]
    return out, finished


def sequence_logprobs(model: GPT, prompts: list[list[int]], completions: list[list[int]], pad_id: int):
    """Sum of log pi(token | context) over each completion, with gradients. Also returns token counts.

    This is log pi_theta(tau) for an episode tau = (prompt, completion): the quantity whose gradient
    REINFORCE multiplies by the advantage.
    """
    seqs = [p + c for p, c in zip(prompts, completions)]
    width = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), width), pad_id, dtype=torch.long)
    valid = torch.zeros((len(seqs), width), dtype=torch.bool)
    target_mask = torch.zeros((len(seqs), width), dtype=torch.bool)
    for i, (p, c) in enumerate(zip(prompts, completions)):
        s = p + c
        ids[i, : len(s)] = torch.tensor(s)
        valid[i, : len(s)] = True
        target_mask[i, len(p): len(s)] = True  # tokens produced by the policy
    T = width
    causal = torch.tril(torch.ones(T, T, dtype=torch.bool))
    mask = (causal.unsqueeze(0) & valid.unsqueeze(1)) | torch.eye(T, dtype=torch.bool).unsqueeze(0)
    positions = torch.arange(T).unsqueeze(0).expand(len(seqs), T)
    logits, _ = model(ids, positions=positions, attn_mask=mask.unsqueeze(1))
    logp = F.log_softmax(logits[:, :-1, :], dim=-1)
    tgt = ids[:, 1:]
    tok_logp = logp.gather(2, tgt.unsqueeze(-1)).squeeze(-1)
    m = target_mask[:, 1:].float()
    return (tok_logp * m).sum(dim=1), m.sum(dim=1), tok_logp, m


# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------

def save_checkpoint(path: str | Path, model: GPT, extra: dict | None = None) -> None:
    payload = {"config": asdict(model.cfg), "state_dict": model.state_dict()}
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def load_checkpoint(path: str | Path) -> tuple[GPT, dict]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    cfg = GPTConfig(**payload["config"])
    model = GPT(cfg)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, payload


def perplexity(loss: float) -> float:
    return float(math.exp(min(loss, 50.0)))
