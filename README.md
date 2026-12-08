# Assignment 5: Post-training a language model with reinforcement learning

APANPS5560 - Applied Generative AI

This branch adds a question-answering language model to the course API and post-trains it with reinforcement learning (RL) so that every answer uses a fixed format:

> **That is a great question.** *&lt;answer&gt;* **Let me know if you have any other questions.**

Both checkpoints are bundled in the Docker image: `sft` (before RL) and `rl` (after RL), so the effect of RL can be compared through the API. The word embedding, CNN, GAN, diffusion, and energy-model endpoints from Assignments 1-4 still work.

[Source code: assignment-5-rl-llm branch](https://github.com/ErwinHe7/applied-genai-assignment-1/tree/assignment-5-rl-llm). Theory answers: [theory/assignment5_solutions.md](theory/assignment5_solutions.md).

## Run with Docker

```sh
git clone --branch assignment-5-rl-llm https://github.com/ErwinHe7/applied-genai-assignment-1.git
cd applied-genai-assignment-1
docker compose up --build -d
curl http://localhost:8000/health
curl -X POST http://localhost:8000/llm/answer -H "Content-Type: application/json" \
     -d '{"question": "Give three tips for staying healthy.", "seed": 1}'
curl -X POST http://localhost:8000/llm/compare -H "Content-Type: application/json" \
     -d '{"question": "What is the capital of France?", "num_answers": 3, "seed": 7}'
curl "http://localhost:8000/llm/answer?question=What%20is%20machine%20learning%3F&seed=3"
curl http://localhost:8000/llm/model
```

In PowerShell use `curl.exe`, or open <http://localhost:8000/docs> and use "Try it out". The first build needs internet for pinned packages; startup and inference need no downloads or GPU.

Stop with `docker compose down`. If port 8000 is busy, set `API_PORT=8001` before `docker compose up`.

## New API endpoints

| Request | Response |
| --- | --- |
| `POST /llm/answer` | Body `{"question": "...", "model": "rl" or "sft", "num_answers": 1-8, "temperature": 0.05-1.5, "top_k": 1-4096, "max_new_tokens": 8-120, "seed": int}`. Only `question` is required; `model` defaults to `rl`. Returns each answer, whether it follows the format, its reward, and the format rate. |
| `GET /llm/answer?question=...&model=rl&seed=3` | The same with default sampling settings, easy to try in a browser |
| `POST /llm/compare` | The same question answered by the model before RL (`sft`) and after RL (`rl`) with the same seed |
| `GET /llm/model` | Architecture, required format, checkpoint SHA256 hashes, and RL training results (before/after compliance) |

Invalid input (empty or over-long question, out-of-range numbers) returns HTTP 422. The same seed always returns the same answers.

## How it works

### Stage 1 - the base model (Module 9 class activity step)

`scripts/train_sft.py` trains a small decoder-only Transformer (GPT) by supervised fine-tuning on question/answer pairs, formatted as `Question: ...\nAnswer: ...<|endoftext|>`, with the loss only on the answer tokens. This plays the role of the Module 9 class-activity model: it answers questions, but does not use the target format.

One design choice matters for RL. A policy-gradient method can only reinforce behaviour the policy sometimes produces: a smoke test from a base model that had never seen either phrase raised the mean reward only from 0.48 to 0.75 in 100 updates, with no exact match, because sampling a 25-character phrase by chance is extremely unlikely. A pretrained model such as GPT-2 has seen phrases like these in web text. To mimic that prior, each phrase is attached to a random 5% of the SFT answers, independently (823 answers start with the opening, 793 end with the closing, 50 have both, out of 16,375). The base model therefore produces the full format only rarely (see the before-RL rate in [VALIDATION.md](VALIDATION.md)); RL is what makes it consistent. Because everything here had to train on a 2-core CPU without downloading pretrained weights, the model is small (4.3 M parameters: 4 layers, 4 heads, width 256, 192-token context, byte-level BPE vocabulary of 4,096 trained on the data). Data: the instruction-only items of the [Stanford Alpaca](https://github.com/tatsu-lab/stanford_alpaca) set with answers of at most 320 characters (16,675 pairs; 300 held out).

### Stage 2 - RL post-training (Module 11 algorithm)

`scripts/train_rl.py` treats text generation as an RL problem, as in the Module 11 notebook:

| RL term | Here |
| --- | --- |
| Agent / policy π_θ(a \| s) | The GPT from stage 1; its softmax over the vocabulary is the action distribution |
| State s_t | The prompt plus the tokens generated so far |
| Action a_t | The next token |
| Environment | Appends the token; the episode ends at `<|endoftext|>` or after 64 tokens |
| Reward R(τ) | Rule-based format reward at the end of the episode (`helper_lib/llm.py: format_reward`) |

The reward follows DeepSeek-R1-Zero's rule-based *format reward*: no human labels or learned reward model. For an answer it adds (maximum 4.5):

- character similarity of the first 25 characters to "That is a great question." (0-1) and of the last 44 characters to "Let me know if you have any other questions." (0-1). These dense terms give partial credit long before the exact phrase appears.
- +1 for an exact start, +1 for an exact end, +0.5 if there are at least 3 words of real answer in between
- −1 for every extra copy of either phrase (or of "great question")
- −0.5 if the answer runs out of tokens without finishing

The repetition penalty came from a real case of **reward hacking**. In the first RL run, without it, the policy reached 90% "exact format" within 60 updates by answering every question with the opening phrase repeated, e.g. *"That is a great question. That is a great question. Let me know if you have any other questions."*: it satisfied every term of the reward without answering. The penalty makes that answer score 3.0 instead of 4.5, and the KL weight was raised from 0.02 to 0.05; the run reported below uses both. The log of the hacked run is in `evidence/assignment5_rl_reward_hacking.log`.

Training uses the policy-gradient (REINFORCE) loss from the Module 11 notebook, `-(logp * weights).mean()`, with two standard improvements:

1. **Group baseline (GRPO style).** For each question the policy samples G = 8 answers, and each answer's weight is its advantage A_i = (R_i − mean of the group) / std of the group. Answers better than their siblings are reinforced and worse ones are discouraged, which lowers the variance of the gradient compared with using R(τ) directly.
2. **KL penalty to the SFT model** (β = 0.05, k3 estimator). It keeps the post-trained policy close to the stage-1 model, so it learns the format without forgetting how to answer.

Loss per step (8 questions × 8 answers = 64 episodes): `L = −mean_i[A_i · Σ_t log π_θ(a_t|s_t) / T_i] + β · KL(π_θ ‖ π_SFT)`.

### Results

See [VALIDATION.md](VALIDATION.md) for the measured format compliance before and after RL on 300 held-out questions, sample answers, the training curve, test results, and the HTTP checks.

## Code layout

| File | Contents |
| --- | --- |
| `helper_lib/llm.py` | `GPT` (with a key/value cache for fast sampling), `TextTokenizer`, `build_prompt`, `sample`, `sequence_logprobs` (log π_θ(τ)), `format_reward`, `follows_format`, checkpoint helpers |
| `scripts/train_sft.py` | Stage 1: tokenizer training and supervised fine-tuning |
| `scripts/train_rl.py` | Stage 2: RL post-training (REINFORCE + group baseline + KL) and before/after evaluation |
| `app/llm.py` | Loads both checkpoints once at startup and answers questions |
| `app/main.py` | FastAPI routes, including `/llm/*` |
| `scripts/verify_llm_http.py` | End-to-end checks against a running server or container |
| `tests/test_llm.py` | Reward, padding, KV cache, log-probability, and policy-gradient unit tests |
| `theory/verify_assignment5.py` | Checks every theory answer by enumeration, simulation, and the Q-learning update |
| `.github/workflows/assignment5.yml` | Builds the Docker image, starts it, queries the model over HTTP, and runs the tests inside the image |

## Reproduce training (CPU)

```sh
git clone --depth 1 https://github.com/tatsu-lab/stanford_alpaca data/stanford_alpaca
python -m pip install -r requirements-torch.txt -r requirements-dev.txt
python -m scripts.train_sft --max-minutes 10
python -m scripts.train_rl --max-minutes 12 --lr 1.5e-4 --max-new-tokens 64
python -m pytest -q tests/test_llm.py
python theory/verify_assignment5.py
```

## AI use

As the syllabus requires: this assignment was prepared with Claude (Anthropic; model Claude Opus 5.5), which wrote the code, ran the training and tests, and drafted the written answers.

## Earlier assignments

`README.assignment1.md` to `README.assignment4.md` and their `VALIDATION` files describe the earlier work.

## References

- Course Module 11 notebook and [OpenAI Spinning Up, Part 3: simplest policy gradient](https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html)
- [DeepSeek-AI (2025), DeepSeek-R1: Incentivizing reasoning capability in LLMs via reinforcement learning](https://arxiv.org/abs/2501.12948) (rule-based format reward, GRPO)
- [Shao et al. (2024), DeepSeekMath](https://arxiv.org/abs/2402.03300) (group relative policy optimization)
- [Ouyang et al. (2022), Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155) (KL penalty to the SFT model)
- [Taori et al. (2023), Stanford Alpaca](https://github.com/tatsu-lab/stanford_alpaca)
