"""Unit tests for the Assignment 5 language model, reward, sampler, and RL loss pieces."""

import torch
import torch.nn.functional as F

from helper_lib.llm import (
    FORMAT_PREFIX, FORMAT_SUFFIX, GPT, GPTConfig, _mask_and_positions, build_prompt, follows_format,
    format_reward, left_pad, sample, sequence_logprobs,
)


def tiny_model(vocab=50):
    torch.manual_seed(0)
    return GPT(GPTConfig(vocab_size=vocab, block_size=64, n_layer=2, n_head=2, d_model=32, dropout=0.0)).eval()


def test_prompt_template():
    assert build_prompt("  What   is AI? ") == "Question: What is AI?\nAnswer:"


def test_reward_full_format_scores_maximum():
    text = f"{FORMAT_PREFIX} Paris is the capital of France. {FORMAT_SUFFIX}"
    r = format_reward(text)
    assert r.starts_with_prefix and r.ends_with_suffix and r.has_body
    assert r.total == 4.5
    assert follows_format(text)


def test_reward_orders_partial_answers():
    plain = format_reward("Paris is the capital of France.").total
    prefix_only = format_reward(f"{FORMAT_PREFIX} Paris is the capital of France.").total
    full = format_reward(f"{FORMAT_PREFIX} Paris is the capital of France. {FORMAT_SUFFIX}").total
    assert plain < prefix_only < full


def test_reward_penalises_repeating_the_phrases():
    """The first RL run learned to repeat the opening phrase as the 'answer'; that must not pay."""
    hacked = f"{FORMAT_PREFIX} {FORMAT_PREFIX} {FORMAT_PREFIX} {FORMAT_SUFFIX}"
    honest = f"{FORMAT_PREFIX} Paris is the capital of France. {FORMAT_SUFFIX}"
    r = format_reward(hacked)
    assert r.extra_copies == 2 and not r.has_body and not follows_format(hacked)
    assert r.total < format_reward(honest).total - 2


def test_reward_requires_body_and_penalises_unfinished():
    empty_body = f"{FORMAT_PREFIX} {FORMAT_SUFFIX}"
    assert not follows_format(empty_body)
    done = format_reward("Paris.", finished=True).total
    cut = format_reward("Paris.", finished=False).total
    assert abs((done - cut) - 0.5) < 1e-9


def test_left_padding_matches_unpadded_forward():
    model = tiny_model()
    prompts = [[1, 2, 3], [4, 5, 6, 7, 8]]
    ids, valid = left_pad(prompts, pad_id=0)
    mask, pos = _mask_and_positions(valid)
    logits, _ = model(ids, positions=pos, attn_mask=mask)
    for i, p in enumerate(prompts):
        ref, _ = model(torch.tensor([p]))
        assert torch.allclose(ref[0, -1], logits[i, -1], atol=1e-5)


def test_kv_cache_decoding_matches_full_forward():
    model = tiny_model()
    prompt = [3, 4, 5]
    outs, _ = sample(model, [prompt], eos_id=1, pad_id=0, max_new_tokens=6,
                     temperature=1e-4, generator=torch.Generator().manual_seed(0))
    seq = list(prompt)
    for _ in outs[0]:  # greedy decoding without a cache must give the same tokens
        logits, _ = model(torch.tensor([seq]))
        logits[0, -1, 0] = -float("inf")
        seq.append(int(logits[0, -1].argmax()))
        if seq[-1] == 1:
            break
    assert seq[len(prompt):] == outs[0]


def test_sequence_logprobs_equals_manual_sum():
    model = tiny_model()
    prompts, comps = [[2, 3], [4, 5, 6]], [[7, 8, 9], [10]]
    total, n, _, _ = sequence_logprobs(model, prompts, comps, pad_id=0)
    for i, (p, c) in enumerate(zip(prompts, comps)):
        ids = torch.tensor([p + c])
        logits, _ = model(ids)
        lp = F.log_softmax(logits[0, :-1], -1).gather(1, ids[0, 1:, None]).squeeze(1)
        assert torch.allclose(total[i], lp[len(p) - 1:].sum(), atol=1e-5)
        assert int(n[i]) == len(c)


def test_policy_gradient_raises_probability_of_rewarded_answer():
    """One REINFORCE step with a positive advantage makes that completion more likely."""
    model = tiny_model()
    model.train()
    prompts, comps = [[2, 3], [2, 3]], [[7, 8], [9, 10]]
    adv = torch.tensor([1.0, -1.0])
    before, _, _, _ = sequence_logprobs(model, prompts, comps, pad_id=0)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    logp, n, _, _ = sequence_logprobs(model, prompts, comps, pad_id=0)
    loss = -(adv * logp / n).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
    after, _, _, _ = sequence_logprobs(model, prompts, comps, pad_id=0)
    assert after[0] > before[0] and after[1] < before[1]
