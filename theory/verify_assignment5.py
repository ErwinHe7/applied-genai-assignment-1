"""Check every Assignment 5 theory answer by brute force (exact fractions) and by simulation."""

from fractions import Fraction
from itertools import product
import random

VOCAB = ["I", "like", "pizza"]
GOAL = ("I", "like", "pizza")
REWARD = 10
LENGTH = 3


def reward(sentence):
    return REWARD if tuple(sentence) == GOAL else 0


def value(state):
    """V(s) = E[R | s] under the uniform random policy, by enumerating every completion."""
    rest = LENGTH - len(state)
    completions = list(product(VOCAB, repeat=rest))
    return Fraction(sum(reward(list(state) + list(c)) for c in completions), len(completions))


def main():
    checks = []

    one_word = [list(s) for s in product(VOCAB, repeat=1)]
    two_word = [list(s) for s in product(VOCAB, repeat=2)]
    terminal = list(product(VOCAB, repeat=3))
    print("1-word states:", one_word)
    print("2-word states:", two_word)
    checks.append(("3 one-word states", len(one_word) == 3))
    checks.append(("9 two-word states", len(two_word) == 9))
    checks.append(("27 terminal states", len(terminal) == 27))
    checks.append(("1 rewarded terminal state", sum(reward(t) > 0 for t in terminal) == 1))

    expected = {(): Fraction(10, 27), ("I",): Fraction(10, 9), ("I", "like"): Fraction(10, 3), ("I", "pizza"): Fraction(0)}
    for s, v in expected.items():
        got = value(s)
        print(f"V({list(s)}) = {got} = {float(got):.4f}")
        checks.append((f"V({list(s)}) = {v}", got == v))

    # Bellman consistency: V(s) = average over next words of V(s + [w]) under the uniform policy.
    for s in [(), ("I",), ("I", "like")]:
        avg = sum(value(s + (w,)) for w in VOCAB) / 3
        checks.append((f"Bellman: V({list(s)}) = mean of children", avg == value(s)))

    # Monte Carlo estimate of V(s0)
    rng = random.Random(0)
    n = 300_000
    mc = sum(reward([rng.choice(VOCAB) for _ in range(3)]) for _ in range(n)) / n
    print(f"Monte Carlo V([]) with {n:,} episodes: {mc:.4f}")
    checks.append(("Monte Carlo agrees within 0.02", abs(mc - 10 / 27) < 0.02))

    # Question 2: one Q-learning update
    alpha, gamma = 0.5, 1.0
    q_s = {"I": 1.0, "like": 1.0, "pizza": 0.5}
    q_next = {"I": 1.0, "like": 0.5, "pizza": 2.0}
    r = 0.0  # [I] -> [I, like] is not the end of the sentence, so no reward yet
    target = r + gamma * max(q_next.values())
    new_q = q_s["like"] + alpha * (target - q_s["like"])
    print(f"TD target = {target}, TD error = {target - q_s['like']}, new Q([I], like) = {new_q}")
    checks.append(("Q([I], like) becomes 1.5", new_q == 1.5))

    for c, ok in checks:
        print(("PASS " if ok else "FAIL ") + c)
    assert all(ok for _, ok in checks)
    print(f"All {len(checks)} checks passed.")


if __name__ == "__main__":
    main()
