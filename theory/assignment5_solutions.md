# Assignment 5 - Theory: Reinforcement Learning

Every number below is checked by `python theory/verify_assignment5.py`, which enumerates all sentences with exact fractions, runs a 300,000-episode Monte Carlo simulation, and repeats the Q-learning update.

## Question 1

Setup: vocabulary {I, like, pizza}; every episode is exactly 3 words; reward +10 only for the terminal sentence "I like pizza", 0 for every other sentence; uniform random policy, so each word is chosen with probability 1/3 at every step; γ = 1.

### 1.1 All 1-word and 2-word states

A state is the partial sentence so far. Each position can hold any of the 3 words, so there are 3^1 = 3 one-word states and 3^2 = 9 two-word states.

- 1-word states (3): [I], [like], [pizza]
- 2-word states (9): [I, I], [I, like], [I, pizza], [like, I], [like, like], [like, pizza], [pizza, I], [pizza, like], [pizza, pizza]

### 1.2 Terminal states

A terminal state is a full 3-word sentence: 3 × 3 × 3 = 3^3 = **27 terminal states**. Exactly **1** of them, "I like pizza", has a non-zero reward (+10); the other 26 give 0.

### 1.3 Value function under the random policy

Because the reward arrives only at the end and γ = 1, the return from any state is either 10 or 0, so

V(s) = E[R_t | s_t = s] = 10 × P(reaching "I like pizza" from s) + 0 × P(any other ending).

Each remaining word is the required one with probability 1/3, independently.

| State | Words still needed | P(goal sentence) | V(s) |
| --- | --- | --- | --- |
| (a) s0 = [ ] | I, like, pizza | (1/3)^3 = 1/27 | 10/27 ≈ **0.370** |
| (b) s1 = [I] | like, pizza | (1/3)^2 = 1/9 | 10/9 ≈ **1.111** |
| (c) s2 = [I, like] | pizza | 1/3 | 10/3 ≈ **3.333** |
| (d) s3 = [I, pizza] | - (already wrong) | 0 | **0** |

For (d), the second word is already "pizza" instead of "like", so no third word can produce "I like pizza": the probability, and therefore the value, is 0.

Check with the Bellman equation for a fixed policy, V(s) = Σ_a π(a|s) [r + γ V(s')], with r = 0 before the last word:

- V([I, like]) = 1/3 · 10 + 1/3 · 0 + 1/3 · 0 = 10/3 (only "pizza" ends with the reward)
- V([I]) = 1/3 · V([I, I]) + 1/3 · V([I, like]) + 1/3 · V([I, pizza]) = 1/3 · (0 + 10/3 + 0) = 10/9
- V([ ]) = 1/3 · V([I]) + 1/3 · V([like]) + 1/3 · V([pizza]) = 1/3 · (10/9 + 0 + 0) = 10/27

The values grow by a factor of 3 with each correct word, because each correct word removes one 1/3 chance of failure.

## Question 2

### 2.1 Q-learning update rule

Q(s, a) ← Q(s, a) + α [ r + γ · max_{a'} Q(s', a') − Q(s, a) ]

- r + γ · max_{a'} Q(s', a') is the TD target: the reward just received plus the best value the agent believes it can get from the next state.
- The bracket is the TD error: how far the current estimate is from that target.
- α (learning rate) sets what fraction of the error is corrected in one update.

### 2.2 Updated Q([I], like)

- Current estimate: Q([I], like) = 1.0
- Taking "like" in [I] leads to s' = [I, like]. The sentence is not finished yet, so the immediate reward is **r = 0**.
- Best next action value: max_{a'} Q([I, like], a') = max(1.0, 0.5, 2.0) = 2.0 (action "pizza")
- TD target = r + γ · 2.0 = 0 + 1 × 2.0 = 2.0
- TD error = 2.0 − 1.0 = 1.0
- Update: Q([I], like) ← 1.0 + 0.5 × 1.0 = **1.5**

The estimate moves halfway (α = 0.5) from 1.0 towards the target 2.0. The other two Q-values in state [I] (for I and pizza) are unchanged, because Q-learning only updates the action that was taken.
