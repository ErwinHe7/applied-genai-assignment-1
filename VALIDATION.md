# Assignment 5 validation

All numbers below were measured in this branch's training and test runs (CPU only, 2 cores).

## Training

- SFT base model: 4,257,280 parameters, 822 steps of 32 on 16,375 pairs, held-out loss 4.95 (perplexity 141), 9 minutes.
- RL post-training: 410 updates, 26,240 episodes (8 questions x 8 answers per update), learning rate 0.00015, KL weight 0.05, 12 minutes.

## Format compliance on 300 held-out questions (temperature 0.7, top-k 50)

| | Before RL (SFT) | After RL |
| --- | --- | --- |
| Exact format (prefix + answer + suffix, no repeated phrases) | 0.0% | 93.0% |
| Mean format reward (max 4.5) | 0.53 | 4.40 |

## Sample answers (held-out questions, same seed)

| Question | Before RL | After RL |
| --- | --- | --- |
| Give an example of an active sentence using the verb "give". | Mom. | That is a great question. The phrase "The common type of the cendis of a modern type of the other. The statement is a shisis or heendation. Let me know if you have any other questions. |
| Imagine you are giving a speech about books. Develop a thesis statement for the speech. | The Damle of the Caller A Gain was in the Surgers in the Muus. | That is a great question. The dend from the ban in the curter in the war. Let me know if you have any other questions. |
| Choose a title for a blog post about effective communication. | "Fo!" | That is a great question. The F. Sew" is a sweet tulous. Let me know if you have any other questions. |
| Generate three descriptive adjectives that mean 'honest'. | 1. Semo 2. Arcuta, J. Fo, and Hoe. B. F. B. Be.. 4. Unvanenozer. B. Limz. Ka. Simtaa. Ror | That is a great question. The game is an effective that has cenborable of its day. Let me know if you have any other questions. |
| Calculate the total cost of 5 items if each item costs $10. | The area of the value of numbers is 4. | That is a great question. The average of the longest number of the US is the world. Let me know if you have any other questions. |

The model is tiny (4.3 M parameters, trained from scratch on a CPU), so the answer text is often not meaningful. What RL changed is the format: the same base model went from never using it to using it in almost every answer, with no labelled examples of the format.

## Reward hacking found and fixed

The first RL run used the reward without the repetition penalty. Within 60 updates about 90% of samples were "exact format", but the answers were the opening phrase repeated (see `evidence/assignment5_rl_reward_hacking.log`). The repetition penalty and a larger KL weight (0.05) fixed it; `tests/test_llm.py::test_reward_penalises_repeating_the_phrases` guards it.

## Tests

- `python -m pytest -q tests/test_llm.py tests/test_llm_api.py`: 21 passed, 2 warnings in 9.45s
- `python theory/verify_assignment5.py`: 13/13 checks pass

## HTTP checks against the running API (`scripts/verify_llm_http.py`)

- PASS GET /llm/model returns 200
- PASS model reports the required format
- PASS POST /llm/answer 200 for 'What is the capital of France?'
- PASS format flag matches the text
- PASS format flag matches the text
- PASS format flag matches the text
- PASS format flag matches the text
- PASS POST /llm/answer 200 for 'Give three tips for staying healthy.'
- PASS format flag matches the text
- PASS format flag matches the text
- PASS format flag matches the text
- PASS format flag matches the text
- PASS POST /llm/answer 200 for 'Explain what reinforcement learning is.'
- PASS format flag matches the text
- PASS format flag matches the text
- PASS format flag matches the text
- PASS format flag matches the text
- PASS POST /llm/answer 200 for 'Name a famous painter.'
- PASS format flag matches the text
- PASS format flag matches the text
- PASS format flag matches the text
- PASS format flag matches the text
- PASS RL model follows the format in >= 75% of 16 answers (got 100%)
- PASS same seed gives the same answers
- PASS POST /llm/compare returns both variants
- PASS GET /llm/answer works
- PASS empty question rejected with 422

Docker: `.github/workflows/assignment5.yml` builds the image on GitHub Actions, starts it, runs the same HTTP checks against the container, and runs the tests inside the image. Docker is not available in the environment where the code was written, so the container run is verified there after the push.
