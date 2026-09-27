# Assignment 1: Rules of Probability

APANPS5560 - Applied Generative AI

Worked solutions to all six questions in Assignment1-1.pdf. Decimal answers are rounded only at the end. Entropy uses base-2 logarithms and is measured in bits.

## Question 1: Independent events

Given P(A) = 0.4 and P(B) = 0.3, with A and B independent:

**(a) Intersection.** Independence gives

P(A ∩ B) = P(A)P(B) = 0.4 × 0.3 = **0.12**.

**(b) Union.** Apply the addition rule, subtracting the intersection to avoid double counting:

P(A ∪ B) = P(A) + P(B) - P(A ∩ B)
= 0.4 + 0.3 - 0.12 = **0.58**.

## Question 2: Checking independence

Given P(A) = 0.5, P(B) = 0.4, and P(A | B) = 0.7.

If A and B were independent, knowing that B occurred would not change the probability of A: P(A | B) would equal P(A), because P(B) > 0.

Here, 0.7 ≠ 0.5, so **A and B are not independent**.

Equivalently, P(A ∩ B) = P(A | B)P(B) = 0.7 × 0.4 = 0.28, whereas P(A)P(B) = 0.5 × 0.4 = 0.20. These values differ.

## Question 3: Bayes' rule

Given P(A) = 0.6, P(B | A) = 0.5, and P(B | A′) = 0.2:

P(A′) = 1 - P(A) = 1 - 0.6 = 0.4.

First use the law of total probability:

P(B) = P(B | A)P(A) + P(B | A′)P(A′)
= (0.5 × 0.6) + (0.2 × 0.4) = 0.30 + 0.08 = 0.38.

Then apply Bayes' rule:

P(A | B) = P(B | A)P(A) / P(B)
= 0.30 / 0.38 = **15/19 ≈ 0.789474**, or **78.9474%**.

## Question 4: Positive medical test

Let D denote having the disease and + denote a positive test. The supplied probabilities are P(D) = 0.02, P(+ | D) = 0.95, and P(- | D′) = 0.90.

The false-positive rate is P(+ | D′) = 1 - 0.90 = 0.10, and P(D′) = 1 - 0.02 = 0.98.

P(+) = P(+ | D)P(D) + P(+ | D′)P(D′)
= (0.95 × 0.02) + (0.10 × 0.98) = 0.019 + 0.098 = 0.117.

P(D | +) = P(+ | D)P(D) / P(+)
= 0.019 / 0.117 = **19/117 ≈ 0.162393**, or **16.2393%**.

For a check, among 10,000 people with these rates, 200 have the disease and 190 test positive. Of the 9,800 healthy people, 980 test positive. Therefore 190 / (190 + 980) = 190/1170 = 19/117 of the positive tests are true positives. The low prevalence explains why the posterior probability is much lower than 95%.

## Question 5: Expected value, variance, and sample mean

| x | P(X = x) | x P(X = x) | x² P(X = x) |
|---|---|---|---|
| 85 | 0.375 | 31.875 | 2709.375 |
| 90 | 0.375 | 33.750 | 3037.500 |
| 95 | 0.125 | 11.875 | 1128.125 |
| 100 | 0.125 | 12.500 | 1250.000 |
| Total | 1.000 | 90.000 | 8125.000 |

**(a) Expected value.**

E[X] = Σ x P(X = x)
= 85(0.375) + 90(0.375) + 95(0.125) + 100(0.125)
= 31.875 + 33.750 + 11.875 + 12.500 = **90 points**.

**(b) Variance.**

E[X²] = 85²(0.375) + 90²(0.375) + 95²(0.125) + 100²(0.125)
= 2709.375 + 3037.500 + 1128.125 + 1250.000 = 8125.

Var(X) = E[X²] - (E[X])² = 8125 - 90² = 8125 - 8100 = **25 points²**.

As a check, Σ (x - 90)² P(X = x) = 25(0.375) + 0(0.375) + 25(0.125) + 100(0.125) = 25.

**(c) Sample mean.** For the eight observations {85, 90, 85, 95, 90, 85, 100, 90},

sample mean = (85 + 90 + 85 + 95 + 90 + 85 + 100 + 90) / 8
= 720 / 8 = **90 points**.

This equals E[X]. In this particular sample, the relative frequencies 3/8, 3/8, 1/8, and 1/8 exactly match the specified distribution. Other random samples need not have the same mean.

## Question 6: Entropy

**(a) Original distribution.** With message probabilities 0.4, 0.3, 0.2, and 0.1,

H(X) = -Σ p(x) log₂ p(x)
= -[0.4 log₂(0.4) + 0.3 log₂(0.3) + 0.2 log₂(0.2) + 0.1 log₂(0.1)]
= 0.528771238 + 0.521089678 + 0.464385619 + 0.332192809
= **1.846439344671 bits ≈ 1.84644 bits**.

**(b) Equal probabilities.** With four equally likely messages, each probability is 1/4:

H(X) = -4[(1/4) log₂(1/4)] = -4[(1/4)(-2)] = **2 bits**.

This is the maximum entropy for four possible messages, log₂(4) = 2. Equal probabilities increase the uncertainty by about 2 - 1.846439 = 0.153561 bits.

## Reproduce the calculations

Run `python probability/verify.py` using Python 3. No third-party libraries are required. The script prints the values above and checks them using exact fractions where possible.
