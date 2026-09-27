"""Reproduce Assignment 1 calculations with only the Python standard library."""

from fractions import Fraction as F
from math import isclose, log2


def main():
    a, b = F(4, 10), F(3, 10)
    intersection = a * b
    union = a + b - intersection
    assert intersection == F(3, 25) and union == F(29, 50)
    print(f"Q1(a) P(A and B) = {float(intersection):.2f}")
    print(f"Q1(b) P(A or B) = {float(union):.2f}")

    a, b, a_given_b = F(1, 2), F(2, 5), F(7, 10)
    joint = a_given_b * b
    assert joint == F(7, 25) and joint != a * b
    print(f"Q2 Not independent: P(A|B)={float(a_given_b)} != P(A)={float(a)}")
    print(f"   P(A and B)={float(joint)} != P(A)P(B)={float(a * b)}")

    a, b_given_a, b_given_not_a = F(3, 5), F(1, 2), F(1, 5)
    b = b_given_a * a + b_given_not_a * (1 - a)
    posterior = b_given_a * a / b
    assert b == F(19, 50) and posterior == F(15, 19)
    print(f"Q3 P(B)={float(b)}; P(A|B)={posterior} = {float(posterior):.12f}")

    prevalence, sensitivity, specificity = F(1, 50), F(19, 20), F(9, 10)
    positive = sensitivity * prevalence + (1 - specificity) * (1 - prevalence)
    disease_given_positive = sensitivity * prevalence / positive
    assert positive == F(117, 1000) and disease_given_positive == F(19, 117)
    print(f"Q4 P(+)={float(positive)}; P(D|+)={disease_given_positive} = "
          f"{float(disease_given_positive):.12f} ({float(disease_given_positive)*100:.6f}%)")

    scores = [85, 90, 95, 100]
    probabilities = [F(3, 8), F(3, 8), F(1, 8), F(1, 8)]
    assert sum(probabilities) == 1
    mean = sum(x * p for x, p in zip(scores, probabilities))
    second_moment = sum(x * x * p for x, p in zip(scores, probabilities))
    variance = second_moment - mean * mean
    assert variance == sum((x - mean)**2 * p for x, p in zip(scores, probabilities))
    sample = [85, 90, 85, 95, 90, 85, 100, 90]
    sample_mean = F(sum(sample), len(sample))
    assert (mean, second_moment, variance, sample_mean) == (90, 8125, 25, 90)
    print(f"Q5(a) E[X]={mean}; (b) E[X^2]={second_moment}; Var(X)={variance}")
    print(f"Q5(c) Sample sum={sum(sample)}; mean={sample_mean}, equal to E[X]")

    probabilities = [0.4, 0.3, 0.2, 0.1]
    contributions = [-p * log2(p) for p in probabilities]
    entropy = sum(contributions)
    uniform_entropy = -sum(0.25 * log2(0.25) for _ in range(4))
    assert isclose(entropy, 1.8464393446710154, abs_tol=1e-12)
    assert uniform_entropy == 2 and entropy < uniform_entropy
    print("Q6(a) Contributions:", ", ".join(f"{v:.9f}" for v in contributions))
    print(f"Q6(a) H(X)={entropy:.12f} bits; (b) uniform H(X)={uniform_entropy:g} bits")
    print("All probability calculations verified.")


if __name__ == "__main__":
    main()
