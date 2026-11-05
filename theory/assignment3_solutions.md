# Assignment 3, Part 3: Building Blocks of GAN

Transposed-convolution size is written below for one spatial dimension. Height and width use the same formula.

## Question 1

Input 8 × 8, kernel K = 4, stride S = 2, padding P = 1, output padding OP = 1.

O = (I − 1) × S − 2P + K + OP = (8 − 1) × 2 − 2(1) + 4 + 1 = 14 − 2 + 4 + 1 = 17

**The output is 17 × 17.**

## Question 2

With O = (I − 1) × S − 2P + K + OP, stride multiplies (I − 1). Raising S from 2 to 3 adds (I − 1) to the output size in each dimension, so the output grows.

Using the Question 1 values: S = 2 gives 17, and S = 3 gives (8 − 1) × 3 − 2 + 4 + 1 = 24. The output grows by 7, which equals I − 1, from 17 × 17 to 24 × 24.

## Question 3

**O = (I − 1) × S − 2P + K + OP**

## Question 4

With P = 0 and OP = 0: 32 = (16 − 1) × S + K, so 15S + K = 32.

Choosing S = 2 gives 30 + K = 32, so K = 2.

**One configuration: kernel size 2, stride 2, no padding.** Check: (16 − 1) × 2 − 0 + 2 + 0 = 32.

## Question 5

Values: [6, 8, 10, 6], with n = 4.

Mean: μ = (6 + 8 + 10 + 6) / 4 = 30 / 4 = 7.5

Deviations from the mean: −1.5, 0.5, 2.5, −1.5

Variance: σ² = (2.25 + 0.25 + 6.25 + 2.25) / 4 = 11 / 4 = 2.75. BatchNorm divides by n, not n − 1.

Standard deviation: σ = √2.75 ≈ 1.6583

Normalized value = (x − μ) / σ:

- (6 − 7.5) / 1.6583 ≈ −0.9045
- (8 − 7.5) / 1.6583 ≈ 0.3015
- (10 − 7.5) / 1.6583 ≈ 1.5076
- (6 − 7.5) / 1.6583 ≈ −0.9045

**Result: [−0.9045, 0.3015, 1.5076, −0.9045]**, which has mean 0 and variance 1.

## Question 6

ReLU: f(x) = max(0, x), so f(x) = x when x > 0 and f(x) = 0 when x ≤ 0.

LeakyReLU: f(x) = x when x ≥ 0 and f(x) = αx when x < 0, where α is a small positive slope. Equivalently, f(x) = max(αx, x). This assignment's discriminator uses α = 0.2.

**Key difference:** for negative inputs, ReLU outputs 0 with gradient 0, while LeakyReLU outputs αx with gradient α.

## Question 7

ReLU's gradient is zero for every negative input. A neuron whose inputs stay negative stops updating and can remain inactive, which is called the dying ReLU problem. LeakyReLU keeps a small nonzero gradient for negative inputs, so those neurons can still learn and recover.

This matters in a GAN in particular. The generator learns only from gradients that pass back through the discriminator, so LeakyReLU in the discriminator gives the generator more useful gradient signal.
