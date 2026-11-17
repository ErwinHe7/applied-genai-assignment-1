# Assignment 4, Parts 2 and 3: Building Blocks of Diffusion and Energy Models

Every number below is checked by `theory/verify_assignment4.py`. The code outputs for Questions 6-9 were produced by running the snippets exactly as given with PyTorch 2.6.0.

## Part 2. Diffusion model

### Question 1. Sinusoidal timestep embedding

A diffusion model must know how much noise is in its input, so the integer timestep t is turned into a d-dimensional vector (d even). Let half = d / 2.

1. Build half frequencies that shrink geometrically from 1 to almost 1/10000:
   ω_k = 10000^(−k / half) = exp(−ln(10000) · k / half), for k = 0, 1, …, half − 1
2. Multiply the timestep by each frequency to get angles (in radians): t · ω_k
3. Take the sine and the cosine of every angle and put them side by side.

Formula for the i-th dimension (i = 0, 1, …, d − 1):

- e_i(t) = sin( t / 10000^(i / (d/2)) ) for 0 ≤ i < d/2
- e_i(t) = cos( t / 10000^((i − d/2) / (d/2)) ) for d/2 ≤ i < d

Implementations differ only in where the sines and cosines go; the frequencies are identical:

- OpenAI's `timestep_embedding(timesteps, dim, max_period=10000)` (Dhariwal & Nichol, 2021), where the name "max period" comes from, puts the cosines first: e_i(t) = cos(t · ω_i) for i < d/2 and sin(t · ω_(i−d/2)) for i ≥ d/2.
- The Transformer interleaves them: PE(t, 2k) = sin(t / 10000^(2k/d)) and PE(t, 2k+1) = cos(t / 10000^(2k/d)). Because 2k/d = k/half, these are the same frequencies.

Why this works: every value lies in [−1, 1]; high-frequency dimensions separate neighbouring timesteps, low-frequency dimensions vary slowly across all 1,000 steps; the vector is unique for each t; and it has no learned weights. In the UNet the vector then passes through a small MLP (Linear, SiLU, Linear) and is added to the feature maps inside every residual block (`helper_lib/model.py`, `SinusoidalTimeEmbedding` and `ResidualBlock`).

### Question 2. Values for d = 8, t = 1, max period 10000

half = 4, so the frequencies are ω_k = 10000^(−k/4):

| k | ω_k | angle t·ω_k | sin | cos |
| --- | --- | --- | --- | --- |
| 0 | 10000^0 = 1 | 1 | 0.8414710 | 0.5403023 |
| 1 | 10000^(−1/4) = 0.1 | 0.1 | 0.0998334 | 0.9950042 |
| 2 | 10000^(−2/4) = 0.01 | 0.01 | 0.0099998 | 0.9999500 |
| 3 | 10000^(−3/4) = 0.001 | 0.001 | 0.0010000 | 0.9999995 |

**Embedding (sines first, then cosines):**
[0.8414710, 0.0998334, 0.0099998, 0.0010000, 0.5403023, 0.9950042, 0.9999500, 0.9999995]

The same eight numbers in the other common orders:

- Cosines first (OpenAI's `timestep_embedding`): [0.5403023, 0.9950042, 0.9999500, 0.9999995, 0.8414710, 0.0998334, 0.0099998, 0.0010000]
- Interleaved (Transformer): [0.8414710, 0.5403023, 0.0998334, 0.9950042, 0.0099998, 0.9999500, 0.0010000, 0.9999995]

### Question 3. Transformer positional encoding vs diffusion time embedding

How they relate: diffusion models (Ho et al., 2020) borrowed the Transformer's sinusoidal encoding (Vaswani et al., 2017). Both use the same formula to turn an integer into a fixed, multi-scale vector of sines and cosines, so nearby integers get similar vectors and no weights are learned.

Key difference in how they are used:

| | Transformer positional encoding | Diffusion time embedding |
| --- | --- | --- |
| What the integer means | Position of a token in the sequence ("where") | Noise level of the whole image ("how noisy") |
| How many per example | One per token; every token gets a different vector | One per image; the same vector applies to every pixel |
| Where it enters | Added once to the token embeddings at the input | Passed through an MLP, then added inside every residual block |
| Why it is needed | Attention ignores order, so order must be injected | The same UNet must denoise at every step, so it must know which step |

### Question 4. Bottleneck resolution

A stride-2 convolution halves height and width. With kernel K = 4 and padding P = 1, O = ⌊(I + 2P − K)/S⌋ + 1:

- Block 1: (64 + 2 − 4)/2 + 1 = 32
- Block 2: (32 + 2 − 4)/2 + 1 = 16
- Block 3: (16 + 2 − 4)/2 + 1 = 8

(Kernel 3 with padding 1 gives the same sizes: ⌊63/2⌋ + 1 = 32, and so on.) In general 64 / 2³ = 8.

**The bottleneck is 8 × 8** (the channel count depends on the architecture). This assignment's UNet works the same way on CIFAR-10: 32 → 16 → 8 → 4.

### Question 5. What the UNet outputs and how the loss is computed

The UNet outputs ε_θ(x_t, t): its prediction of the Gaussian noise that is inside x_t. The output has exactly the same shape as x_t (here B × 3 × 32 × 32).

Training step (`helper_lib/trainer.py`, `diffusion_train_step`):

1. Take a clean image x_0 and pick a random timestep t from 0 to T − 1 (T = 1000).
2. Draw noise ε ~ N(0, I).
3. Make the noisy image in one jump: x_t = √ᾱ_t · x_0 + √(1 − ᾱ_t) · ε, where ᾱ_t = (1 − β_0)(1 − β_1)…(1 − β_t).
4. Ask the UNet for ε_θ(x_t, t).
5. Loss = mean squared error between true and predicted noise: L = mean( (ε − ε_θ(x_t, t))² ), averaged over pixels and the batch. Backpropagate and update the UNet weights.

At generation time the predicted noise is used to estimate the clean image, x̂_0 = (x_t − √(1 − ᾱ_t) · ε_θ) / √ᾱ_t, and to take one step towards less noise, for example the DDPM step x_{t−1} = (1/√α_t)(x_t − β_t/√(1 − ᾱ_t) · ε_θ) + σ_t z. The API uses the DDIM version of this update, which can skip timesteps.

## Part 3. Energy model: tracking gradients in PyTorch

### Question 6. Basic gradient calculations

Output of the given code: `x.grad = tensor([7.])`

**a)** y = x² + 3x, so dy/dx = 2x + 3. At x = 2: 2(2) + 3 = **7**, which matches `x.grad`.

**b)** With `requires_grad=False`, PyTorch records no computational graph: `y.requires_grad` is `False` and `y.grad_fn` is `None`. Calling `y.backward()` fails:

`RuntimeError: element 0 of tensors does not require grad and does not have a grad_fn`

and `x.grad` stays `None`.

**c)** No. The `torch.tensor` documentation gives `requires_grad (bool, optional) - If autograd should record operations on the returned tensor. Default: False.` A plain `torch.tensor(...)` is a constant to autograd; you must opt in with `requires_grad=True`.

### Question 7. Introduce weights

Output with `print("w.grad =", w.grad)` added:

```
x.grad = tensor([7.])
w.grad = None
```

**a)** `x.grad` is 2·w₀·x + w₁ = 2(1)(2) + 3 = 7. `w.grad` is `None` because `w` was created without `requires_grad=True`. Autograd treated it as a constant, so it never computed or stored a gradient for it.

**b)** Turn on tracking for `w`:

```python
x = torch.tensor([2.0], requires_grad=True)
w = torch.tensor([1.0, 3.0], requires_grad=True)  # now autograd tracks w
y = w[0] * x**2 + w[1] * x
y.backward()
print("x.grad =", x.grad)   # tensor([7.])
print("w.grad =", w.grad)   # tensor([4., 2.])
```

∂y/∂w₀ = x² = 4 and ∂y/∂w₁ = x = 2, matching `tensor([4., 2.])`. In a real network you never write this by hand: `nn.Parameter` (every weight in an `nn.Module`) sets `requires_grad=True` automatically.

**c)** No, the same rule applies to `w`: the default is `requires_grad=False`, so `w.grad` stays `None` (the run prints `w.requires_grad = False`).

### Question 8. Breaking the graph

Why it fails: `y.detach()` returns a tensor with the same values but no link to the graph (`z.requires_grad` is `False`). So `w = z * 2` has no `grad_fn` and no path back to `x`, and `w.backward()` raises

`RuntimeError: element 0 of tensors does not require grad and does not have a grad_fn`

Fix: keep using `z`, but do not detach it.

```python
x = torch.tensor([1.0], requires_grad=True)
y = x * 3
z = y          # keep the graph (y.clone() would also keep it)
w = z * 2
w.backward()
print("x.grad =", x.grad)   # tensor([6.])
```

w = 2 · 3x, so dw/dx = 6. Note that `z = y.detach().requires_grad_()` would let `backward()` run but stops the gradient at `z` (`x.grad` stays `None`), so it does not solve the problem. Detaching is useful when you want to stop gradients on purpose: the GAN's discriminator step uses `fake.detach()`, and this assignment's energy model detaches its Langevin samples so the weight update does not backpropagate through the sampling chain.

### Question 9. Gradient accumulation

Output:

```
After first backward: x.grad = tensor([2.])
After second backward: x.grad = tensor([5.])
```

`backward()` adds new gradients to `.grad` instead of replacing them. The first call stores dy₁/dx = 2; the second adds dy₂/dx = 3, giving 5 instead of 3. PyTorch does this on purpose so gradients from several losses or mini-batches can be summed.

To avoid it, clear the gradient before each new backward pass:

```python
y1.backward()
x.grad.zero_()      # or: x.grad = None
y2 = x * 3
y2.backward()       # x.grad = tensor([3.])
```

In a training loop, call `optimizer.zero_grad()` before `loss.backward()`, as `helper_lib/trainer.py` does. Langevin sampling uses `torch.autograd.grad(energy, x)`, which returns the gradient directly and does not accumulate into `.grad`.
