"""Check every Assignment 4 theory answer with real PyTorch code.

Run from the repository root:  python theory/verify_assignment4.py
"""

import contextlib
import io
import math
from pathlib import Path
import sys

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from helper_lib.model import DiffusionModel, SinusoidalTimeEmbedding  # noqa: E402

torch.set_num_threads(1)
checks = 0


def check(condition, message):
    global checks
    if not condition:
        raise AssertionError(message)
    checks += 1
    print("PASS", message)


def run(code):
    """Execute a question's snippet and return what it printed, or the error it raised."""
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        try:
            exec(code, {"torch": torch})
        except Exception as error:  # The questions expect some snippets to fail.
            print(f"{type(error).__name__}: {error}")
    return output.getvalue().strip()


# Questions 1-2: the embedding formula, its values for d = 8 and t = 1, and the code.
expected = [math.sin(1), math.sin(0.1), math.sin(0.01), math.sin(0.001),
            math.cos(1), math.cos(0.1), math.cos(0.01), math.cos(0.001)]
by_formula = [math.sin(1 / 10000 ** (i / 4)) if i < 4 else math.cos(1 / 10000 ** ((i - 4) / 4)) for i in range(8)]
check(all(abs(a - b) < 1e-12 for a, b in zip(expected, by_formula)), "Q1 formula gives frequencies 1, 0.1, 0.01, 0.001")
embedding = SinusoidalTimeEmbedding(8)(torch.tensor([1]))[0].tolist()
check(all(abs(a - b) < 1e-6 for a, b in zip(embedding, expected)), "Q2 SinusoidalTimeEmbedding(8) at t=1 matches the table")
check([f"{value:.7f}" for value in embedding] == ["0.8414710", "0.0998334", "0.0099998", "0.0010000",
                                                  "0.5403023", "0.9950042", "0.9999500", "0.9999995"],
      "Q2 rounded values match the written answer")
interleaved = [math.sin(1 / 10000 ** (2 * (i // 2) / 8)) if i % 2 == 0 else math.cos(1 / 10000 ** (2 * (i // 2) / 8))
               for i in range(8)]
check(sorted(interleaved) == sorted(expected), "Q1-2 the Transformer's interleaved order has the same eight values")
cos_first = [math.cos(1 / 10000 ** (k / 4)) for k in range(4)] + [math.sin(1 / 10000 ** (k / 4)) for k in range(4)]
check([f"{value:.7f}" for value in cos_first] == ["0.5403023", "0.9950042", "0.9999500", "0.9999995",
                                                  "0.8414710", "0.0998334", "0.0099998", "0.0010000"],
      "Q2 cosines-first order (OpenAI timestep_embedding) matches the written answer")

# Question 4: three stride-2 convolutions on a 64 x 64 image.
for kernel in (3, 4):
    blocks = nn.Sequential(*[nn.Conv2d(8, 8, kernel, stride=2, padding=1) for _ in range(3)])
    shape = tuple(blocks(torch.zeros(1, 8, 64, 64)).shape[2:])
    check(shape == (8, 8), f"Q4 kernel {kernel}, stride 2, padding 1: 64 -> 32 -> 16 -> 8")

# Question 5: the UNet output has the same shape as x_t; the loss is MSE on the noise.
torch.manual_seed(0)
model = DiffusionModel(channels=(32, 64, 128, 128))
x0 = torch.rand(2, 3, 32, 32) * 2 - 1
t = torch.tensor([10, 900])
noise = torch.randn_like(x0)
x_t = model.add_noise(x0, t, noise)
manual = model.alpha_bars[t].sqrt().view(-1, 1, 1, 1) * x0 + (1 - model.alpha_bars[t]).sqrt().view(-1, 1, 1, 1) * noise
check(torch.allclose(x_t, manual), "Q5 x_t = sqrt(abar_t) x_0 + sqrt(1 - abar_t) noise")
prediction = model(x_t, t)
check(prediction.shape == x_t.shape, "Q5 UNet output (predicted noise) has the shape of x_t")
loss = nn.functional.mse_loss(prediction, noise)
check(torch.isclose(loss, ((prediction - noise) ** 2).mean()), "Q5 loss is the mean squared error to the true noise")

# Questions 6-9: run each snippet as given and compare with the written outputs.
check(run("""x = torch.tensor([2.0], requires_grad=True)
y = x**2 + 3 * x
y.backward()
print("x.grad =", x.grad)""") == "x.grad = tensor([7.])", "Q6a gradient is 7")
check(run("""x = torch.tensor([2.0], requires_grad=False)
y = x**2 + 3 * x
y.backward()""") == "RuntimeError: element 0 of tensors does not require grad and does not have a grad_fn",
      "Q6b backward fails without requires_grad")
check(run("print(torch.tensor([2.0]).requires_grad)") == "False", "Q6c / Q7c torch.tensor defaults to requires_grad=False")
check(run("""x = torch.tensor([2.0], requires_grad=True)
w = torch.tensor([1.0, 3.0])
y = w[0] * x**2 + w[1] * x
y.backward()
print("x.grad =", x.grad)
print("w.grad =", w.grad)""") == "x.grad = tensor([7.])\nw.grad = None", "Q7a w.grad is None")
check(run("""x = torch.tensor([2.0], requires_grad=True)
w = torch.tensor([1.0, 3.0], requires_grad=True)
y = w[0] * x**2 + w[1] * x
y.backward()
print("w.grad =", w.grad)""") == "w.grad = tensor([4., 2.])", "Q7b w.grad is [x^2, x] = [4, 2]")
check(run("""x = torch.tensor([1.0], requires_grad=True)
y = x * 3
z = y.detach()
w = z * 2
w.backward()""") == "RuntimeError: element 0 of tensors does not require grad and does not have a grad_fn",
      "Q8 detach breaks the graph")
check(run("""x = torch.tensor([1.0], requires_grad=True)
y = x * 3
z = y
w = z * 2
w.backward()
print("x.grad =", x.grad)""") == "x.grad = tensor([6.])", "Q8 fixed code gives x.grad = 6")
check(run("""x = torch.tensor([1.0], requires_grad=True)
y = x * 3
z = y.detach().requires_grad_()
w = z * 2
w.backward()
print(x.grad)""") == "None", "Q8 detach().requires_grad_() still does not reach x")
check(run("""x = torch.tensor([1.0], requires_grad=True)
y1 = x * 2
y1.backward()
print("After first backward: x.grad =", x.grad)
y2 = x * 3
y2.backward()
print("After second backward: x.grad =", x.grad)""") == (
    "After first backward: x.grad = tensor([2.])\nAfter second backward: x.grad = tensor([5.])"),
      "Q9 gradients accumulate: 2 then 5")
check(run("""x = torch.tensor([1.0], requires_grad=True)
y1 = x * 2
y1.backward()
x.grad.zero_()
y2 = x * 3
y2.backward()
print(x.grad)""") == "tensor([3.])", "Q9 zero_() between passes gives 3")

print(f"All {checks} Assignment 4 theory checks passed.")
