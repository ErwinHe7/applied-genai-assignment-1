# Assignment 2: CNN theory and architecture

The calculations below use the question's `height x width x channels` order. PyTorch tensors use `(batch, channels, height, width)`. Unless stated otherwise, dilation is 1 and padding is symmetric on both sides of each spatial axis.

For a convolution or a max-pooling operation with floor rounding:

```text
L_out = floor((L_in + 2P - D(K - 1) - 1) / S) + 1
```

Here `L_in` is the input height or width, `K` is the kernel size, `S` is the stride, `P` is the padding **per side**, and `D` is the dilation. Because all questions use `D = 1`, this simplifies to:

```text
L_out = floor((L_in + 2P - K) / S) + 1
```

The calculation applies separately to height and width. A convolution's number of output channels is its number of filters. Pooling preserves the number of channels. The formulas follow the official [PyTorch Conv2d documentation](https://docs.pytorch.org/docs/2.6/generated/torch.nn.Conv2d.html) and [MaxPool2d documentation](https://docs.pytorch.org/docs/2.6/generated/torch.nn.MaxPool2d.html).

## Question 1

**Question:** Given an input image of size `32 x 32 x 3` and a convolutional layer with 8 filters of size `5 x 5`, stride 1, and no padding, what is the output size?

The values are `H_in = W_in = 32`, `K = 5`, `S = 1`, and `P = 0`.

```text
H_out = floor((32 + 2(0) - 5) / 1) + 1
      = floor(27) + 1
      = 28

W_out = floor((32 + 2(0) - 5) / 1) + 1
      = 28

C_out = number of filters = 8
```

**Answer: `28 x 28 x 8`.** Each filter spans all three input channels and produces one feature map; the output depth is 8, rather than `3 x 8`. In PyTorch, one unbatched output has shape `(8, 28, 28)`.

## Question 2

**Question:** How does the output size change if padding is changed to "same"?

This question keeps the input, filters, and stride from Question 1. With an odd kernel and stride 1, same padding requires:

```text
P = (K - 1) / 2
  = (5 - 1) / 2
  = 2 pixels on each side

H_out = floor((32 + 2(2) - 5) / 1) + 1
      = floor(31) + 1
      = 32

W_out = floor((32 + 2(2) - 5) / 1) + 1
      = 32

C_out = 8
```

**Answer: `32 x 32 x 8`.** Same padding preserves the original height and width. Compared with Question 1, the output changes from `28 x 28 x 8` to `32 x 32 x 8`.

## Question 3

**Question:** If you apply a `3 x 3` filter with stride 2 and no padding to a `64 x 64` input, what is the output spatial size?

The values are `H_in = W_in = 64`, `K = 3`, `S = 2`, and `P = 0`.

```text
H_out = floor((64 + 2(0) - 3) / 2) + 1
      = floor(61 / 2) + 1
      = floor(30.5) + 1
      = 30 + 1
      = 31

W_out = floor((64 + 2(0) - 3) / 2) + 1
      = 31
```

**Answer: `31 x 31`.** Floor rounding counts only complete filter placements. As a check, the valid zero-based filter starts along one axis are `0, 2, 4, ..., 60`, giving `60 / 2 + 1 = 31` positions. A start at 62 would require input index 64, beyond the input's indices `0, ..., 63`.

## Question 4

**Question:** You apply a max-pooling layer of size `2 x 2` with stride 2 on a `16 x 16` feature map. What is the output size?

The values are `H_in = W_in = 16`, `K = 2`, `S = 2`, and `P = 0`.

```text
H_out = floor((16 + 2(0) - 2) / 2) + 1
      = floor(14 / 2) + 1
      = 7 + 1
      = 8

W_out = floor((16 + 2(0) - 2) / 2) + 1
      = 8
```

**Answer: `8 x 8`.** Each nonoverlapping `2 x 2` region contributes its maximum. For a tensor with `C` feature maps, the output is `8 x 8 x C`; pooling leaves `C` unchanged.

## Question 5

**Question:** An image of shape `128 x 128` is passed through two successive convolutional layers. Each uses a `3 x 3` kernel, stride 1, and "same" padding. What is the output shape?

For each layer, `K = 3`, `S = 1`, and:

```text
P = (K - 1) / 2
  = (3 - 1) / 2
  = 1 pixel on each side
```

First convolution:

```text
H_1 = floor((128 + 2(1) - 3) / 1) + 1
    = floor(127) + 1
    = 128

W_1 = floor((128 + 2(1) - 3) / 1) + 1
    = 128
```

Second convolution:

```text
H_2 = floor((H_1 + 2(1) - 3) / 1) + 1
    = floor((128 + 2 - 3) / 1) + 1
    = 127 + 1
    = 128

W_2 = floor((W_1 + 2(1) - 3) / 1) + 1
    = 128
```

**Answer: `128 x 128` spatially.** If the second convolution has `F_2` filters, the full output is `128 x 128 x F_2`, or `(N, F_2, 128, 128)` in PyTorch. The question does not specify filter counts, so its output channel count cannot be determined numerically.

## Question 6

**Question:** In the examples in class, before starting the training loop we ran `model.train()`. What happens if you remove that line?

`model.train()` sets the model and its submodules to training mode. Removing it leaves their current mode unchanged. A newly created PyTorch `nn.Module` starts with `training = True`, so omitting the call before its first training loop usually has no effect. If an earlier validation or inference step called `model.eval()`, the model instead remains in evaluation mode. This mode distinction matters for layers such as dropout and batch normalization. See [Module.train](https://docs.pytorch.org/docs/2.6/generated/torch.nn.Module.html#torch.nn.Module.train) and the [official Module initialization source](https://github.com/pytorch/pytorch/blob/v2.6.0/torch/nn/modules/module.py).

In evaluation mode, dropout stops randomly dropping activations. Standard batch normalization uses its stored running statistics and stops updating them. A model containing these layers may therefore learn differently if training accidentally continues in evaluation mode. However, evaluation mode does **not** disable automatic differentiation: `loss.backward()` can still compute gradients and `optimizer.step()` can still update weights when gradient tracking is enabled. PyTorch documents this distinction in [Autograd mechanics: evaluation mode](https://docs.pytorch.org/docs/2.6/notes/autograd.html#evaluation-mode-nn-module-eval).

**For the exact architecture in this assignment**, the layers are `Conv2d`, `ReLU`, `MaxPool2d`, `Flatten`, and `Linear`. These layers have the same forward behavior in training and evaluation mode, so removing `model.train()` does not change this network's forward calculation or prevent its weights from learning. Keeping an explicit call before each training epoch is still good practice, especially after validation calls `model.eval()` or if the architecture later gains dropout or batch normalization.

## Required CNN architecture audit

The specified input is a `64 x 64 x 3` RGB image. The implementation must use `(N, 3, 64, 64)` input tensors and preserve the batch axis when flattening. `N` denotes the batch size. CIFAR-10's native images must be resized to the specified 64-pixel input before this network runs.

| Layer | Configuration | Output tensor shape | Trainable parameters |
| --- | --- | --- | ---: |
| Input | RGB, `64 x 64` | `(N, 3, 64, 64)` | 0 |
| Convolution 1 | 3 input channels, 16 filters, kernel 3, stride 1, padding 1 | `(N, 16, 64, 64)` | 448 |
| ReLU | Elementwise activation | `(N, 16, 64, 64)` | 0 |
| Max pooling 1 | Kernel 2, stride 2 | `(N, 16, 32, 32)` | 0 |
| Convolution 2 | 16 input channels, 32 filters, kernel 3, stride 1, padding 1 | `(N, 32, 32, 32)` | 4,640 |
| ReLU | Elementwise activation | `(N, 32, 32, 32)` | 0 |
| Max pooling 2 | Kernel 2, stride 2 | `(N, 32, 16, 16)` | 0 |
| Flatten | Flatten dimensions 1 onward | `(N, 8192)` | 0 |
| Fully connected 1 | 8192 inputs, 100 outputs | `(N, 100)` | 819,300 |
| ReLU | Elementwise activation | `(N, 100)` | 0 |
| Fully connected 2 | 100 inputs, 10 outputs | `(N, 10)` | 1,010 |
| **Total** | | | **825,398** |

Spatial calculations:

```text
Convolution 1: floor((64 + 2(1) - 3) / 1) + 1 = 64
Max pooling 1: floor((64 - 2) / 2) + 1 = 32
Convolution 2: floor((32 + 2(1) - 3) / 1) + 1 = 32
Max pooling 2: floor((32 - 2) / 2) + 1 = 16
Flatten: 32 channels x 16 rows x 16 columns = 8192 features
```

With one bias per output channel or unit, parameter counts are:

```text
Convolution 1 = 16(3 x 3 x 3 + 1) = 16(28) = 448
Convolution 2 = 32(16 x 3 x 3 + 1) = 32(145) = 4,640
Linear 1      = 8192 x 100 + 100 = 819,300
Linear 2      = 100 x 10 + 10 = 1,010
Total         = 448 + 4,640 + 819,300 + 1,010 = 825,398
```

The 10 final outputs are class logits. Their largest value determines the predicted class. Softmax can convert those logits to class probabilities when serving a response.

## Reproduce the arithmetic

From the repository root, run:

```console
python theory/verify.py
```

This script uses only Python's standard library and asserts the answers to Questions 1-5, the architecture's spatial and flattened sizes, and every parameter count. Question 6 is a conceptual answer supported by the official references above.

## References

The assignment questions and architecture come from the provided `Assignment2.pdf`. The official PyTorch sources below were consulted on October 10, 2026. The references are pinned to PyTorch 2.6, matching the implementation's torch==2.6.0 dependency.

- [Conv2d: dimensions, same padding, and filter weight shapes](https://docs.pytorch.org/docs/2.6/generated/torch.nn.Conv2d.html)
- [MaxPool2d: output dimensions and floor rounding](https://docs.pytorch.org/docs/2.6/generated/torch.nn.MaxPool2d.html)
- [Module.train and Module.eval](https://docs.pytorch.org/docs/2.6/generated/torch.nn.Module.html#torch.nn.Module.train)
- [Autograd mechanics: evaluation mode and gradient computation](https://docs.pytorch.org/docs/2.6/notes/autograd.html#evaluation-mode-nn-module-eval)
- [PyTorch 2.6 Module source: newly created modules start in training mode](https://github.com/pytorch/pytorch/blob/v2.6.0/torch/nn/modules/module.py)
