"""
A5, Part 1: Tensors.
A torch.Tensor looks and behaves almost exactly like a numpy array --
same indexing, same broadcasting, same matmul via @. The difference is
it can also live on a GPU and can track gradients (see part 2).
"""
import torch

# Creation -- looks just like numpy
x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
y = torch.rand(2, 2)
z = torch.zeros(2, 2)
print("x:\n", x)
print("y (random):\n", y)

# Same operations you already know from numpy
print("x + y:\n", x + y)
print("x @ y (matmul):\n", x @ y)
print("x.mean():", x.mean().item())
print("x[0, 1]:", x[0, 1].item())  # .item() pulls a Python scalar out

# Shape and dtype -- you'll check these constantly when debugging
print("shape:", x.shape, "dtype:", x.dtype)

# The device a tensor lives on -- this is the concept numpy doesn't have
print("device:", x.device)
if torch.cuda.is_available():
    x_gpu = x.to("cuda")
    print("moved to:", x_gpu.device)
else:
    print("no GPU available in this environment -- CPU is fine for this exercise")