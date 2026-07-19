"""
A5, Part 2: Autograd.

This is THE core idea to understand before anything else in deep
learning. When you set requires_grad=True on a tensor, PyTorch starts
recording every operation done to it in a graph. Call .backward() on a
final scalar result, and PyTorch walks that graph backwards, computing
d(result)/d(each tensor) automatically via the chain rule. This is what
"training a neural network" actually is under the hood: forward pass
builds the graph, backward() computes gradients, an optimizer nudges
the parameters using those gradients.
"""
import torch

# requires_grad=True tells PyTorch: "track operations on this tensor,
# I'll want gradients w.r.t. it later"
w = torch.tensor(2.0, requires_grad=True)
b = torch.tensor(1.0, requires_grad=True)
x = torch.tensor(3.0)  # input data -- we don't need gradients w.r.t. this

# Forward pass: build up a computation
y = w * x + b          # y = 2*3 + 1 = 7
loss = (y - 10) ** 2    # pretend 10 is the "correct" answer; loss = (7-10)^2 = 9

print("y:", y.item())
print("loss:", loss.item())

# Backward pass: PyTorch computes d(loss)/dw and d(loss)/db automatically
loss.backward()

print("d(loss)/dw:", w.grad.item())  # should be 2*(y-10)*x = 2*(-3)*3 = -18
print("d(loss)/db:", b.grad.item())  # should be 2*(y-10)*1 = 2*(-3)*1 = -6

# This is EXACTLY what happens inside model.backward() in real training,
# just scaled up to millions of parameters instead of two (w and b).

# One gotcha that trips everyone up at least once: gradients ACCUMULATE
# by default. If you call backward() again without zeroing first, the
# new gradient gets ADDED to the old one -- which is why every training
# loop calls optimizer.zero_grad() before each backward() call.
print("\n--- calling backward() again WITHOUT zeroing grad ---")
y2 = w * x + b
loss2 = (y2 - 10) ** 2
loss2.backward()
print("d(loss)/dw is now:", w.grad.item(), "(accumulated, not fresh!)")