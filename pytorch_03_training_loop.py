"""
A5, Part 3: A full training loop.

Every training loop you'll ever write -- from this toy example to a
distributed LLM -- has this exact same shape:

    for x, y in data:
        optimizer.zero_grad()      # clear old gradients
        pred = model(x)            # forward pass
        loss = loss_fn(pred, y)    # how wrong were we?
        loss.backward()            # autograd computes gradients
        optimizer.step()           # nudge parameters to reduce loss

Here we fit y = 3x + 2 (plus noise) from scratch, starting from random
w and b, using nothing but gradient descent.
"""
import torch

torch.manual_seed(0)

# --- Fake data: y = 3x + 2 + noise ---
x = torch.linspace(-5, 5, 100).unsqueeze(1)      # shape (100, 1)
true_w, true_b = 3.0, 2.0
y = true_w * x + true_b + 0.5 * torch.randn_like(x)

# --- Model: a single linear layer IS w*x + b, just wrapped nicely ---
model = torch.nn.Linear(in_features=1, out_features=1)

# --- Loss function and optimizer ---
loss_fn = torch.nn.MSELoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

print("Before training:")
print(f"  w = {model.weight.item():.3f}, b = {model.bias.item():.3f}")

# --- The training loop ---
for epoch in range(200):
    optimizer.zero_grad()          # step 1: clear old gradients
    pred = model(x)                # step 2: forward pass
    loss = loss_fn(pred, y)        # step 3: compute loss
    loss.backward()                # step 4: backward pass (autograd)
    optimizer.step()               # step 5: update w and b

    if epoch % 40 == 0:
        print(f"epoch {epoch:3d}  loss={loss.item():.4f}  "
              f"w={model.weight.item():.3f}  b={model.bias.item():.3f}")

print("\nAfter training:")
print(f"  w = {model.weight.item():.3f}  (true w = {true_w})")
print(f"  b = {model.bias.item():.3f}  (true b = {true_b})")