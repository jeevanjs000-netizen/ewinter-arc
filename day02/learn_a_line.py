import numpy as np

rng = np.random.default_rng(0)
x = np.linspace(-1, 1, 50)
y = 2 * x + 1 + 0.1 * rng.standard_normal(50)   # the "truth": y = 2x + 1, plus noise

w, b = 0.0, 0.0       # start knowing nothing
lr = 0.1          # learning rate: the size of each nudge

for step in range(200):
    pred = w * x + b
    err = pred - y
    loss = (err ** 2).mean()
    dw = 2 * (err * x).mean()    # how the loss changes if w changes
    db = 2 * err.mean()          # how the loss changes if b changes
    w -= lr * dw
    b -= lr * db
    if step % 40 == 0:
        print(f"step {step:3d}  loss {loss:.4f}  w {w:.3f}  b {b:.3f}")

print("learned:", round(w, 2), round(b, 2), "  (true values: 2 and 1)")