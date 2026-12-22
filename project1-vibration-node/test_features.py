import numpy as np
from features import windows, FS

t = np.arange(10 * FS) / FS
sig = np.zeros((len(t), 3))
sig[:, 0] = 0.05 * np.sin(2 * np.pi * 50 * t)
sig[:, 2] = 1.0 + 0.01 * np.random.randn(len(t))   # gravity plus noise
X = windows(sig)
print(X.shape)                        # expect (18, 192)
print(X[0].reshape(3, 64).argmax(axis=1))   # the peak bin for each axis