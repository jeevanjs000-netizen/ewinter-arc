import numpy as np
import matplotlib.pyplot as plt

fs = 1000
t = np.arange(0, 1, 1 / fs)
rng = np.random.default_rng(1)

def make_window(faulty):
    phase = rng.uniform(0, 2 * np.pi)
    x = rng.uniform(0.9, 1.1) * np.sin(2 * np.pi * 50 * t + phase)
    if faulty:
        x += rng.uniform(0.2, 0.6) * np.sin(2 * np.pi * 120 * t + rng.uniform(0, 2 * np.pi))
    x += 0.2 * rng.standard_normal(len(t))
    return x

def features(x):
    return np.abs(np.fft.rfft(x))[:200] / len(x)   # spectrum, 0-199 Hz

X_train  = np.array([features(make_window(False)) for _ in range(300)])
X_test_h = np.array([features(make_window(False)) for _ in range(100)])
X_test_f = np.array([features(make_window(True))  for _ in range(100)])

# "Train" the compressor on HEALTHY data only
mean = X_train.mean(axis=0)
_, _, Vt = np.linalg.svd(X_train - mean, full_matrices=False)
k = 5                    # bottleneck size: 200 numbers squeezed into 5
W = Vt[:k]

def recon_error(X):
    Z = (X - mean) @ W.T          # compress to 5 numbers
    X_rec = Z @ W + mean          # reconstruct 200 numbers
    return ((X - X_rec) ** 2).mean(axis=1)

e_train = recon_error(X_train)
e_h = recon_error(X_test_h)
e_f = recon_error(X_test_f)

threshold = np.percentile(e_train, 99)
print("false alarms on healthy:", (e_h > threshold).mean())
print("faults detected:        ", (e_f > threshold).mean())

plt.hist(e_h, bins=30, alpha=0.7, label="healthy")
plt.hist(e_f, bins=30, alpha=0.7, label="faulty")
plt.axvline(threshold, color="k", linestyle="--", label="threshold")
plt.xlabel("Reconstruction error")
plt.ylabel("Count")
plt.legend()
plt.title("Anomaly detection by reconstruction error")
plt.show()