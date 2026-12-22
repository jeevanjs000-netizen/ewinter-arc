import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics import roc_auc_score
from features import windows, FS

rng = np.random.default_rng(0)

def synth(seconds, fault=False):
    t = np.arange(int(seconds * FS)) / FS
    sig = np.zeros((len(t), 3))
    for a in range(3):
        sig[:, a] = rng.uniform(0.03, 0.06) * np.sin(2*np.pi*50*t + rng.uniform(0, 6.28))
        if fault:
            sig[:, a] += rng.uniform(0.02, 0.05) * np.sin(2*np.pi*120*t + rng.uniform(0, 6.28))
        sig[:, a] += 0.01 * rng.standard_normal(len(t))
    sig[:, 2] += 1.0                                  # gravity on Z
    return sig

X_train = np.vstack([windows(synth(20)) for _ in range(12)])
X_val   = np.vstack([windows(synth(20)) for _ in range(3)])
X_fault = np.vstack([windows(synth(20, True)) for _ in range(3)])

mu, sd = X_train.mean(axis=0), X_train.std(axis=0) + 1e-6
norm = lambda X: (X - mu) / sd

inp = tf.keras.Input(shape=(192,))
x = tf.keras.layers.Dense(32, activation="relu")(inp)
z = tf.keras.layers.Dense(8, activation="relu")(x)          # bottleneck
x = tf.keras.layers.Dense(32, activation="relu")(z)
out = tf.keras.layers.Dense(192)(x)
model = tf.keras.Model(inp, out)
model.compile(optimizer="adam", loss="mse")
model.summary()

model.fit(norm(X_train), norm(X_train), epochs=60, batch_size=32,
          validation_split=0.1, verbose=0)

def err(X):
    Xn = norm(X)
    return ((Xn - model.predict(Xn, verbose=0)) ** 2).mean(axis=1)

e_tr, e_val, e_f = err(X_train), err(X_val), err(X_fault)
thr = np.percentile(e_tr, 99)

print("false alarms on healthy:", (e_val > thr).mean())
print("faults detected:        ", (e_f > thr).mean())
print("ROC AUC:", roc_auc_score(
    np.r_[np.zeros(len(e_val)), np.ones(len(e_f))], np.r_[e_val, e_f]))

plt.hist(e_val, bins=30, alpha=0.7, label="healthy")
plt.hist(e_f, bins=30, alpha=0.7, label="faulty")
plt.axvline(thr, color="k", linestyle="--", label="threshold")
plt.xlabel("Reconstruction error"); plt.legend(); plt.show()