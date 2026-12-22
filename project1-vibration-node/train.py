import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics import roc_auc_score
from dataset import load_sets

BOTTLENECK = 4

tf.keras.utils.set_random_seed(0)
S = load_sets()
calibration = [
    (name, X) for name, X in S["test_normal"]
    if name.startswith("normalB_")
]

S["test_normal"] = [
    (name, X) for name, X in S["test_normal"]
    if name.startswith("normalC_")
]

if not calibration or not S["test_normal"]:
    raise SystemExit("Missing normalB or normalC recordings")
if not S["test_fault"]:
    raise SystemExit("No clean fault files left in data/. Need at least one disturbed_* file.")

X_train, X_val = S["train"], S["val"]
Xtn = np.vstack([X for _, X in S["test_normal"]])
Xf = np.vstack([X for _, X in S["test_fault"]])

mu = X_train.mean(axis=0)
sd = np.maximum(X_train.std(axis=0), 0.05)       # floor avoids dividing by ~0
norm = lambda X: ((X - mu) / sd).astype(np.float32)

inp = tf.keras.Input(shape=(192,))
x = tf.keras.layers.Dense(32, activation="relu")(inp)
z = tf.keras.layers.Dense(BOTTLENECK, activation="relu")(x)
x = tf.keras.layers.Dense(32, activation="relu")(z)
out = tf.keras.layers.Dense(192)(x)
model = tf.keras.Model(inp, out)
model.compile(optimizer="adam", loss="mse")
model.summary()

model.fit(norm(X_train), norm(X_train), epochs=200, batch_size=32,
          validation_data=(norm(X_val), norm(X_val)), verbose=0,
          callbacks=[tf.keras.callbacks.EarlyStopping(
              patience=15, restore_best_weights=True)])

def err(X):
    Xn = norm(X)
    return ((Xn - model.predict(Xn, verbose=0)) ** 2).mean(axis=1)

CALIBRATION_MARGIN = 2.0

thr = CALIBRATION_MARGIN * max(
    float(np.percentile(err(X), 99))
    for name, X in calibration
)
print(f"\nthreshold = {thr:.4f}")

print("\nHealthy test sessions (want LOW alarm rate):")
for name, X in S["test_normal"]:
    print(f"  {name:34s} false alarms {(err(X) > thr).mean() * 100:5.1f}%")

print("\nFault sessions (want HIGH detection rate):")
for name, X in S["test_fault"]:
    print(f"  {name:34s} detected     {(err(X) > thr).mean() * 100:5.1f}%")

e_n, e_f = err(Xtn), err(Xf)
auc = roc_auc_score(np.r_[np.zeros(len(e_n)), np.ones(len(e_f))], np.r_[e_n, e_f])
fa, det = (e_n > thr).mean() * 100, (e_f > thr).mean() * 100
print(f"\nROC AUC: {auc:.3f}   false alarms: {fa:.1f}%   detected: {det:.1f}%")

with open("results.txt", "a") as f:
    f.write(f"bottleneck={BOTTLENECK} params={model.count_params()} "
            f"AUC={auc:.3f} false_alarms={fa:.1f}% detected={det:.1f}%\n")

plt.hist(e_n, bins=40, alpha=0.7, label="healthy test")
plt.hist(e_f, bins=40, alpha=0.7, label="disturbed")
plt.axvline(thr, color="k", linestyle="--", label="threshold")
plt.xlabel("Reconstruction error"); plt.ylabel("Windows"); plt.legend()
plt.savefig("day4_hist.png", dpi=150); plt.show()

model.save("model.keras")
np.savez(
    "artifacts.npz",
    mu=mu,
    sd=sd,
    thr=thr,
    cal_margin=CALIBRATION_MARGIN,
    X_train=norm(X_train),
    X_val=norm(X_val),
    X_tn=norm(Xtn),
    X_f=norm(Xf),
    X_cal=norm(np.vstack([X for _, X in calibration])),
    cal_session=np.concatenate([
        np.full(len(X), name)
        for name, X in calibration
    ])
)