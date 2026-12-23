import re
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score
from dataset import load_sets
from tflite_utils import tflite_err

A = np.load("artifacts.npz")
get = lambda k: A[k] if k in A.files else A[k.lower()]
mu, sd = get("mu").astype(np.float32), get("sd").astype(np.float32)
norm = lambda X: ((X - mu) / sd).astype(np.float32)

hdr = open("firmware_inference/include/model_params.h").read()
THR = float(re.search(r"THRESHOLD = ([0-9.eE+\-]+)f", hdr).group(1))   # the threshold the board uses

S = load_sets()
tfl = open("model_int8.tflite", "rb").read()
sessions = [
    (n, X, False)
    for n, X in S["test_normal"]
    if not n.startswith("normalB_")
] + [
    (n, X, True)
    for n, X in S["test_fault"]
]
errs = {n: tflite_err(tfl, norm(X)) for n, X, _ in sessions}

def debounced(over, k=2):                  # same rule as the firmware: k windows in a row
    s, out = 0, []
    for o in over:
        s = s + 1 if o else 0
        out.append(s >= k)
    return np.array(out)

print(f"device threshold = {THR:.3f}\n")
print(f"{'session':34s} {'n':>4s} {'min':>7s} {'median':>7s} {'max':>7s} {'over thr':>9s} {'FAULT state':>12s}")
for n, X, is_fault in sessions:
    e = errs[n]
    over = e > THR
    print(f"{n[:34]:34s} {len(e):4d} {e.min():7.2f} {np.median(e):7.2f} {e.max():7.2f} "
          f"{over.mean() * 100:8.1f}% {debounced(over).mean() * 100:11.1f}%")

e_n = np.concatenate([errs[n] for n, _, f in sessions if not f])
e_f = np.concatenate([errs[n] for n, _, f in sessions if f])
y = np.r_[np.zeros(len(e_n)), np.ones(len(e_f))]
sc = np.r_[e_n, e_f]
auc = roc_auc_score(y, sc)
fpr, tpr, _ = roc_curve(y, sc)

print(f"\nAUC {auc:.3f}   healthy max {e_n.max():.2f}   fault min {e_f.min():.2f}   "
      f"separation ratio {e_f.min() / e_n.max():.2f}")
print(f"threshold sits at {THR / e_n.max():.2f}x the healthy max and {THR / e_f.min():.2f}x the fault min")
print("\nthreshold sweep (multiples of the device threshold):")
for k in (0.5, 0.75, 1.0, 1.5, 2.0, 2.5):
    t = THR * k
    print(f"  {k:4.2f}x  thr {t:7.2f}   false alarms {(e_n > t).mean() * 100:5.1f}%   "
          f"detected {(e_f > t).mean() * 100:5.1f}%")

fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
ax[0].plot(fpr, tpr, label=f"AUC = {auc:.3f}")
ax[0].plot((e_n > THR).mean(), (e_f > THR).mean(), "ro", label="device threshold")
ax[0].set_xlabel("False alarm rate"); ax[0].set_ylabel("Detection rate"); ax[0].legend(); ax[0].grid(True)
ax[0].set_title("ROC (window level)")
bins = np.logspace(np.log10(sc.min()), np.log10(sc.max()), 50)
ax[1].hist(e_n, bins, alpha=0.7, label="healthy (held-out)")
ax[1].hist(e_f, bins, alpha=0.7, label="disturbed")
ax[1].axvline(THR, color="k", linestyle="--", label="device threshold")
ax[1].set_xscale("log"); ax[1].set_xlabel("Reconstruction error (log scale)"); ax[1].legend()
ax[1].set_title("Error distributions, deployed INT8 model")
plt.tight_layout(); plt.savefig("day6_analysis.png", dpi=150); plt.show()