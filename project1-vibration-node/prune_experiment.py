import zlib
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import roc_auc_score
from tflite_utils import tflite_err

tf.keras.utils.set_random_seed(0)

A = np.load("artifacts.npz")
get = lambda k: A[k] if k in A.files else A[k.lower()]

# Retrieve the original Day 4 model without modifying
# the current model.keras file.
BASE_MODEL = Path(tempfile.gettempdir()) / "ewinter_day4_model.keras"

BASE_MODEL.write_bytes(subprocess.check_output([
    "git", "show",
    "2e9300c:project1-vibration-node/model.keras"
]))

# Use the same normalized data splits as Day 4.
Xtr = get("X_train").astype(np.float32)
Xva = get("X_val").astype(np.float32)
Xtn = get("X_tn").astype(np.float32)
Xf = get("X_f").astype(np.float32)

Xcal = get("X_cal").astype(np.float32)
cal_session = get("cal_session")
cal_margin = float(get("cal_margin").item())


def rep():
    for i in range(min(300, len(Xtr))):
        yield [Xtr[i:i + 1]]


def to_tflite(model, int8):
    conv = tf.lite.TFLiteConverter.from_keras_model(model)

    if int8:
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        conv.representative_dataset = rep
        conv.target_spec.supported_ops = [
            tf.lite.OpsSet.TFLITE_BUILTINS_INT8
        ]
        conv.inference_input_type = tf.int8
        conv.inference_output_type = tf.int8

    return conv.convert()


def dense_layers(m):
    return [
        l for l in m.layers
        if isinstance(l, tf.keras.layers.Dense)
    ]


def nonzero(m):
    return sum(
        int(np.count_nonzero(l.get_weights()[0]))
        for l in dense_layers(m)
    )


def evaluate(tfl):
    e_cal, e_tn, e_f = (
        tflite_err(tfl, X)
        for X in (Xcal, Xtn, Xf)
    )

    # Apply the established calibration policy to each variant.
    thr = cal_margin * max(
        float(np.percentile(e_cal[cal_session == name], 99))
        for name in np.unique(cal_session)
    )

    auc = roc_auc_score(
        np.r_[np.zeros(len(e_tn)), np.ones(len(e_f))],
        np.r_[e_tn, e_f]
    )

    return (
        auc,
        e_f.min() / e_tn.max(),
        (e_tn > thr).mean() * 100,
        (e_f > thr).mean() * 100
    )


def prune(sparsity):
    m = tf.keras.models.load_model(
        str(BASE_MODEL), compile=False
    )

    dense = dense_layers(m)
    masks = []

    # Per-layer magnitude pruning.
    for l in dense:
        w, b = l.get_weights()

        mask = (
            np.abs(w) > np.quantile(np.abs(w), sparsity)
        ).astype(np.float32)

        l.set_weights([w * mask, b])
        masks.append(mask)

    # Keep pruned weights at zero during fine-tuning.
    class Keep(tf.keras.callbacks.Callback):

        def on_train_batch_end(self, batch, logs=None):
            for l, mk in zip(dense, masks):
                w, b = l.get_weights()
                l.set_weights([w * mk, b])

    m.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="mse"
    )

    m.fit(
        Xtr,
        Xtr,
        epochs=80,
        batch_size=32,
        validation_data=(Xva, Xva),
        verbose=0,
        callbacks=[
            Keep(),
            tf.keras.callbacks.EarlyStopping(
                patience=10,
                restore_best_weights=True
            )
        ]
    )

    # Reapply masks after restoring the best weights.
    for l, mk in zip(dense, masks):
        w, b = l.get_weights()
        l.set_weights([w * mk, b])

    return m


rows = []

base = tf.keras.models.load_model(
    str(BASE_MODEL), compile=False
)

variants = [
    ("FP32 dense", base, False),
    ("INT8 dense", base, True)
] + [
    (f"INT8 pruned {int(s * 100)}%", prune(s), True)
    for s in (0.5, 0.7, 0.9)
]

for label, model, int8 in variants:

    # Use the saved Day 4 dense models as the baseline.
    if label == "FP32 dense":
        tfl = Path("model_fp32.tflite").read_bytes()

    elif label == "INT8 dense":
        tfl = Path("model_int8.tflite").read_bytes()

    else:
        tfl = to_tflite(model, int8)

    rows.append((
        label,
        nonzero(model),
        len(tfl) / 1024,
        len(zlib.compress(tfl, 9)) / 1024
    ) + evaluate(tfl))


head = (
    f"{'variant':18s} "
    f"{'nonzero W':>9s} "
    f"{'tflite KiB':>10s} "
    f"{'zlib KiB':>9s} "
    f"{'AUC':>6s} "
    f"{'sep.ratio':>9s} "
    f"{'FA %':>6s} "
    f"{'det %':>6s}"
)

lines = [head] + [
    f"{r[0]:18s} "
    f"{r[1]:9d} "
    f"{r[2]:10.1f} "
    f"{r[3]:9.1f} "
    f"{r[4]:6.3f} "
    f"{r[5]:9.2f} "
    f"{r[6]:6.1f} "
    f"{r[7]:6.1f}"
    for r in rows
]

print("\n".join(lines))

with open("results_pruning.txt", "w") as f:
    f.write("\n".join(lines) + "\n")