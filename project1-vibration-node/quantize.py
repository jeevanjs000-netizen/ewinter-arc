import os
import numpy as np
import tensorflow as tf
from sklearn.metrics import roc_auc_score

A = np.load("artifacts.npz")

X_train = A["X_train"]
X_tn = A["X_tn"]
X_f = A["X_f"]
X_cal = A["X_cal"]
cal_session = A["cal_session"]
cal_margin = float(A["cal_margin"].item())

model = tf.keras.models.load_model(
    "model.keras", compile=False
)


def rep():
    indices = np.linspace(
        0, len(X_train) - 1,
        min(300, len(X_train)),
        dtype=int
    )

    for i in indices:
        yield [X_train[i:i + 1].astype(np.float32)]


def convert(int8):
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


with open("model_fp32.tflite", "wb") as f:
    f.write(convert(False))

with open("model_int8.tflite", "wb") as f:
    f.write(convert(True))


def run_tflite(path, X):
    interp = tf.lite.Interpreter(model_path=path)
    interp.allocate_tensors()

    i_d = interp.get_input_details()[0]
    o_d = interp.get_output_details()[0]

    outs = []

    for x in X:
        x = x[None, :].astype(np.float32)

        if i_d["dtype"] == np.int8:
            s, zp = i_d["quantization"]
            x = np.clip(
                np.round(x / s + zp), -128, 127
            ).astype(np.int8)

        interp.set_tensor(i_d["index"], x)
        interp.invoke()

        y = interp.get_tensor(o_d["index"])

        if o_d["dtype"] == np.int8:
            s, zp = o_d["quantization"]
            y = (y.astype(np.float32) - zp) * s

        outs.append(y[0])

    return np.array(outs)


def evaluate(label, predict, path=None):
    def err(X):
        return ((X - predict(X)) ** 2).mean(axis=1)

    e_cal = err(X_cal)

    thr = cal_margin * max(
        np.percentile(e_cal[cal_session == name], 99)
        for name in np.unique(cal_session)
    )

    e_n = err(X_tn)
    e_f = err(X_f)

    auc = roc_auc_score(
        np.r_[np.zeros(len(e_n)), np.ones(len(e_f))],
        np.r_[e_n, e_f]
    )

    fa = (e_n > thr).mean() * 100
    det = (e_f > thr).mean() * 100

    size = (
        f"{os.path.getsize(path) / 1024:.1f} KiB"
        if path else "N/A"
    )

    print(f"{label:15s} size={size:12s} "
          f"AUC={auc:.3f} "
          f"false alarms={fa:.1f}% "
          f"detected={det:.1f}% "
          f"threshold={thr:.4f}")

    return thr


print("\nMODEL COMPARISON\n")

thr_keras = evaluate(
    "Keras FP32",
    lambda X: model.predict(X, verbose=0)
)

thr_fp32 = evaluate(
    "TFLite FP32",
    lambda X: run_tflite("model_fp32.tflite", X),
    "model_fp32.tflite"
)

thr_int8 = evaluate(
    "TFLite INT8",
    lambda X: run_tflite("model_int8.tflite", X),
    "model_int8.tflite"
)

np.savez(
    "quantization_thresholds.npz",
    keras_fp32=thr_keras,
    tflite_fp32=thr_fp32,
    tflite_int8=thr_int8
)

fp32_size = os.path.getsize("model_fp32.tflite")
int8_size = os.path.getsize("model_int8.tflite")

print(f"\nCompression ratio: {fp32_size / int8_size:.2f}x")
print(f"Size reduction: "
      f"{100 * (1 - int8_size / fp32_size):.1f}%")