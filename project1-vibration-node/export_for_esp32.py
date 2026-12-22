import glob, os
import numpy as np
import tensorflow as tf
from tensorflow.lite.python import schema_py_generated as schema_fb
from tensorflow.lite.tools import flatbuffer_utils
from features import windows, N
from dataset import TRIM_START

OUT_DIR = "firmware_inference/include"
os.makedirs(OUT_DIR, exist_ok=True)
f32 = np.float32

A = np.load("artifacts.npz")
def get(key):
    return A[key] if key in A.files else A[key.lower()]

mu, sd = get("mu").astype(f32), get("sd").astype(f32)
Q = np.load("quantization_thresholds.npz")
thr_art = float(Q["tflite_int8"].item())

X_cal = get("X_cal").astype(f32)
cal_session = get("cal_session")
cal_margin = float(get("cal_margin").item())
X_val, X_tn, X_f = get("X_val"), get("X_tn"), get("X_f")

# ---------- read the INT8 model ----------
model = flatbuffer_utils.read_model("model_int8.tflite")
sg = model.subgraphs[0]
FC = schema_fb.BuiltinOperator.FULLY_CONNECTED

def qparams(t):
    q = t.quantization
    return np.array(q.scale, dtype=np.float64), np.array(q.zeroPoint, dtype=np.int64)

layers = []
for op in sg.operators:
    code = model.operatorCodes[op.opcodeIndex]
    bc = max(getattr(code, "deprecatedBuiltinCode", 0), getattr(code, "builtinCode", 0))
    if bc != FC:
        raise SystemExit(f"Unsupported op (builtin code {bc}): this exporter only handles FULLY_CONNECTED.")
    x_t, w_t = sg.tensors[op.inputs[0]], sg.tensors[op.inputs[1]]
    b_t, y_t = sg.tensors[op.inputs[2]], sg.tensors[op.outputs[0]]
    W = np.asarray(model.buffers[w_t.buffer].data, dtype=np.uint8).view(np.int8).reshape(tuple(w_t.shape))
    B = np.asarray(model.buffers[b_t.buffer].data, dtype=np.uint8).view(np.int32)
    xs, xz = qparams(x_t)
    ys, yz = qparams(y_t)
    ws, wz = qparams(w_t)
    assert (wz == 0).all(), "expected symmetric int8 weights"
    M = (xs[0] * ws / ys[0]).astype(f32)
    if M.size == 1:
        M = np.repeat(M, W.shape[0])
    relu = op.builtinOptions.fusedActivationFunction == 1
    lo = max(-128, int(yz[0])) if relu else -128
    layers.append(dict(W=W, B=B, M=M, xz=int(xz[0]), yz=int(yz[0]), lo=lo,
                       n_in=W.shape[1], n_out=W.shape[0], xs=float(xs[0]), ys=float(ys[0])))

for i, L in enumerate(layers):
    print(f"layer {i}: {L['n_in']:>3d} -> {L['n_out']:>3d}   x_zp {L['xz']:>4d}   y_zp {L['yz']:>4d}   clamp_lo {L['lo']}")
assert layers[0]["n_in"] == 192 and layers[-1]["n_out"] == 192
for a, b in zip(layers, layers[1:]):
    assert a["n_out"] == b["n_in"]
IN_SCALE, IN_ZP = layers[0]["xs"], layers[0]["xz"]
OUT_SCALE, OUT_ZP = layers[-1]["ys"], layers[-1]["yz"]

# ---------- Python version of the integer math the ESP32 will run ----------
def q_in(X):
    return np.clip(np.floor(X.astype(f32) / f32(IN_SCALE) + f32(0.5)) + IN_ZP, -128, 127).astype(np.int8)

def forward_q(xq):
    a = xq.astype(np.int32)
    for L in layers:
        acc = (a - L["xz"]) @ L["W"].astype(np.int32).T + L["B"]
        v = acc.astype(f32) * L["M"]
        q = np.floor(v + f32(0.5)).astype(np.int32) + L["yz"]
        a = np.clip(q, L["lo"], 127)
    return a.astype(np.int8)

def deq(yq):
    return (yq.astype(f32) - f32(OUT_ZP)) * f32(OUT_SCALE)

def err_int8(X):
    return ((X - deq(forward_q(q_in(X)))) ** 2).mean(axis=-1)

# ---------- check against TFLite's own interpreter ----------
interp = tf.lite.Interpreter(model_path="model_int8.tflite")
interp.allocate_tensors()
i_d, o_d = interp.get_input_details()[0], interp.get_output_details()[0]
xq = q_in(np.vstack([X_cal, X_tn, X_f]))
ref = []
for x in xq:
    interp.set_tensor(i_d["index"], x[None, :])
    interp.invoke()
    ref.append(interp.get_tensor(o_d["index"])[0])
d = np.abs(np.array(ref).astype(int) - forward_q(xq).astype(int))
print(f"\nmy INT8 engine vs TFLite interpreter: max diff {d.max()} steps, exact match {(d == 0).mean() * 100:.1f}%")

# ---------- threshold for the device ----------
# Calibrate the custom ESP32 inference engine
e_cal = err_int8(X_cal)

thr_dev = cal_margin * max(
    float(np.percentile(e_cal[cal_session == name], 99))
    for name in np.unique(cal_session)
)
e_n, e_f = err_int8(X_tn), err_int8(X_f)
print(f"INT8 errors: healthy {e_n.min():.1f}-{e_n.max():.1f}   fault {e_f.min():.1f}-{e_f.max():.1f}")
print(f"Threshold: {thr_art:.3f} (TFLite INT8) -> {thr_dev:.3f} (ESP32)")
print(f"false alarms {(e_n > thr_dev).mean() * 100:.1f}%   detected {(e_f > thr_dev).mean() * 100:.1f}%")

# ---------- golden test windows (raw counts from real recordings) ----------
def golden(pattern):
    path = sorted(glob.glob(pattern))[0]
    raw = np.loadtxt(path, delimiter=",", skiprows=1)[:, 1:4]
    raw = raw[TRIM_START + 2048: TRIM_START + 2048 + N].astype(np.int16)
    feat = windows(raw.astype(np.float64) / 16384.0)[0].astype(f32)
    xn = ((feat - mu) / sd).astype(f32)
    return raw, feat, float(err_int8(xn[None, :])[0])

G = [golden("data/normalB_s1_*.csv"), golden("data/disturbed_s1_*.csv")]

# ---------- write the C headers ----------
def c_array(name, values, ctype):
    flat = np.asarray(values).ravel()
    items = [f"{float(v):.9g}" for v in flat] if ctype == "float" else [str(int(v)) for v in flat]
    lines = [", ".join(items[i:i + 16]) for i in range(0, len(items), 16)]
    return f"static const {ctype} {name}[{len(flat)}] = {{\n  " + ",\n  ".join(lines) + "\n};\n"

h = ["#pragma once", "#include <stdint.h>", "",
     "#define FEAT_DIM 192", f"#define N_LAYERS {len(layers)}", "",
     "struct Layer { int n_in, n_out; const int8_t* W; const int32_t* B; const float* M; int xzp, yzp, lo; };", "",
     f"static const float IN_SCALE = {IN_SCALE:.9e}f;", f"static const int IN_ZP = {IN_ZP};",
     f"static const float OUT_SCALE = {OUT_SCALE:.9e}f;", f"static const int OUT_ZP = {OUT_ZP};",
     f"static const float THRESHOLD = {thr_dev:.9e}f;", "",
     c_array("FEAT_MU", mu, "float"), c_array("FEAT_SD", sd, "float")]
for i, L in enumerate(layers):
    h += [c_array(f"L{i}_W", L["W"], "int8_t"), c_array(f"L{i}_B", L["B"], "int32_t"),
          c_array(f"L{i}_M", L["M"], "float")]
rows = ",\n  ".join(f"{{{L['n_in']}, {L['n_out']}, L{i}_W, L{i}_B, L{i}_M, {L['xz']}, {L['yz']}, {L['lo']}}}"
                    for i, L in enumerate(layers))
h.append(f"static const Layer LAYERS[N_LAYERS] = {{\n  {rows}\n}};\n")
open(f"{OUT_DIR}/model_params.h", "w").write("\n".join(h))

g = ["#pragma once", "#include <stdint.h>", "",
     c_array("GOLDEN_RAW", np.concatenate([x[0].ravel() for x in G]), "int16_t"),
     c_array("GOLDEN_FEAT", np.concatenate([x[1] for x in G]), "float"),
     c_array("GOLDEN_ERR", np.array([x[2] for x in G]), "float"),
     'static const char* GOLDEN_NAME[2] = {"healthy", "disturbed"};', ""]
open(f"{OUT_DIR}/golden.h", "w").write("\n".join(g))

total = sum(L["W"].size + 4 * L["B"].size for L in layers)
print(f"\nwrote model_params.h and golden.h   (weights + biases: {total / 1024:.1f} KB)")