import numpy as np
import tensorflow as tf

def tflite_err(tfl_bytes, Xn):
    """Reconstruction error for each row of a normalized feature matrix, for any TFLite autoencoder."""
    it = tf.lite.Interpreter(model_content=tfl_bytes)
    it.allocate_tensors()
    i_d, o_d = it.get_input_details()[0], it.get_output_details()[0]
    out = []
    for x in Xn:
        v = x[None, :].astype(np.float32)
        if i_d["dtype"] == np.int8:
            s, zp = i_d["quantization"]
            v = np.clip(np.floor(v / np.float32(s) + 0.5) + zp, -128, 127).astype(np.int8)
        it.set_tensor(i_d["index"], v)
        it.invoke()
        y = it.get_tensor(o_d["index"]).astype(np.float32)
        if o_d["dtype"] == np.int8:
            s, zp = o_d["quantization"]
            y = (y - zp) * s
        out.append(((x - y[0]) ** 2).mean())
    return np.array(out)