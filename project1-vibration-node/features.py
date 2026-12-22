import numpy as np

FS = 1000
N = 1024       # Window length
HOP = 512      # 50% overlap
MAX_BIN = 256  # Keep approximately 0–250 Hz
GROUP = 4      # Average 4 bins


def load_csv(path):
    d = np.loadtxt(path, delimiter=",", skiprows=1)
    return d[:, 1:4] / 16384.0


def windows(sig, hop=HOP):
    win = np.hanning(N)[:, None]
    feats = []

    for s in range(0, len(sig) - N + 1, hop):
        seg = sig[s:s + N]
        seg = seg - seg.mean(axis=0)

        spec = np.abs(
            np.fft.rfft(seg * win, axis=0)
        )[:MAX_BIN] / N

        spec = spec.reshape(
            MAX_BIN // GROUP, GROUP, 3
        ).mean(axis=1)

        feats.append(np.log1p(spec * 1000).T.ravel())

    return np.array(feats)