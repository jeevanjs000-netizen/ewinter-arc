import os, sys
import numpy as np
import matplotlib.pyplot as plt
from features import load_csv, FS, N, HOP


def avg_spectrum(path):
    sig = load_csv(path)
    win = np.hanning(N)[:, None]
    specs = []

    for s in range(0, len(sig) - N + 1, HOP):
        seg = sig[s:s + N]
        seg = seg - seg.mean(axis=0)

        specs.append(
            np.abs(np.fft.rfft(seg * win, axis=0)).sum(axis=1) / N
        )

    return np.fft.rfftfreq(N, 1 / FS), np.mean(specs, axis=0)


for path in sys.argv[1:]:
    f, s = avg_spectrum(path)
    plt.semilogy(f, s, label=os.path.basename(path))

plt.xlim(0, 300)
plt.xlabel("Frequency (Hz)")
plt.ylabel("Magnitude (g)")
plt.grid(True)
plt.legend()
plt.show()