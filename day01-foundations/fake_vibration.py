import numpy as np
import matplotlib.pyplot as plt

fs = 1000                     # sampling rate (Hz)
t = np.arange(0, 1, 1 / fs)        # 1 second of timestamps

rng = np.random.default_rng(0)
noise = 0.2 * rng.standard_normal(len(t))

# Healthy fan: mainly a 50 Hz vibration (the rotation) plus noise
healthy = np.sin(2 * np.pi * 50 * t) + noise

# Faulty fan: same 50 Hz, PLUS an extra 120 Hz component (e.g. a loose part)
faulty = (np.sin(2 * np.pi * 50 * t)
          + 0.8 * np.sin(2 * np.pi * 120 * t)
          + noise)

def spectrum(x, fs):
    magnitudes = np.abs(np.fft.rfft(x)) / len(x)
    frequencies = np.fft.rfftfreq(len(x), 1 / fs)
    return frequencies, magnitudes

f_h, m_h = spectrum(healthy, fs)
f_f, m_f = spectrum(faulty, fs)

fig, axes = plt.subplots(2, 2, figsize=(11, 6))

axes[0, 0].plot(t[:100], healthy[:100])
axes[0, 0].set_title("Healthy: time domain")

axes[0, 1].plot(t[:100], faulty[:100])
axes[0, 1].set_title("Faulty: time domain")

axes[1, 0].plot(f_h, m_h)
axes[1, 0].set_title("Healthy: spectrum")
axes[1, 0].set_xlabel("Frequency (Hz)")

axes[1, 1].plot(f_f, m_f)
axes[1, 1].set_title("Faulty: spectrum")
axes[1, 1].set_xlabel("Frequency (Hz)")

plt.tight_layout()
plt.show()