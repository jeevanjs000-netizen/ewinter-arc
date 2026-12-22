import glob, os
import numpy as np

for path in sorted(glob.glob("data/*.csv")):
    d = np.loadtxt(path, delimiter=",", skiprows=1)
    dt = np.diff(d[:, 0]) / 1000.0                     # gaps in ms
    g = d[:, 1:4] / 16384.0
    print(os.path.basename(path))
    print(f"  samples {len(d)}  rate {1000 / dt.mean():.1f} Hz  "
          f"max gap {dt.max():.1f} ms  gaps>1.5ms {100 * (dt > 1.5).mean():.1f}%")
    print(f"  std (g): x {g[:, 0].std():.4f}  y {g[:, 1].std():.4f}  z {g[:, 2].std():.4f}"
          f"   max |count| {np.abs(d[:, 1:4]).max():.0f}")