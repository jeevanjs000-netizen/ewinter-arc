import glob, os, shutil
import numpy as np

THRESH = 0.1
os.makedirs("data_excluded", exist_ok=True)

print(f"{'file':36s} {'clipped %':>10s}  decision")

for path in sorted(glob.glob("data/*.csv")):
    d = np.loadtxt(path, delimiter=",", skiprows=1)
    pct = (np.abs(d[:, 1:4]) >= 32760).any(axis=1).mean() * 100
    name = os.path.basename(path)

    if pct > THRESH:
        shutil.move(path, os.path.join("data_excluded", name))
        print(f"{name:36s} {pct:10.2f}  EXCLUDED")
    else:
        print(f"{name:36s} {pct:10.2f}  kept")