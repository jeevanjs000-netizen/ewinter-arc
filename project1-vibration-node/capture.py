import os, sys, time
import numpy as np
import serial

port, label, secs = sys.argv[1], sys.argv[2], float(sys.argv[3])
os.makedirs("data", exist_ok=True)
fname = f"data/{label}_{int(time.time())}.csv"

ser = serial.Serial(port, 921600, timeout=1)
ser.reset_input_buffer()
rows = []
t_end = time.time() + secs
while time.time() < t_end:
    line = ser.readline().decode(errors="ignore").strip()
    if not line or line.startswith("#"):
        continue
    parts = line.split(",")
    if len(parts) != 4:
        continue
    try:
        rows.append([int(p) for p in parts])
    except ValueError:
        continue          # skip garbled lines
ser.close()

with open(fname, "w") as f:
    f.write("t_us,ax,ay,az\n")
    for r in rows:
        f.write(",".join(map(str, r)) + "\n")

t = np.array([r[0] for r in rows], dtype=np.int64)
dt = np.diff(t) / 1000.0                  # gaps in milliseconds
print(f"saved {fname}")
print(f"samples: {len(rows)}   mean rate: {1000.0 / dt.mean():.1f} Hz")
print(f"max gap: {dt.max():.2f} ms   gaps over 1.5 ms: {(dt > 1.5).mean() * 100:.1f}%")