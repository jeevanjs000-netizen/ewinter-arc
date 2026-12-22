import glob, os
import numpy as np
from features import load_csv, windows, N

TRIM_START = 3000    # drop the first 3 s (fan spin-up)
TRIM_END = 500
SKIP_TRAIN_CONTAINS = None  # set to "s2" for the optional speed experiment

def load_sets(train_hop=128):
    train, val, test_normal, test_fault = [], [], [], []
    for path in sorted(glob.glob("data/*.csv")):
        name = os.path.basename(path)
        kind = name.split("_")[0]
        if kind == "test":
            continue
        sig = load_csv(path)[TRIM_START:-TRIM_END]

        if kind == "normal":
            if SKIP_TRAIN_CONTAINS and SKIP_TRAIN_CONTAINS in name:
                test_normal.append((name + " (held out)", windows(sig)))
                continue
            cut = int(len(sig) * 0.75)                       # chronological split
            train.append(windows(sig[:cut], hop=train_hop))
            val.append(windows(sig[cut + N:]))               # one-window gap
        elif kind in ("normalB", "normalC"):
            test_normal.append((name, windows(sig)))
        elif kind == "disturbed":
            test_fault.append((name, windows(sig)))
        else:
            print("skipping unrecognised file:", name)

    out = {"train": np.vstack(train), "val": np.vstack(val),
           "test_normal": test_normal, "test_fault": test_fault}
    if not test_normal:
        print("WARNING: no normalB files found. Falling back to the validation set.")
        out["test_normal"] = [("val_fallback", out["val"])]
    return out

if __name__ == "__main__":
    S = load_sets()
    print("train", S["train"].shape, " val", S["val"].shape)
    for n, X in S["test_normal"] + S["test_fault"]:
        print(n, X.shape)