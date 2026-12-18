readings= [0.12,0.15,0.11,0.98,0.13]
threshold = 0.5

for r in readings:
    if r > threshold:
        print("anomaly detected:", r)