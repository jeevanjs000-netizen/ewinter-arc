# ewinter-arc

1.TinyML node 
2.LLM agent for SPICE circuit design
3.RISC-V core with a custom AI instruction
4.Wi-Fi CSI sensing



## Day 1 — Signal Processing Foundations

Simulated healthy and faulty fan vibrations and
analyzed their frequency components using FFT.

![Vibration Analysis](day01-foundations/fake_vibration.png)


## Data Quality and Limitations

- Sampling frequency: 1000 Hz.
- MPU6050 accelerometer range: ±2g.
- Recordings with more than 0.1% near-saturated
  samples were excluded.
- The high-speed disturbed recording was excluded
  due to approximately 22.7% clipping.
- Disturbance detection is evaluated at low speed.
- High-speed disturbance detection remains future work.
- Re-recording at a wider accelerometer range
  is a planned improvement.



  ## Data Quality and Exclusion

The MPU6050 accelerometer was configured at ±2 g
with a sampling frequency of 1000 Hz.

### Initial Recording Audit

| Recording | Near-saturated samples (%) | Decision |
|---|---:|---|
| normal_1797944628.csv | 0.00 | Kept |
| normal_s2_1797946407.csv | 0.00 | Kept |
| disturbed_s1_1797948565.csv | 0.00 | Kept |
| disturbed_s2_1797948662.csv | 22.67 | Excluded |
| test_1797942569.csv | 0.00 | Kept |

Files with more than 0.1% of samples saturated at ±2 g were excluded. Sensor range was kept at ±2 g so all recordings stay comparable.

Excluded recordings were preserved in data_excluded/
rather than permanently deleted.

## Bottleneck Size Experiment

| Bottleneck | Parameters | ROC AUC | Detection | False Alarms |
|---:|---:|---:|---:|---:|
| 4 | 12,804 | 1.000 | 100% | 0% |
| 8 | 13,064 | 1.000 | 100% | 0% |
| 16 | 13,584 | 1.000 | 100% | 0% |
| 32 | 14,624 | 1.000 | 100% | 0% |

### Selected Architecture

192 → 32 → 4 → 32 → 192

Bottleneck size 4 was selected because it achieved
the same observed detection performance as the larger
models while requiring the fewest parameters.

Compared with bottleneck size 32, the selected model
has approximately 12.4% fewer trainable parameters.

## Speed Sensitivity Experiment

| Training and Calibration Condition | Low-Speed False Alarms | High-Speed False Alarms |
|---|---:|---:|
| Low speed only | 0% | 100% |
| Both speeds | 0% | 0% |

The experiment demonstrated the importance of including
different healthy operating conditions during model
training and threshold calibration.

## FP32 vs INT8 Quantization

| Metric | TFLite FP32 | TFLite INT8 |
|---|---:|---:|
| Model size (KiB) | 52.3 | 22.0 |
| ROC AUC | 1.000 | 1.000 |
| Detection rate | 100% | 100% |
| False-alarm rate | 0% | 0% |
| Anomaly threshold | 12.8760 | 12.6198 |

- Compression ratio: 2.38x
- Model size reduction: 57.9%
- Selected deployment format: INT8

Quantization reduced model storage without observed
detection performance degradation on the development
dataset.

## Experimental Limitations

- Evaluation was conducted using a single fan under
  controlled experimental conditions.
- High-speed disturbed data was excluded due to
  accelerometer saturation.
- Threshold calibration and model selection were
  performed during development.
- Perfect development metrics do not establish
  universal real-world reliability.
- Independent final evaluation, ESP32 deployment,
  latency measurements and runtime memory benchmarking
  remain pending.


  ## Day 5 — ESP32-S3 Edge Deployment

### Embedded Performance

| Metric | Result |
|---|---:|
| Autoencoder architecture | 192 → 32 → 4 → 32 → 192 |
| Model parameters | 12,804 |
| INT8 weights + biases | 13.3 KiB |
| Firmware RAM usage | 61,612 bytes (18.8%) |
| Firmware flash usage | 372,773 bytes (5.7%) |
| Feature extraction time | 4.462 ms |
| INT8 inference time | 1.277 ms |
| Total processing per window | 5.739 ms |
| Window interval | 512 ms |
| Processing duty cycle | 1.12% |
| Runtime free heap | 306,320 bytes |
| Measured sampling rate | 1000 Hz |
| Observed I2C failures | 0 |

Latency measurements are averaged over 100 self-test runs.

### Python vs ESP32 Validation

| Golden test | Python error | ESP32 error |
|---|---:|---:|
| Healthy | 1.327 | 1.327 |
| Disturbed | 41.782 | 41.782 |

- Maximum feature difference: 0.00000 at displayed precision.
- Custom Python INT8 engine vs TFLite: 100% exact agreement on checked inputs.
- Maximum quantization difference: 0 steps.
- Deployed anomaly threshold: 12.620.

### Live Anomaly Detection

| Operating condition | Observed error range | Result |
|---|---:|---|
| Healthy, low speed | 4.50–6.06 | NORMAL |
| Healthy, high speed | 0.58–2.98 | NORMAL |
| Disturbed, low speed | 23.84–68.12 | FAULT |
| Recovery | 2.31–3.94 | NORMAL |

The ESP32-S3 performs sampling, FFT feature extraction,
normalization, INT8 inference and anomaly detection locally,
without relying on a host computer for inference.

Two consecutive windows above the reconstruction error
threshold are required to declare a fault.

Live testing demonstrated disturbance detection, recovery
and healthy operation at both tested speeds.

These observations are from limited live demonstrations
and do not establish general real-world detection accuracy.