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