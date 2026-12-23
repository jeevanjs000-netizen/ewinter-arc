# TinyML Predictive Maintenance Node — ESP32-S3

A real-time, on-device vibration anomaly detection system
combining embedded systems, digital signal processing and
machine learning.

The system learns the vibration characteristics of a healthy
fan using an autoencoder and detects abnormal mechanical
vibrations through reconstruction error.

All signal processing and inference run locally on the ESP32-S3,
without cloud connectivity or a computer performing inference.

## Key Results

| Metric | Result |
|---|---:|
| Hardware | ESP32-S3 + MPU6050 |
| Measured sampling rate | 1000 Hz |
| Autoencoder architecture | 192 → 32 → 4 → 32 → 192 |
| Trainable parameters | 12,804 |
| Evaluation ROC AUC | 1.000 |
| Observed window-level false alarms | 0% |
| Observed window-level fault detection | 100% |
| INT8 inference latency | 0.692 ms |
| Total feature extraction + inference | 3.902 ms |
| Model weights + biases | 13.3 KiB |
| Processing duty cycle | 0.76% |
| FP32 to INT8 size reduction | 57.9% |

Detection metrics are from a controlled development evaluation,
not an independent industrial validation dataset.

## System Architecture

```mermaid
flowchart TD
    A["MPU6050 accelerometer — 1 kHz"] --> B["ESP32-S3 Core 0: Sampling"]
    B --> C["2048-sample ring buffer"]
    C --> D["Core 1: 1024-sample window"]
    D --> E["DC removal + Hann window + FFT"]
    E --> F["Spectral bin aggregation + log compression"]
    F --> G["192 normalized features"]
    G --> H["INT8 autoencoder: 192-32-4-32-192"]
    H --> I["Reconstruction MSE"]
    I --> J{"Two consecutive windows above 12.620?"}
    J -->|Yes| K["FAULT"]
    J -->|No| L["NORMAL"]
```

## Hardware

| Component | Purpose |
|---|---|
| ESP32-S3 N16R8 | Embedded processing and inference |
| MPU6050 | Three-axis vibration measurement |
| Fan | Mechanical system under monitoring |
| Jumper wires | Electrical connections |
| USB cable | Power, programming and serial monitoring |

### Wiring

| MPU6050 | ESP32-S3 |
|---|---|
| VCC | 3.3 V |
| GND | GND |
| SDA | GPIO 8 |
| SCL | GPIO 9 |

### Sensor Configuration

| Parameter | Value |
|---|---:|
| Accelerometer range | ±2 g |
| Sampling frequency | 1000 Hz |
| I2C clock | 400 kHz |
| I2C address | 0x68 |
| Serial baud rate | 921600 |

## Dataset

Vibration data was collected from a single fan under healthy
and deliberately disturbed operating conditions.

Healthy recordings were collected at two different fan speeds
to account for changes in the vibration spectrum associated
with normal operating conditions.

| Recording | Speed | Condition | Purpose |
|---|---|---|---|
| normal_1797944628.csv | Low | Healthy | Training/validation |
| normal_s2_1797946407.csv | High | Healthy | Training/validation |
| normalB_s1_1797953315.csv | Low | Healthy | Threshold calibration |
| normalB_s2_1797953412.csv | High | Healthy | Threshold calibration |
| normalC_s1_1797954925.csv | Low | Healthy | Evaluation |
| normalC_s2_1797955033.csv | High | Healthy | Evaluation |
| disturbed_s1_1797948565.csv | Low | Disturbed | Evaluation |
| disturbed_s1b_1797953053.csv | Low | Disturbed | Evaluation |

Raw recordings contain timestamps and three-axis accelerometer
measurements.

### Data Quality and Exclusion

Recordings containing more than 0.1% near-saturated samples
were excluded from model development.

The high-speed disturbed recording
`disturbed_s2_1797948662.csv` exhibited 22.67% clipping
and was excluded.

The accelerometer range was kept at ±2 g across retained
recordings to ensure consistent preprocessing.

Initial exploratory test recordings were not used for
model training or evaluation.

## Signal Processing

Each vibration window is converted into a compact
frequency-domain representation.

1. Convert raw accelerometer counts into units of g.
2. Remove the mean of each axis to eliminate DC components.
3. Apply a Hann window to reduce spectral leakage.
4. Compute a 1024-point FFT independently for each axis.
5. Retain the first 256 frequency bins.
6. Average groups of four adjacent magnitude bins.
7. Apply logarithmic compression.
8. Normalize features using training-set statistics.

| Feature parameter | Value |
|---|---:|
| Window length | 1024 samples |
| Window duration | 1.024 s |
| Inference hop | 512 samples |
| Inference interval | 512 ms |
| Inference window overlap | 50% |
| FFT frequency resolution | 0.9766 Hz |
| Retained frequency range | Approximately 0–250 Hz |
| Features per axis | 64 |
| Total input features | 192 |

### Frequency-Domain Analysis

![Low-speed vibration spectrum](fft_comparison_s1.png)

## Model Architecture

A fully connected autoencoder is trained exclusively on
healthy vibration features.

```text
Input                  192
Encoder                 32
Bottleneck               4
Decoder                 32
Output                 192
```

Hidden layers use ReLU activations, with a linear
reconstruction output layer.

Training uses the Adam optimizer and mean squared error
as the reconstruction loss.

The original healthy recordings are chronologically split
into training and validation portions, with a one-window
gap between them.

Separate healthy recording sessions are used for threshold
calibration.

The four-dimensional bottleneck forces the model to learn
a compact representation of normal vibration behaviour.

### Anomaly Detection

The anomaly score is the mean squared reconstruction error
between the normalized input features and reconstructed output.

The threshold is calibrated using the maximum session-wise
99th percentile of healthy calibration errors, multiplied
by a calibration margin of 2.0.

The deployed INT8 threshold is 12.620.

To reduce isolated false alarms, the firmware declares a fault
only after two consecutive windows exceed the threshold.

## Bottleneck Experiment

| Bottleneck | Parameters | ROC AUC | False alarms | Detection |
|---:|---:|---:|---:|---:|
| 4 | 12,804 | 1.000 | 0% | 100% |
| 8 | 13,064 | 1.000 | 0% | 100% |
| 16 | 13,584 | 1.000 | 0% | 100% |
| 32 | 14,624 | 1.000 | 0% | 100% |

The bottleneck size of 4 was selected because it maintained
the observed detection performance with the fewest parameters.

It requires approximately 12.4% fewer trainable parameters
than the bottleneck size of 32.

![Bottleneck 4 reconstruction error](hist_b4.png)

## Operating-Speed Sensitivity

An experiment was conducted to determine whether the model
could distinguish changes in normal operating speed from faults.

| Training and calibration condition | Low-speed false alarms | High-speed false alarms |
|---|---:|---:|
| Low speed only | 0% | 100% |
| Both speeds | 0% | 0% |

Training and calibrating with both healthy operating speeds
reduced the observed high-speed false alarms from 100% to 0%.

This demonstrates the importance of representing different
normal operating conditions during model development.

![Operating speed sensitivity](hist_speed_sensitivity.png)

## INT8 Quantization

Post-training full-integer quantization was applied using
healthy training features as representative calibration data.

| Metric | FP32 TFLite | INT8 TFLite |
|---|---:|---:|
| Model size | 52.3 KiB | 22.0 KiB |
| ROC AUC | 1.000 | 1.000 |
| False alarms | 0% | 0% |
| Detection | 100% | 100% |

Quantization achieved a 2.38x compression ratio and a
57.9% reduction in TFLite model size, without observed
degradation in development evaluation metrics.

## Custom Embedded Inference Engine

Instead of running a full TensorFlow Lite interpreter on
the microcontroller, the model parameters were exported
to C++ header files.

The custom inference engine implements:

- INT8 input quantization.
- INT8 weights and activations.
- INT32 biases and accumulation.
- Per-output requantization.
- Activation clamping.
- Output dequantization.
- Reconstruction error calculation.

The ESP32-S3 executes the complete sampling, feature
extraction, normalization and inference pipeline locally.

### Numerical Validation

| Golden test | Python error | ESP32-S3 error |
|---|---:|---:|
| Healthy | 1.327 | 1.327 |
| Disturbed | 41.782 | 41.782 |

- Maximum feature difference: 0.00000 at displayed precision.
- Custom Python INT8 engine vs TFLite maximum difference:
  0 quantization steps on checked inputs.
- Exact output agreement on checked inputs: 100%.

The embedded self-test validates both feature extraction
and model inference against Python reference outputs.

## Threshold and ROC Analysis

![INT8 ROC curve and reconstruction error distributions](day6_analysis.png)

Evaluation was performed on the deployed dense INT8 model.

| Session | Windows | Min error | Median error | Max error | Above threshold | FAULT state |
|---|---:|---:|---:|---:|---:|---:|
| Healthy low speed | 109 | 1.66 | 2.44 | 3.83 | 0% | 0% |
| Healthy high speed | 109 | 3.53 | 5.87 | 11.70 | 0% | 0% |
| Disturbed S1 | 109 | 35.50 | 43.58 | 56.11 | 100% | 99.1% |
| Disturbed S1b | 109 | 26.82 | 37.50 | 48.06 | 100% | 99.1% |

### Evaluation Summary

- Healthy evaluation sessions: 2.
- Healthy evaluation windows: 218.
- Fault evaluation sessions detected: 2 of 2.
- Fault evaluation windows: 218.
- Observed window-level false alarms: 0%.
- Observed window-level detection: 100%.
- ROC AUC: 1.000.
- Maximum healthy error: 11.70.
- Minimum disturbed error: 26.82.
- Separation ratio: 2.29.

The 99.1% FAULT-state occupancy in the disturbed sessions
results from the two-window debounce requirement.
The first above-threshold window does not immediately
declare a fault.

### Threshold Sensitivity

| Threshold | False alarms | Detection |
|---:|---:|---:|
| 6.31 | 20.2% | 100% |
| 9.46 | 7.3% | 100% |
| 12.62 | 0% | 100% |
| 18.93 | 0% | 100% |
| 25.24 | 0% | 100% |
| 31.55 | 0% | 95.9% |

The tested threshold range shows clear separation between
healthy and strongly disturbed vibration windows.

The deployed threshold remains unchanged at 12.620.

## Pruning and Compression Experiment

Magnitude-based unstructured weight pruning was evaluated
at 50%, 70% and 90% sparsity, followed by fine-tuning
with pruning masks maintained.

| Variant | Nonzero weights | TFLite (KiB) | zlib (KiB) | AUC | Separation ratio | False alarms | Detection |
|---|---:|---:|---:|---:|---:|---:|---:|
| FP32 dense | 12,544 | 52.3 | 47.6 | 1.000 | 2.21 | 0% | 100% |
| INT8 dense | 12,544 | 22.0 | 15.8 | 1.000 | 2.29 | 0% | 100% |
| INT8 pruned 50% | 6,272 | 22.0 | 12.5 | 1.000 | 2.36 | 0% | 100% |
| INT8 pruned 70% | 3,764 | 22.0 | 9.9 | 1.000 | 2.50 | 0% | 100% |
| INT8 pruned 90% | 1,256 | 22.0 | 6.3 | 1.000 | 2.52 | 0% | 100% |

Each variant uses its own healthy-data-calibrated threshold.

At approximately 90% weight sparsity, the zlib-compressed
INT8 model size decreased from 15.8 KiB to 6.3 KiB,
a reduction of approximately 60.1%, while the observed
evaluation metrics were maintained.

Dense TFLite storage remained unchanged at 22.0 KiB.

Unstructured pruning does not automatically reduce embedded
inference latency because the dense inference engine still
processes zero-valued weights.

Sparse storage and sparse inference kernels would be
required to exploit the sparsity directly on the MCU.

The dense INT8 model remains the deployed model.
Pruned variants were evaluated offline.

Full results: [results_pruning.txt](results_pruning.txt)

## Compiler Optimization

The default compiler configuration was compared against
the GCC `-O2` optimization level.

| Metric | Default (-Os) | Optimized (-O2) |
|---|---:|---:|
| Flash usage | 372,773 B | 378,713 B |
| Static RAM usage | 61,612 B | 61,612 B |
| Feature extraction | 4.462 ms | 3.210 ms |
| INT8 inference | 1.277 ms | 0.692 ms |
| Total processing | 5.739 ms | 3.902 ms |
| Processing duty cycle | 1.12% | 0.76% |

The optimized build achieved:

- 28.1% lower feature extraction latency.
- 45.8% lower inference latency.
- 32.0% lower total processing latency.
- Approximately 1.6% additional firmware flash usage.
- No change in reported static RAM usage.

Both golden self-tests continued to match the Python
reference after optimization.

The `-O2` configuration was retained for deployment.

## On-Device Performance

Measured on the ESP32-S3 using the optimized firmware.

| Metric | Result |
|---|---:|
| INT8 weights | 12,544 bytes |
| INT32 biases | 1,040 bytes |
| Weights + biases | 13,584 bytes (13.3 KiB) |
| Firmware flash usage | 378,713 bytes (5.8%) |
| Build-reported RAM usage | 61,612 bytes (18.8%) |
| Runtime free heap | 306,320 bytes |
| Feature extraction latency | 3.210 ms |
| Inference latency | 0.692 ms |
| Total processing per window | 3.902 ms |
| Window interval | 512 ms |
| Processing duty cycle | 0.76% |
| Measured sampling rate | 1000 Hz |
| Observed I2C failures | 0 |

Benchmark timings are averages over 100 self-test runs.

Processing duty cycle is calculated as feature extraction
and inference time divided by the window interval.
It is not a measurement of total dual-core CPU utilization.

## Live Anomaly Detection

The initial embedded firmware was tested on the physical
fan under healthy, disturbed and recovery conditions.

| Operating condition | Observed error range | Device output |
|---|---:|---|
| Healthy — low speed | 4.50–6.06 | NORMAL |
| Healthy — high speed | 0.58–2.98 | NORMAL |
| Disturbed — low speed | 23.84–68.12 | FAULT |
| Recovery | 2.31–3.94 | NORMAL |

The live tests demonstrated anomaly detection and recovery,
as well as healthy operation at both tested fan speeds.

## Limitations

- Evaluation was conducted on a single fan and a single
  type of deliberately induced disturbance.
- High-speed fault detection remains unvalidated because
  the high-speed disturbed recording saturated the sensor.
- Sensitivity to weaker mechanical faults is untested.
- Evaluation windows overlap by 50%, so window-level
  statistics are not independent.
- Architecture and threshold selection used development
  evaluation results. An independent final test dataset
  is still required.
- Long-term stability, sensor drift and temperature
  effects have not been evaluated.
- The custom inference engine uses floating-point
  requantization. Bit-exact agreement with TFLite is
  not guaranteed for every possible input.
- Pruning experiments measure offline model compression,
  not on-device sparse inference performance.
- The system detects vibration anomalies; remaining useful
  life prediction and specific fault diagnosis are outside
  the current project scope.

## Future Improvements

- Evaluate weaker disturbances and additional fault types.
- Collect recordings from multiple fans.
- Evaluate high-speed disturbances with a wider sensor range.
- Conduct long-duration reliability testing.
- Explore structured pruning and sparse inference kernels.
- Evaluate deployment with lower-cost and lower-power MCUs.

## Reproduction

### Python Environment

Python 3.11 was used for model development.

From the repository root, create a virtual environment:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install numpy matplotlib tensorflow scikit-learn pyserial
cd project1-vibration-node
```

### Reproduce Analysis Using Saved Models

The recorded dataset, model artifacts and deployed
firmware headers are included in this repository.

```powershell
python analysis.py
python prune_experiment.py
```

### Data Collection

For new recordings, first upload the raw sampling firmware
located in `firmware/` using PlatformIO.

Close the serial monitor before capturing data.

Example command for a 60-second healthy recording:

```powershell
python capture.py COM12 normal 60
```

Replace COM12 with the connected board's serial port.

The capture script saves timestamped CSV recordings in
the `data/` directory.

### Model Training and Export

To retrain the model, use a separate working copy because
these scripts regenerate the saved model artifacts.

```powershell
python audit.py
python exclude_clipped.py
python dataset.py
python train.py
python quantize.py
python export_for_esp32.py
```

Retraining may produce slightly different numerical results.

### Firmware Deployment

1. Open `firmware_inference/` in PlatformIO.
2. Connect the ESP32-S3.
3. Build the firmware.
4. Upload the firmware.
5. Open the serial monitor at 921600 baud.
6. Press RESET to view the golden self-test.
7. Observe live reconstruction errors and anomaly states.

The firmware uses the exported `model_params.h` and
`golden.h` headers for inference and numerical validation.

## Technologies

- Python
- C++
- NumPy
- Matplotlib
- TensorFlow / Keras
- TensorFlow Lite
- scikit-learn
- ESP32-S3
- MPU6050
- FreeRTOS
- PlatformIO
- Fast Fourier Transform
- Autoencoders
- INT8 quantization
- Magnitude-based pruning
- Embedded inference optimization


![Hardware Prototype](media/rig.png)