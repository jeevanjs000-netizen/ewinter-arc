#include <Arduino.h>
#include <Wire.h>
#include <math.h>
#include <freertos/FreeRTOS.h>
#include <freertos/task.h>
#include <freertos/semphr.h>

static_assert(configTICK_RATE_HZ == 1000,
              "Sampler requires a 1 ms FreeRTOS tick");
#include "esp_timer.h"
#include "model_params.h"
#include "golden.h"

#define SDA_PIN 8
#define SCL_PIN 9
#define ALARM_PIN 4            // optional LED + 220 ohm resistor; harmless if nothing is connected

static const uint8_t MPU = 0x68;
static const int N = 1024;     // window length (samples)
static const int HOP = 512;    // new window every 512 samples (0.512 s)
static const int RING = 2048;  // must be a power of two
static const int CONSEC = 2;   // windows in a row above threshold before declaring FAULT

// ---------------- FFT and features ----------------
static float hannw[N], twr[N / 2], twi[N / 2], fre[N], fim[N];

static void init_tables() {
  for (int i = 0; i < N; i++) hannw[i] = 0.5f - 0.5f * cosf(2.0f * PI * i / (N - 1));
  for (int k = 0; k < N / 2; k++) {
    twr[k] = cosf(-2.0f * PI * k / N);
    twi[k] = sinf(-2.0f * PI * k / N);
  }
}

static void fft(float* a, float* b) {            // in-place radix-2, N = 1024
  for (int i = 1, j = 0; i < N; i++) {           // bit-reversal permutation
    int bit = N >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) { float t = a[i]; a[i] = a[j]; a[j] = t; t = b[i]; b[i] = b[j]; b[j] = t; }
  }
  for (int len = 2; len <= N; len <<= 1) {       // butterflies
    int half = len >> 1, step = N / len;
    for (int i = 0; i < N; i += len) {
      for (int k = 0; k < half; k++) {
        float wr = twr[k * step], wi = twi[k * step];
        int p = i + k, q = p + half;
        float tr = a[q] * wr - b[q] * wi;
        float ti = a[q] * wi + b[q] * wr;
        a[q] = a[p] - tr;  b[q] = b[p] - ti;
        a[p] += tr;        b[p] += ti;
      }
    }
  }
}

static float feat[FEAT_DIM], xn[FEAT_DIM];

// raw: N samples, interleaved int16 counts (ax, ay, az). Mirrors features.windows() in Python.
static void compute_features(const int16_t* raw) {
  for (int ax = 0; ax < 3; ax++) {
    float mean = 0;
    for (int i = 0; i < N; i++) mean += raw[i * 3 + ax];
    mean /= N;
    for (int i = 0; i < N; i++) {
      fre[i] = (raw[i * 3 + ax] - mean) * (1.0f / 16384.0f) * hannw[i];
      fim[i] = 0;
    }
    fft(fre, fim);
    for (int g = 0; g < 64; g++) {               // average 4 bins -> 64 values per axis
      float s = 0;
      for (int k = 0; k < 4; k++) {
        int b = g * 4 + k;
        s += sqrtf(fre[b] * fre[b] + fim[b] * fim[b]);
      }
      feat[ax * 64 + g] = log1pf(s * 0.25f / N * 1000.0f);
    }
  }
}

// ---------------- INT8 inference engine ----------------
static int8_t qin[FEAT_DIM], bufA[FEAT_DIM], bufB[FEAT_DIM];

static float run_model() {                       // uses xn[], returns reconstruction error
  for (int i = 0; i < FEAT_DIM; i++) {
    float v = floorf(xn[i] / IN_SCALE + 0.5f) + (float)IN_ZP;
    if (v < -128) v = -128;
    if (v > 127) v = 127;
    qin[i] = (int8_t)v;
  }
  const int8_t* src = qin;
  int8_t* dst = bufA;
  for (int l = 0; l < N_LAYERS; l++) {
    const Layer& L = LAYERS[l];
    for (int o = 0; o < L.n_out; o++) {
      int32_t acc = L.B[o];
      const int8_t* w = L.W + o * L.n_in;
      for (int i = 0; i < L.n_in; i++) acc += ((int32_t)src[i] - L.xzp) * (int32_t)w[i];
      int32_t q = (int32_t)floorf((float)acc * L.M[o] + 0.5f) + L.yzp;
      if (q < L.lo) q = L.lo;
      if (q > 127) q = 127;
      dst[o] = (int8_t)q;
    }
    src = dst;
    dst = (dst == bufA) ? bufB : bufA;
  }
  float s = 0;
  for (int i = 0; i < FEAT_DIM; i++) {
    float y = ((float)src[i] - (float)OUT_ZP) * OUT_SCALE;
    float d = xn[i] - y;
    s += d * d;
  }
  return s / FEAT_DIM;
}

static float analyze(const int16_t* raw, uint32_t* t_feat, uint32_t* t_inf) {
  int64_t t0 = esp_timer_get_time();
  compute_features(raw);
  for (int i = 0; i < FEAT_DIM; i++) xn[i] = (feat[i] - FEAT_MU[i]) / FEAT_SD[i];
  int64_t t1 = esp_timer_get_time();
  float e = run_model();
  int64_t t2 = esp_timer_get_time();
  *t_feat = (uint32_t)(t1 - t0);
  *t_inf = (uint32_t)(t2 - t1);
  return e;
}

// ---------------- boot self-test against the Python reference ----------------
static void self_test() {
  Serial.println("# --- self-test against Python reference ---");
  uint32_t t_f = 0, t_i = 0;
  for (int g = 0; g < 2; g++) {
    float e = analyze(GOLDEN_RAW + g * N * 3, &t_f, &t_i);
    float maxd = 0;
    for (int i = 0; i < FEAT_DIM; i++) {
      float d = fabsf(feat[i] - GOLDEN_FEAT[g * FEAT_DIM + i]);
      if (d > maxd) maxd = d;
    }
    Serial.printf("# %-9s feature max|diff| %.5f   error: device %.3f  python %.3f\n",
                  GOLDEN_NAME[g], maxd, e, GOLDEN_ERR[g]);
  }
  uint64_t sf = 0, si = 0;
  for (int r = 0; r < 100; r++) {
    analyze(GOLDEN_RAW, &t_f, &t_i);
    sf += t_f;
    si += t_i;
  }
  Serial.printf("# average of 100 runs: features %.0f us, inference %.0f us\n", sf / 100.0, si / 100.0);
  Serial.println("# -------------------------------------------");
}

// ---------------- 1 kHz sampler on core 0 ----------------
static int16_t ring[RING * 3];
static uint32_t head = 0;
static uint32_t i2c_fail = 0;
static SemaphoreHandle_t ringMutex = NULL;

static void writeReg(uint8_t reg, uint8_t val) {
  Wire.beginTransmission(MPU);
  Wire.write(reg);
  Wire.write(val);
  Wire.endTransmission();
}

static int16_t rd16() {
  uint8_t hi = Wire.read();
  uint8_t lo = Wire.read();
  return (int16_t)((hi << 8) | lo);
}

static void sampler_task(void*) {
  TickType_t last = xTaskGetTickCount();

  for (;;) {
    vTaskDelayUntil(&last, 1);

    Wire.beginTransmission(MPU);
    Wire.write(0x3B);

    bool ok = Wire.endTransmission(false) == 0;

    if (ok) {
      ok = Wire.requestFrom(MPU, (uint8_t)6) == 6;
    }

    if (!ok) {
      xSemaphoreTake(ringMutex, portMAX_DELAY);
      i2c_fail++;
      xSemaphoreGive(ringMutex);
      continue;
    }

    int16_t ax = rd16();
    int16_t ay = rd16();
    int16_t az = rd16();

    xSemaphoreTake(ringMutex, portMAX_DELAY);

    uint32_t h = head;
    int idx = (h & (RING - 1)) * 3;

    ring[idx] = ax;
    ring[idx + 1] = ay;
    ring[idx + 2] = az;

    head = h + 1;

    xSemaphoreGive(ringMutex);
  }
}

void setup() {
  Serial.begin(921600);
  delay(1500);
  pinMode(ALARM_PIN, OUTPUT);
  init_tables();

  uint32_t wbytes = 0;
  for (int l = 0; l < N_LAYERS; l++) wbytes += LAYERS[l].n_in * LAYERS[l].n_out;
  Serial.printf("# model: %d layers, %lu weight bytes, threshold %.3f\n", N_LAYERS, (unsigned long)wbytes, THRESHOLD);
  self_test();

  Wire.begin(SDA_PIN, SCL_PIN);
  Wire.setClock(400000);
  writeReg(0x6B, 0x00);        // wake
  writeReg(0x19, 7);           // same configuration as the training recordings
  writeReg(0x1A, 0x00);
  writeReg(0x1C, 0x00);        // +/-2 g
  delay(100);
  ringMutex = xSemaphoreCreateMutex();

if (ringMutex == NULL ||
    xTaskCreatePinnedToCore(
        sampler_task, "sampler", 4096,
        NULL, 2, NULL, 0
    ) != pdPASS) {

  Serial.println("# ERROR: Sampler initialization failed");

  while (true) {
    delay(1000);
  }
}
  Serial.println("# live monitoring started");
}

// ---------------- live loop (core 1) ----------------
static int16_t win[N * 3];
static uint32_t nextEnd = N, winCount = 0, lastMs = 0, lastHead = 0;
static int streak = 0;

void loop() {
  static uint32_t lastFail = 0;

  xSemaphoreTake(ringMutex, portMAX_DELAY);

  uint32_t h = head;
  uint32_t failures = i2c_fail;

  if (failures != lastFail) {
    lastFail = failures;
    nextEnd = h + N;
    streak = 0;

    xSemaphoreGive(ringMutex);

    digitalWrite(ALARM_PIN, LOW);
    Serial.println("# I2C gap: restarting window");
    delay(2);
    return;
  }

  if (h < nextEnd) {
    xSemaphoreGive(ringMutex);
    delay(2);
    return;
  }

  uint32_t start = nextEnd - N;

  if (h - start > RING - 64) {
    nextEnd = h + HOP;
    streak = 0;
    xSemaphoreGive(ringMutex);
    digitalWrite(ALARM_PIN, LOW);
    return;
  }

  for (int i = 0; i < N; i++) {
    int idx = ((start + i) & (RING - 1)) * 3;

    win[i * 3] = ring[idx];
    win[i * 3 + 1] = ring[idx + 1];
    win[i * 3 + 2] = ring[idx + 2];
  }

  xSemaphoreGive(ringMutex);

  nextEnd += HOP;

  uint32_t now = millis();

  if (lastMs == 0) {
    lastMs = now;
    lastHead = h;
  }

  uint32_t t_f, t_i;

  float e = analyze(win, &t_f, &t_i);

  bool over = e > THRESHOLD;

  streak = over ? streak + 1 : 0;
  bool fault = streak >= CONSEC;

  digitalWrite(ALARM_PIN, fault ? HIGH : LOW);

  winCount++;

  Serial.printf(
    "win %lu  err %7.2f  thr %.2f  %-4s  %s"
    "   feat %lu us  infer %lu us\n",
    (unsigned long)winCount,
    e,
    THRESHOLD,
    over ? "over" : "ok",
    fault ? "FAULT" : "NORMAL",
    (unsigned long)t_f,
    (unsigned long)t_i
  );

  if (now - lastMs >= 10000) {
    float rate =
        (h - lastHead) * 1000.0f / (now - lastMs);

    Serial.printf(
      "# sample rate %.1f Hz   i2c failures %lu"
      "   free heap %lu B\n",
      rate,
      (unsigned long)failures,
      (unsigned long)ESP.getFreeHeap()
    );

    lastMs = now;
    lastHead = h;
  }
}