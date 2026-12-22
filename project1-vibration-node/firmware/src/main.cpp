#include <Arduino.h>
#include <Wire.h>

const uint8_t  MPU       = 0x68;
const uint32_t PERIOD_US = 1000;      // 1000 us = 1 kHz
uint32_t nextUs;

void writeReg(uint8_t reg, uint8_t val) {
  Wire.beginTransmission(MPU);
  Wire.write(reg);
  Wire.write(val);
  Wire.endTransmission();
}

int16_t read16() {
  uint8_t hi = Wire.read();
  uint8_t lo = Wire.read();
  return (int16_t)((hi << 8) | lo);
}

void setup() {
  Serial.begin(921600);
  Wire.begin(8, 9);            // SDA = GPIO8, SCL = GPIO9
  Wire.setClock(400000);       // fast-mode I2C

  writeReg(0x6B, 0x00);        // wake the sensor
  writeReg(0x19, 7);           // sample-rate divider -> 1 kHz output rate
  writeReg(0x1A, 0x00);        // DLPF setting: ~260 Hz accel bandwidth
  writeReg(0x1C, 0x00);        // range +/-2 g -> 16384 counts per g
  delay(100);

  Serial.println("# ready");
  nextUs = micros() + PERIOD_US;
}

void loop() {
  if ((int32_t)(micros() - nextUs) < 0) return;   // not time yet
  nextUs += PERIOD_US;                            // deadline scheduling

  uint32_t t = micros();
  Wire.beginTransmission(MPU);
  Wire.write(0x3B);                               // first accel register
  Wire.endTransmission(false);
  Wire.requestFrom(MPU, (uint8_t)6);
  int16_t ax = read16();
  int16_t ay = read16();
  int16_t az = read16();

  char buf[48];
  int n = snprintf(buf, sizeof(buf), "%lu,%d,%d,%d\n", (unsigned long)t, ax, ay, az);
  Serial.write((uint8_t*)buf, n);
}