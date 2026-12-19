#include <Arduino.h>

#include <Wire.h>

const uint8_t MPU_ADDR = 0x68;

int16_t read16() {
  uint8_t hi = Wire.read();
  uint8_t lo = Wire.read();
  return (int16_t)((hi << 8) | lo);
}

void setup() {
  Serial.begin(115200);
  Wire.begin(8, 9);               // SDA = GPIO8, SCL = GPIO9

  // Ask the sensor "who are you?" (register 0x75)
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x75);
  Wire.endTransmission(false);
  Wire.requestFrom(MPU_ADDR, (uint8_t)1);
  Serial.print("WHO_AM_I = 0x");
  Serial.println(Wire.read(), HEX);

  // Wake the sensor up: it starts asleep. Write 0 to register 0x6B.
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x6B);
  Wire.write(0);
  Wire.endTransmission(true);
}

void loop() {
  // Read 6 bytes starting at register 0x3B: AX, AY, AZ (2 bytes each)
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x3B);
  Wire.endTransmission(false);
  Wire.requestFrom(MPU_ADDR, (uint8_t)6);

  int16_t ax = read16();
  int16_t ay = read16();
  int16_t az = read16();

  // Default range is ±2 g, which is 16384 counts per g
  Serial.print("ax=");  Serial.print(ax / 16384.0, 3);
  Serial.print("  ay="); Serial.print(ay / 16384.0, 3);
  Serial.print("  az="); Serial.println(az / 16384.0, 3);

  delay(200);
}