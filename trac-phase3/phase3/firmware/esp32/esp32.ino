// Arduino-ESP32 3.x, isolated USB serial bench. No pins or motor driver selected.
#include <Arduino.h>
#include <esp_system.h>
#include <esp_task_wdt.h>
#include "Protocol.h"

Receiver receiver;
char line[62];
unsigned used = 0;
bool overflow = false;

void setup() {
    Serial.begin(115200);
    esp_task_wdt_config_t config = {};
    config.timeout_ms = 1000;
    config.trigger_panic = true;
    esp_err_t result = esp_task_wdt_init(&config);
    if (result == ESP_ERR_INVALID_STATE) result = esp_task_wdt_reconfigure(&config);
    if (result != ESP_OK || esp_task_wdt_add(NULL) != ESP_OK) receiver.inhibit(4);
}

void loop() {
    receiver.tick(millis());
    for (int i = 0; i < 64 && Serial.available(); ++i) {
        char c = Serial.read();
        if (c != '\n') {
            if (used < 60) line[used++] = c;
            else overflow = true;
            continue;
        }
        Packet packet;
        if (!overflow && used == 60 && parseLine(line, packet)
                && receiver.accept(packet, millis(), esp_random())) {
            encodeLine(packet, line);
            Serial.write(reinterpret_cast<uint8_t *>(line), 61);
        } else {
            receiver.invalidate();
        }
        used = 0;
        overflow = false;
    }
    if (esp_task_wdt_reset() != ESP_OK) receiver.inhibit(4);
    delay(1);
}
