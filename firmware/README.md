# Firmware

The included ESP32 firmware is the prototype implementation archived with the project.

## Required Arduino libraries

- ArduinoJson
- ESPAsyncWebServer
- AsyncTCP

## Important

The project presentation describes an offline ESP-NOW + LoRa architecture. The archived firmware in this repository uses Wi-Fi/HTTP for the prototype data path. Keep that distinction clear when documenting or extending the implementation.
