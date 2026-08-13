// ESP32_Calamity_Slave.ino - Full Sensor Node

#include <WiFi.h>
#include <HTTPClient.h>
#include <ArduinoJson.h>

// --- CONFIGURATION ---
const char* ssid = "YOUR_WIFI_SSID";          // <<--- CHANGE THIS
const char* password = "YOUR_WIFI_PASSWORD";  // <<--- CHANGE THIS
const char* masterIp = "192.168.X.YYY";       // !!! MASTER ESP32 IP !!!
const int masterPort = 80; 
const int transmissionInterval = 5000; 
const char* slaveID = "slave_A"; // *** CRITICAL: CHANGE TO slave_B and slave_C ***

// Variables for ROC calculation (global storage)
float prev_temp = 25.0, prev_humidity = 45.0, prev_pressure = 1010.0, prev_vibration_mag = 0.05, prev_soil_moisture = 0.4;
unsigned long prev_time = 0;

struct SensorData {
    float temperature; float temperature_roc;
    float humidity; float humidity_roc;
    float pressure; float pressure_roc;
    float vibration_mag; float vibration_mag_roc;
    int vibration_count; 
    float soil_moisture; float soil_moisture_roc;
};

// Function to read all sensors and calculate all ROC features
SensorData readAndProcessSensors() {
    SensorData data;
    unsigned long current_time = millis();
    float dt = (current_time - prev_time) / 1000.0; 
    if (dt == 0) dt = 1.0; 

    // --- 1. READ ACTUAL SENSORS (REPLACE WITH YOUR CODE) ---
    // Placeholder readings:
    float current_temp = 25.0 + sin(current_time/10000.0) * 5.0; 
    float current_humidity = 45.0 + cos(current_time/10000.0) * 5.0;
    float current_pressure = 1010.0 + sin(current_time/20000.0) * 10.0;
    float current_vib_mag = 0.05;
    int current_vib_count = 0;
    float current_soil_moisture = 0.45;
    
    // --- 2. CALCULATE ROC ---
    data.temperature = current_temp; data.temperature_roc = (current_temp - prev_temp) / dt;
    data.humidity = current_humidity; data.humidity_roc = (current_humidity - prev_humidity) / dt;
    data.pressure = current_pressure; data.pressure_roc = (current_pressure - prev_pressure) / dt;
    data.vibration_mag = current_vib_mag; data.vibration_mag_roc = (current_vib_mag - prev_vibration_mag) / dt;
    data.vibration_count = current_vib_count;
    data.soil_moisture = current_soil_moisture; data.soil_moisture_roc = (current_soil_moisture - prev_soil_moisture) / dt;

    // --- 3. UPDATE PREVIOUS VALUES ---
    prev_temp = current_temp; prev_humidity = current_humidity; prev_pressure = current_pressure; 
    prev_vibration_mag = current_vib_mag; prev_soil_moisture = current_soil_moisture; prev_time = current_time;

    return data;
}

void setup() {
  Serial.begin(115200);
  WiFi.begin(ssid, password);
  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
  }
  Serial.println("\nSlave Connected to Wi-Fi!");
}

void loop() {
  SensorData currentData = readAndProcessSensors();
  StaticJsonDocument<512> doc;
  
  doc["slave_id"] = slaveID; 
  
  // CRITICAL: Keys must match FEATURE_NAMES in predict.py and Master exactly!
  doc["temperature"] = currentData.temperature; doc["temperature_roc"] = currentData.temperature_roc;
  doc["humidity"] = currentData.humidity; doc["humidity_roc"] = currentData.humidity_roc;
  doc["pressure"] = currentData.pressure; doc["pressure_roc"] = currentData.pressure_roc;
  doc["vibration_mag"] = currentData.vibration_mag; doc["vibration_mag_roc"] = currentData.vibration_mag_roc;
  doc["vibration_count"] = currentData.vibration_count;
  doc["soil_moisture"] = currentData.soil_moisture; doc["soil_moisture_roc"] = currentData.soil_moisture_roc;
  
  String jsonPayload;
  serializeJson(doc, jsonPayload);

  // --- SEND TO MASTER ---
  HTTPClient http;
  String serverPath = "http://" + String(masterIp) + ":" + String(masterPort) + "/update"; 
  
  http.begin(serverPath);
  http.addHeader("Content-Type", "application/json");

  int httpResponseCode = http.POST(jsonPayload);
  
  if (httpResponseCode > 0) {
    // ... success handling
  } else {
    Serial.printf("Error sending data to Master: %s\n", http.errorToString(httpResponseCode).c_str());
  }
  http.end();
  
  delay(transmissionInterval); 
}