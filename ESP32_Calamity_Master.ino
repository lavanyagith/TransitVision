// ESP32_Calamity_Master.ino - Data Fusion Gateway

#include <WiFi.h>
#include <ESPAsyncWebServer.h> // YOU MUST INSTALL THIS LIBRARY
#include <HTTPClient.h>
#include <ArduinoJson.h>
#include <map>

// --- CONFIGURATION ---
const char* ssid = "YOUR_WIFI_SSID";          // <<--- CHANGE THIS
const char* password = "YOUR_WIFI_PASSWORD";  // <<--- CHANGE THIS
AsyncWebServer server(80); 

// !!! REPLACE with the actual IP address of the laptop running predict.py !!!
const char* flaskServerIp = "192.168.X.XXX"; 
const int flaskServerPort = 5000;
const int transmissionInterval = 5000; 
unsigned long lastTransmissionTime = 0;

// Set of Slave IDs we expect to hear from
const char* SLAVE_IDS[] = {"slave_A", "slave_B", "slave_C"};
const int NUM_SLAVES = 3;

// Map to store the last full data packet from each slave
std::map<String, StaticJsonDocument<512>> slaveDataMap; 

// --- FEATURE LIST (CRITICAL: Must match predict.py) ---
const char* FEATURE_NAMES[] = {
    "temperature", "temperature_roc", "humidity", "humidity_roc",
    "pressure", "pressure_roc", "vibration_mag", "vibration_mag_roc",
    "vibration_count", "soil_moisture", "soil_moisture_roc"
};
const int NUM_FEATURES = 11;

void setupWiFi() {
  // Initialize map with empty JSON documents
  for (int i = 0; i < NUM_SLAVES; i++) {
    slaveDataMap[SLAVE_IDS[i]]; // Initializes an empty document
  }
  
  WiFi.begin(ssid, password);
  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
  }
  Serial.println("\nMaster Connected!");
  Serial.print("Master IP Address: ");
  Serial.println(WiFi.localIP());
}

// Function to average all collected sensor data and send to Flask
void fuseAndSendToFlask() {
    StaticJsonDocument<512> avgDoc;
    float sum_values[NUM_FEATURES] = {0.0};
    int received_count = 0;
    
    // 1. Sum up all features from all slaves that have reported
    for (int i = 0; i < NUM_SLAVES; i++) {
        if (!slaveDataMap[SLAVE_IDS[i]].isNull()) {
            received_count++;
            for (int j = 0; j < NUM_FEATURES; j++) {
                sum_values[j] += slaveDataMap[SLAVE_IDS[i]][FEATURE_NAMES[j]].as<float>();
            }
        }
    }

    if (received_count == 0) {
        // If no slaves reported, skip sending
        return;
    }
    
    // 2. Calculate average and construct the final JSON packet
    for (int j = 0; j < NUM_FEATURES; j++) {
        float avg_val = sum_values[j] / received_count;
        avgDoc[FEATURE_NAMES[j]] = avg_val;
    }
    
    // 3. Send to Flask Server
    HTTPClient http;
    String flaskPath = "http://" + String(flaskServerIp) + ":" + String(flaskServerPort) + "/predict";
    String jsonPayload;
    serializeJson(avgDoc, jsonPayload);

    http.begin(flaskPath);
    http.addHeader("Content-Type", "application/json");

    int httpResponseCode = http.POST(jsonPayload);
    
    if (httpResponseCode > 0) {
      String response = http.getString();
      Serial.printf("Sent AVG data to FLASK. Response: %s\n", response.c_str());
    } else {
      Serial.printf("FLASK Error: %s\n", http.errorToString(httpResponseCode).c_str());
    }
    http.end();
}

void setupServer() {
  // Master's single endpoint to receive data from ANY slave
  server.on("/update", HTTP_POST, [](AsyncWebServerRequest *request){}, NULL, [](AsyncWebServerRequest *request, uint8_t *data, size_t len, size_t index, size_t total){
    StaticJsonDocument<512> doc;
    DeserializationError error = deserializeJson(doc, data, len);
    
    if (!error && doc.containsKey("slave_id")) {
      String id = doc["slave_id"].as<String>();
      
      // Update the stored data for this slave ID
      for (int j = 0; j < NUM_FEATURES; j++) {
          // Store data using the specific slave ID as the key
          slaveDataMap[id][FEATURE_NAMES[j]] = doc[FEATURE_NAMES[j]].as<float>();
      }
      
      request->send(200, "text/plain", "Data Received");
    } else {
      request->send(400, "text/plain", "Bad Request / Invalid JSON");
    }
  });

  server.begin();
}

void setup() {
  Serial.begin(115200);
  setupWiFi();
  setupServer();
  lastTransmissionTime = millis();
}

void loop() {
  // Check if it's time to send the aggregated data to the Flask server
  if (millis() - lastTransmissionTime > transmissionInterval) {
    fuseAndSendToFlask();
    lastTransmissionTime = millis();
  }
}