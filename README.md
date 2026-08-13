# TransitVision 🚨🌐

**A Self-Sustainable Multi-Node Hazard Detection System**

TransitVision is an offline-first disaster-monitoring prototype that collects environmental data from distributed ESP32 sensor nodes, aggregates the readings at a master/gateway node, performs machine-learning-based hazard classification, and presents the results through a local dashboard.

> **Project status:** This repository packages the project files, prototype firmware, ML pipeline, dashboard, datasets, presentation, report, and selected project media from the original project archive.

## 📸 Project preview

### System architecture

![TransitVision architecture](media/architecture.jpg)

### Prototype hardware

![TransitVision hardware](media/hardware_setup.jpg)

## 🎯 Problem

During floods, landslides, earthquakes, and other disasters, Internet, Wi-Fi, and mobile communication infrastructure can become unreliable. Rescue teams may therefore lose access to real-time ground conditions.

TransitVision is designed around a self-sustaining local sensor network so that environmental information can continue to be collected and analyzed without depending on the public Internet.

## 💡 Solution

The project combines:

- **ESP32 sensor nodes** for distributed sensing
- **Wireless node-to-gateway communication**
- **LoRa long-range forwarding** in the intended architecture
- **Local machine-learning classification**
- **Python/Streamlit monitoring dashboard**
- **Offline operation**
- **Solar/self-sustaining power concept**

### Intended data flow

```text
+-------------------+       Wireless        +----------------------+
| ESP32 Sensor Node | --------------------> | Master / Gateway     |
| Temperature       |                       | Data aggregation     |
| Humidity          |                       | Sensor fusion        |
| Pressure          |                       +----------+-----------+
| Soil moisture     |                                  |
| Vibration         |                                  | LoRa
+-------------------+                                  v
                                                +----------------+
                                                | Local ML       |
                                                | Classifier     |
                                                +-------+--------+
                                                        |
                                                        v
                                                +----------------+
                                                | Streamlit      |
                                                | Dashboard      |
                                                +----------------+
```

## 🧠 Hazard classes

The ML pipeline uses the following label map:

| ID | Class |
|---:|---|
| 0 | No Calamity |
| 1 | Flood |
| 2 | Landslide |
| 3 | Earthquake |
| 4 | Tsunami |
| 5 | Storm |
| 6 | Drought |

## 🗂️ Repository structure

```text
TransitVision/
│
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
│
├── docs/
│   ├── TransitVision_Presentation.pptx
│   └── TransitVision_Project_Report.pdf
│
├── media/
│   ├── architecture.jpg
│   ├── hardware_setup.jpg
│   ├── prototype_board.jpg
│   ├── live_demo.jpg
│   └── project_exhibition.jpg
│
├── firmware/
│   ├── README.md
│   └── esp32/
│       ├── ESP32_Calamity_Master.ino
│       └── ESP32_Calamity_Slave.ino
│
├── ml/
│   ├── train.py
│   ├── realtime_predict.py
│   ├── serial_realtime_feed.py
│   ├── parse_existing_raw_csv.py
│   ├── add_label.py
│   ├── test_model_on_csv.py
│   ├── label_map.json
│   │
│   ├── models/
│   │   ├── rf_pipeline.joblib
│   │   └── rf_pipeline_label_map.json
│   │
│   └── data/
│       ├── demo_training.csv
│       ├── esp32_data.csv
│       ├── esp32_labeled.csv
│       ├── esp32_parsed.csv
│       └── realtime_parsed.csv
│
├── dashboard/
│   └── streamlit_dashboard.py
│
└── results/
    └── realtime_results.csv
```

## 🛠️ Hardware

The prototype/project architecture uses ESP32-based sensor nodes and environmental sensing. Depending on the prototype revision, the sensor set includes:

- ESP32 development boards
- Temperature/humidity sensing
- Atmospheric pressure sensing
- Soil-moisture sensing
- Vibration sensing
- LoRa communication hardware
- Solar/power subsystem concept

The exact hardware configuration and architecture are documented in `docs/TransitVision_Project_Report.pdf` and `docs/TransitVision_Presentation.pptx`.

## 💻 Software stack

- Arduino IDE / ESP32 Arduino core
- C/C++ firmware
- Python
- NumPy
- Pandas
- Scikit-learn
- Joblib
- PySerial
- Streamlit
- Matplotlib
- Flask components used by the prototype pipeline

## 🚀 Quick start

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/TransitVision.git
cd TransitVision
```

### 2. Create a Python virtual environment

**Windows:**

```bash
python -m venv .venv
.venv\Scripts\activate
```

**Linux/macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit dashboard

From the repository root:

```bash
streamlit run dashboard/streamlit_dashboard.py
```

The dashboard is configured to use:

```text
ml/data/esp32_data.csv
```

by default. A different CSV can be selected from the dashboard sidebar.

## 🤖 Train the ML model

The included training script supports synthetic-data generation and model training.

Generate demo data:

```bash
python ml/train.py generate
```

Train a Random Forest model:

```bash
python ml/train.py train --csv ml/data/demo_training.csv --label label --out ml/models/rf_pipeline.joblib
```

If your environment has `imbalanced-learn` installed, SMOTE balancing can also be used:

```bash
python ml/train.py train --csv ml/data/demo_training.csv --label label --out ml/models/rf_pipeline.joblib --use-smote
```

## 📡 Realtime prediction

For a CSV simulation:

```bash
python ml/train.py run --load-model ml/models/rf_pipeline.joblib --simulate --csv ml/data/demo_training.csv
```

For ESP32 serial data:

```bash
python ml/realtime_predict.py
```

Change the serial port inside `ml/realtime_predict.py` if required, for example:

```text
COM6
```

or run the serial-alignment utility:

```bash
python ml/serial_realtime_feed.py --port COM6 --baud 115200 --pipeline ml/models/rf_pipeline.joblib
```

## 🔌 ESP32 firmware setup

1. Open the required `.ino` file in Arduino IDE.
2. Install the required ESP32 board support.
3. Install the libraries listed in `firmware/README.md`.
4. Set the Wi-Fi/network parameters in the firmware.
5. Set unique slave IDs for different sensor nodes.
6. Select the correct ESP32 board and COM port.
7. Upload the slave firmware to the sensor nodes.
8. Upload the master firmware to the gateway ESP32.
9. Open Serial Monitor at **115200 baud**.
10. Start the Python ML/dashboard components.

### ⚠️ Important prototype note

The project presentation describes an **ESP-NOW + LoRa offline architecture**, while the archived firmware included with the project currently contains a **Wi-Fi/HTTP prototype data path**. This repository deliberately preserves the supplied implementation rather than falsely presenting Wi-Fi/HTTP code as completed ESP-NOW/LoRa firmware.

## 📊 Dashboard

The Streamlit dashboard can:

- Load ESP32 CSV logs
- Parse JSON embedded in log fields
- Normalize duplicate columns
- Display incoming sensor data
- Support live/refresh-style monitoring
- Provide a local monitoring interface without requiring a cloud dashboard

## 📁 Documentation

The complete project presentation and report are included under `docs/`.

- `TransitVision_Presentation.pptx` — presentation deck
- `TransitVision_Project_Report.pdf` — project report

Selected prototype and demonstration images are included under `media/`.

## 🔐 Before making the repository public

Do **not** commit:

- Real Wi-Fi passwords
- API keys
- Private tokens
- Personal credentials
- Private cloud URLs
- Private datasets
- Local machine paths containing sensitive information

The included firmware uses placeholders such as:

```cpp
YOUR_WIFI_SSID
YOUR_WIFI_PASSWORD
```

Keep those as placeholders in a public repository.

## 👥 Team

**TransitVision**

- Aishwarya S
- Diya Ballal
- Lavanya R

## 📜 License

Released under the MIT License. See `LICENSE`.

## ⭐ Suggested GitHub repository description

> Offline multi-node disaster monitoring using ESP32, wireless sensing, LoRa, local ML classification, and a Streamlit dashboard.
