# FireScout: Rescue Intelligence

FireScout is an experimental Raspberry Pi rover prototype for monitoring fire and smoke during search-and-rescue missions. Its live dashboard shows annotated camera footage, tracks detected people, and displays a rescue-priority score for each room.

> **Safety:** FireScout is a research prototype and has no life-safety certification. Calibrate the sensors and risk thresholds before evaluating results. Never rely on FireScout as the sole basis for emergency decisions.

## Demo

![FireScout dashboard showing flame detection](assets/fire-scout-demo.jpeg)

[Watch the short demo clip](assets/fire-scout-demo-short.mp4)

## Features

- Detects people, smoke, and flames from a Raspberry Pi camera, USB webcam, or video file.
- Tracks people across frames and rooms.
- Estimates smoke severity and calculates room-level rescue priorities.
- Records mission events and saves snapshots.
- Displays the annotated video stream on a live dashboard.
- Supports serial sensor input and simulated readings for dashboard development.

## System architecture

Click the diagram to open the interactive view.

[![FireScout architecture diagram](https://gitdiagram.com/idhant-mehta/project-r.e.s.c.u.e./diagram.png)](https://gitdiagram.com/idhant-mehta/project-r.e.s.c.u.e.?utm_source=readme&utm_medium=picture)

## Hardware

- Raspberry Pi 4 or a compatible Linux computer
- Raspberry Pi camera or USB webcam for live video
- Optional ESP32 or another sensor board with a serial connection
- Optional buzzer for local fire alerts

### Rover prototype

![Four-wheel rescue rover with exposed electronics on the chassis](assets/rescue-rover-prototype.png)

*The assembled rover during camera and sensor testing.*

### Enclosure concept

![Concept rendering of the rover enclosure with raised camera and sensor mounts](assets/rescue-rover-covered-enclosure.png)

*Proposed protective top cover with raised mounts for the camera and sensors.*

## Setup

Run the commands for your platform from the repository root.

### Raspberry Pi

On 64-bit Raspberry Pi OS, the setup script installs camera dependencies using the system package manager.

```bash
chmod +x setup.sh
./setup.sh
source venv/bin/activate
```

### Other Linux systems or macOS

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### Model weights

The model checkpoints are distributed separately. Before starting FireScout, place these three files in the repository root using the names specified in [firescout/config.yaml](firescout/config.yaml).

```text
yolov8n.pt
fire_yolov8n.pt
fire_vs_light.pt
```

## Run

With the virtual environment active, choose the command that matches your setup.

### Automatic camera selection

```bash
python -m firescout
```

### USB webcam with simulated sensors

```bash
python -m firescout --source 0 --simulate-sensors
```

### ESP32 connected over serial

```bash
python -m firescout --serial /dev/serial0
```

## Dashboard and mission data

Open the [local dashboard](http://localhost:8080) on the computer running FireScout. From another device on the same network, replace `localhost` with the Raspberry Pi’s IP address and keep port `8080`.

FireScout saves mission logs and snapshots in the mission data directory configured in [firescout/config.yaml](firescout/config.yaml).

## Project layout

| Path | Purpose |
|---|---|
| `firescout/` | Dashboard, camera input, detection, tracking, smoke estimation, sensors, and mission records |
| `pi/` | Raspberry Pi camera streaming utility |
| `rescue_detector.py`, `live_detector.py`, `flame_detector.py` | Standalone detection workflows |
| `train_fire_model.py` | Fire detection model training |
| `experiments/` | Smoke and flame evaluation scripts |
| [docs/00_system_design.md](docs/00_system_design.md) | System design and calibration notes |

## Calibration and limitations

The default smoke and risk thresholds are starting values. Calibrate them for the camera, sensors, and environment used in each evaluation. Use simulated sensor readings only for dashboard development and exclude them from reported measurements.
