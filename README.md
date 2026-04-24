# AuraControl

**Cross-platform AI Gesture Interaction Service** - Mouse control through head movement and gestures

## 📖 Project Introduction

AuraControl is an intelligent human-computer interaction system based on computer vision, which uses ordinary computer cameras to real-time capture users' facial features and gesture movements, converting them into operating system-level mouse control commands. This project is a computer vision course design project, adopting a modular architecture design with good scalability and maintainability.

## ✨ Core Features

### 🎯 Head Tracking Control
- **Facial Keypoint Tracking**: Using MediaPipe Face Mesh for high-precision facial feature point detection
- **Configurable Tracking Strategies**: Support single-point tracking (nose tip) and multi-point average tracking (nose cluster)
- **Non-linear Mouse Acceleration**: Dynamically adjust sensitivity based on head movement speed, achieving a balance between precise control and fast movement
- **Adaptive Signal Filtering**: Integrated One-Euro Filter adaptive low-pass filtering algorithm, effectively eliminating jitter while maintaining low-latency response

### 👆 Gesture Recognition Interaction
- **Pinch Click**: Detect pinch action between index finger and thumb to trigger mouse left click
- **Open Palm Pause**: Activate clutch mechanism through open palm gesture to temporarily pause head control
- **Multi-gesture Support**: Implement gesture classification based on MediaPipe GestureRecognizer

### 🔧 Intelligent Assistance Mechanisms
- **Dual Clutch System**: Support UI button click and keyboard spacebar to switch control status
- **Dead Zone Filtering**: Ignore minor head晃动 to avoid misoperations caused by physiological activities like breathing
- **Real-time Visual Feedback**: Provide debug interface showing tracking status, FPS, control mode, etc.
- **Performance Adaptive Optimization**: Dual-model concurrent inference with frame skipping strategy to ensure real-time requirements

## 🛠️ Technology Stack

| Technology Field | Technology Selection | Usage Description |
|-----------------|---------------------|-------------------|
| **Computer Vision** | OpenCV (opencv-python) | Video capture, image processing, interface rendering |
| **AI Inference** | MediaPipe Tasks API | Facial keypoint detection (FaceLandmarker), gesture recognition (GestureRecognizer) |
| **Numerical Calculation** | NumPy | Vector operations, coordinate transformation |
| **System Control** | pyautogui | Mouse movement, click operation encapsulation |
| **Testing Framework** | pytest | Unit testing, integration testing |

## 🏗️ System Architecture

### Three-layer Modular Design

```
┌─────────────────────────────────────────────────────────────┐
│                    main.py (Coordinator)                    │
│         Module initialization │ Main loop management │ Debug interface rendering │
└───────────────────────────┬─────────────────────────────────┘
                            │ Data flow
        ┌───────────────────┼───────────────────┐
        ↓                   ↓                   ↓
┌───────────────┐  ┌───────────────┐  ┌───────────────┐
│ perception.py │  │ processor.py  │ │ controller.py  │
│   (Perception Layer) │→ │   (Processing Layer) │→ │   (Control Layer) │
└───────────────┘  └───────────────┘  └───────────────┘
     │                    │                    │
 Dual-model inference    Coordinate mapping and filtering   OS operation execution
 Keypoint extraction     Mouse acceleration algorithm     Safety mechanisms
 Performance optimization Gesture state machine           Clutch management
```

**Architecture Design Principles**:
- **Strict Layering**: Each layer has clear responsibilities, no cross-layer dependencies
- **Perception Layer**: Only responsible for sensor data collection and AI inference output of original coordinates
- **Processing Layer**: Core algorithm center, responsible for coordinate mapping, signal processing, state management
- **Control Layer**: Pure executor, encapsulating underlying system calls
- **Coordinator**: The only entry point allowed to connect the three layers

## 📦 Installation and Deployment

### Environment Requirements
- Python 3.10+
- Camera device
- Windows / macOS / Linux

### Dependency Installation

```bash
pip install -r requirements.txt
```

### Model File Download

Need to download the following MediaPipe pre-trained models to `models/` directory:

1. **FaceLandmarker** (Facial Keypoint Detection)
   - Download link: [Google Storage](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task)
   - Save path: `models/face_landmarker.task`

2. **GestureRecognizer** (Gesture Recognition)
   - Download link: [Google Storage](https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task)
   - Save path: `models/gesture_recognizer.task`

## 🚀 Quick Start

```bash
python main.py
```

After startup, the program will automatically:
1. Load configuration file (`config.json`)
2. Initialize AI models and camera device
3. Display debug window and start real-time tracking

## 🎮 Operation Guide

### Basic Control

| Operation Method | Function Description | Application Scenario |
|-----------------|---------------------|----------------------|
| **Head Movement** | Control mouse cursor position | Daily cursor navigation |
| **Index Finger + Thumb Pinch** | Trigger mouse left click | Button, link click |
| **Open Palm** | Pause head control (clutch) | When temporary control pause is needed |

### Keyboard Shortcuts

| Key | Function |
|-----|----------|
| `Space` | Toggle clutch status (on/off) |
| `B` | Show/hide UI clutch button |
| `Q` | Exit program |

## ⚙️ Configuration Instructions

Edit `config.json` to customize system parameters:

### Main Configuration Items

```json
{
  "perception": {
    "tracking_mode": "nose_tip",      // Tracking mode: nose_tip/nose_cluster/face_center/custom
    "skip_frames": 2                   // Gesture detection frame skip interval
  },
  "processor": {
    "filter_type": "one_euro",         // Filter type: one_euro/hamming/ema
    "mouse_acceleration": {            // Mouse acceleration parameters
      "base_gain": 1.5,                // Base gain coefficient
      "threshold": 0.1,                // Acceleration threshold
      "accel_factor": 2.0              // Acceleration factor
    },
    "dead_zone": 0.02,                 // Dead zone threshold (eliminate minor jitter)
    "click_threshold": 0.05            // Click trigger distance threshold
  }
}
```

### Filter Selection Recommendations

| Scenario | Recommended Filter | Features |
|----------|-------------------|----------|
| **General Scenario** | one_euro | Adaptive delay, balance between smoothness and response speed |
| **Strong Anti-interference** | hamming | Fixed delay, maximum noise suppression |
| **Low Latency Requirements** | ema | Minimum delay, moderate smoothing |

## 📂 Project Structure

```
MyCVProject/
├── src/                          # Source code directory
│   ├── perception.py             # Perception layer: camera capture + AI inference
│   ├── processor.py              # Processing layer: coordinate mapping + algorithm processing
│   ├── controller.py             # Control layer: mouse operation encapsulation
│   ├── config.py                 # Configuration management module
│   ├── pipeline_base.py          # Pipeline orchestrator infrastructure
│   ├── perception_stage.py       # Pipeline perception stage
│   ├── processing_stage.py       # Pipeline processing stage
│   ├── controller_stage.py       # Pipeline control stage
│   └── utils/                    # Tool library
│       ├── smoothing.py          # Traditional filter implementation (Hamming/EMA)
│       └── one_euro_filter.py    # One-Euro adaptive filter
├── tests/                        # Test suite
│   ├── test_perception.py        # Perception layer unit tests
│   ├── test_processor.py         # Processing layer unit tests
│   ├── test_controller.py        # Control layer unit tests
│   ├── test_one_euro_filter.py   # Filter专项测试
│   └── test_integration.py       # Integration tests
├── models/                       # AI model file directory
├── docs/superpowers/             # Design specifications and implementation plans
├── docs/DESIGN_DOCUMENT.md       # System design document
├── config.json                   # System configuration file
├── main.py                       # Main program entry
├── requirements.txt              # Python dependency list
└── README.md                     # Project description document
```

## 🧪 Development and Testing

Run the complete test suite:

```bash
pytest tests/ -v
```

Run specific module tests:

```bash
# Perception layer tests
pytest tests/test_perception.py -v

# Processing layer tests
pytest tests/test_processor.py -v

# Filter tests
pytest tests/test_one_euro_filter.py -v

# Integration tests
pytest tests/test_integration.py -v
```

## 🎯 Design Highlights

### 1. Modular Decoupling Architecture
Adopting strict perception-processing-control three-layer separation, each module is independently testable and replaceable, reserving clear interface boundaries for future C++ migration.

### 2. Adaptive Signal Processing
Integrating One-Euro Filter algorithm, dynamically adjusting filtering strength based on motion speed, solving the "smoothness vs. delay" contradiction of traditional fixed-parameter filters.

### 3. Multi-strategy Tracking System
Supporting multiple facial keypoint tracking strategies (nose tip single point, multi-point average), which can be flexibly switched according to usage scenarios, balancing stability and accuracy.

### 4. Performance Optimization System
- Dual-model concurrent inference (FaceLandmarker + GestureRecognizer)
- Adaptive frame skipping strategy (gesture detection on-demand frequency reduction)
- Real-time FPS monitoring and degradation protection

### 5. Fault Tolerance and Safety Mechanisms
- Fail-Safe security exit (mouse moves to screen corner to automatically release control)
- Dual clutch protection (gesture + keyboard)
- Exception capture and graceful degradation

## 📊 Performance Indicators

> ⚠️ **The following data is based on v3 (fix3) version actual measurement**, test environment: Windows 11 + Intel i7 + 8GB RAM + 720p camera
> Actual performance may vary due to hardware configuration and operating environment

| Indicator | Target Value | Actual Value | Description |
|-----------|-------------|--------------|-------------|
| **Frame Rate** | ≥25 FPS | **28.5 FPS** | Real-time guarantee under dual-model concurrency (+100% improvement) |
| **Tracking Accuracy** | ±0.5-2 pixels | **±4 pixels** | Jitter amplitude after Hamming window filtering |
| **Algorithm Delay** | <0.05ms/frame | **<0.05ms/frame** | Single frame processing time (excluding model inference) |
| **Jitter Suppression Rate** | ≥60% | **67%** | Static state noise attenuation (±12px → ±4px) |
| **Click Response Delay** | <100ms | **<100ms** | End-to-end delay from pinch to click execution |

## 🚀 Project Evolution History

### Version Roadmap

```
v0 (Initial Version)
├─ Monolithic architecture, FPS ~14
├─ EMA filtering + absolute coordinate mapping
└─ Basic functionality available
    ↓
v1 (fix1: Industrial-grade performance optimization) ✅
├─ FPS 14 → 28.5 (+100% breakthrough)
├─ ThreadPoolExecutor parallelization
├─ Hamming WMA replacing EMA filtering
├─ Incremental mouse movement mode
├─ 4 pluggable acceleration curves (Linear/Sigmoid/Quadratic/Cubic)
├─ Exception safe exit + configuration hot reload
└─ Performance monitoring dashboard foundation
    ↓
v2 (fix2: Pipeline orchestration refactoring) ✅
├─ Pipeline Orchestrator pattern introduction
├─ _tick() method reduced from 50+ lines to 36 lines (-28%)
├─ Cyclomatic complexity reduced from ≈15 to ~5 (-67%)
├─ 4 independent Stages (Perception/Processing/Controller/Visualization)
├─ PerformanceMonitor component
├─ Gesture confidence visualization
└─ Architecture matching degree: 88/100 (A-)
    ↓
v3 (fix3: Keyboard control system fix) ✅
├─ Dual keyboard system conflict resolution (pynput + cv2 hybrid mode)
├─ Space/G/B/R key global response fix
├─ Calibration process logic defect fix
└─ All tests passed, no regression
```

### Core Technical Breakthroughs

| Stage | Key Innovation | Technical Value |
|-------|---------------|----------------|
| **Fix1** | Parallel dual-model inference | Solve FPS bottleneck, achieve real-time requirements |
| **Fix1** | Hamming window filtering | Linear phase response, eliminate EMA's nonlinear delay |
| **Fix1** | Pluggable strategy pattern | Support runtime switching of acceleration curves, flexible adaptation to scenarios |
| **Fix2** | Pipeline orchestration architecture | Eliminate God object anti-pattern, improve maintainability to industrial level |
| **Fix2** | PerformanceMonitor | Data-driven performance analysis capability |
| **Fix3** | Hybrid keyboard system | Solve global hotkey and window focus conflict issues |

### Architecture Maturity Assessment

| Dimension | Initial Version | Current Version | Improvement |
|-----------|----------------|----------------|-------------|
| **Code Quality** | 5.5/10 | **8.8/10** | **+60%** |
| **Performance** | 14 FPS | **28.5 FPS** | **+104%** |
| **Architecture Specification** | Not evaluated | **88/100 (A-)** | Reaching quasi-industrial standard |
| **Testability** | Low (monolithic coupling) | **High (Pipeline decoupling)** | Significant improvement |
| **Documentation Completeness** | Basic | **Comprehensive** | Added 800+ lines of design documentation |

## 📚 Related Documents

- [Detailed Design Document](docs/superpowers/specs/2026-04-03-aura-control-design.md) - Complete system design specifications
- [Implementation Plan Document](docs/superpowers/plans/2026-04-03-aura-control-implementation.md) - Phased implementation details
- [Technical Research Report](findings.md) - Facial-keypoint-tracking skill application research
- [One-Euro Filter Integration Solution](one_euro_filter_integration/findings.md) - Adaptive filtering algorithm research

## 📄 License

MIT License

---

**Development Team**: AuraControl Team  
**Project Period**: Computer Vision Course Project, Spring Semester 2026  
**Last Updated**: 2026-04-24