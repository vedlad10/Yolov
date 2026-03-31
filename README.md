# Target-Specific Object Detection & Tracking System
## Roboyaan Competition - Software Domain Task

A production-grade real-time object detection and tracking system with voice command support.

### Features

✅ **Core Functionality**
- Real-time YOLO object detection
- DeepSORT multi-object tracking
- Target-specific filtering (only track what you ask for)
- Persistent tracking IDs across frames

✅ **Bonus Features** (All Included!)
- 🎤 Voice command input (Whisper speech-to-text)
- 📊 FPS monitoring and performance dashboard
- 🎯 Multi-target tracking (track multiple objects simultaneously)
- 📈 Tracking stability metrics
- 🔁 Automatic re-identification after occlusion

### Architecture

```
Camera Input
    ↓
[YOLO Detection] ← Detects all objects in frame
    ↓
[Target Filter] ← Filters to match user's target
    ↓
[DeepSORT Tracking] ← Maintains persistent IDs
    ↓
[Tracking Registry] ← Manages multi-target state
    ↓
[Visualization] ← Draws boxes + telemetry dashboard
    ↓
Display (OpenCV Window)

Parallel: Voice Command Thread
    Audio Input → Whisper Transcription → Target Parser → Update Filter
```

### Project Structure

```
robo2/
├── main.py                    # Main entry point
├── config.py                  # Configuration & hyperparameters
├── install_dependencies.py    # Dependency installer
├── requirements.txt           # Package list
│
├── collectors/                # Data collection
│   ├── camera_feed.py        # Camera input
│   └── audio_input.py        # Audio capture + voice processing
│
├── detectors/                 # Object detection
│   ├── yolo_detector.py      # YOLO wrapper
│   └── filter.py             # Target matching & filtering
│
├── trackers/                  # Multi-object tracking
│   ├── sort_tracker.py       # DeepSORT wrapper
│   └── registry.py           # Multi-target registry
│
├── visualizers/               # Rendering & display
│   ├── render.py             # Bounding box drawing
│   └── dashboard.py          # Telemetry overlay
│
└── utils/                     # Utilities
    └── performance.py        # FPS & timing metrics
```

### Quick Start

#### 1. Setup Environment (Windows)

```powershell
# Navigate to project directory
cd C:\Users\DELL\Desktop\robo2

# Activate virtual environment (if exists)
.\env\Scripts\Activate.ps1

# Install dependencies
python install_dependencies.py
```

#### 2. Run the System

```powershell
python main.py
```

#### 3. Use Voice Commands (No Keyboard!)

Once running, speak commands like:
- "track bottle" → finds and tracks bottle
- "find person" → tracks person
- "track person and laptop" → tracks both simultaneously
- "search for book" → tracks book

#### 4. Keyboard Controls

- `q` - Quit application
- `c` - Clear all targets (stop tracking)
- `s` - Take screenshot

### Configuration

Edit `config.py` to customize:

- **YOLO Model**: `yolов8n` (fast) → `yolов8x` (accurate)
- **Tracking Parameters**: `max_age`, `min_hits`
- **Voice Model**: `tiny` (fast) → `large` (accurate)
- **Display Settings**: Window size, colors, trajectory display
- **Performance**: Frame skipping, FP16 precision, adaptive resolution

### Performance Targets

- **Speed**: 30+ FPS on GPU, 20+ FPS on CPU
- **Accuracy**: 85%+ confidence threshold
- **Stability**: Zero ID switches on clear scenes
- **Re-identification**: Automatic after brief occlusion

### Key Components Explained

#### YOLOv8m
- Medium-sized model: balanced speed/accuracy
- Detects 80 COCO classes (person, bottle, laptop, etc.)
- Pre-trained weights auto-downloaded on first run

#### DeepSORT
- Hungarian algorithm for frame-to-frame matching
- Appearance features (CNN) for robust tracking
- Re-identification capability when objects leave/re-enter

#### Whisper (Voice)
- Base model: 77MB, ~4x faster than large
- Supports 99 languages
- Non-blocking background thread (doesn't freeze tracking)

#### Telemetry Dashboard
- **FPS**: Real-time frames per second
- **Inference Time**: YOLO detection speed
- **Tracking Time**: DeepSORT update speed
- **Active Objects**: Live count by class
- **ID Switches Avoided**: Tracking quality metric
- **Re-ID Events**: Object re-identification count

### Troubleshooting

**Camera not detected**
```powershell
# Check camera device ID (usually 0)
# Try different IDs in config.py: CAMERA_CONFIG["camera_id"]
```

**GPU not detected**
```powershell
# Check PyTorch installation
python -c "import torch; print(torch.cuda.is_available())"

# If False, reinstall: pip install torch torchvision torchaudio
```

**Whisper too slow**
```python
# In config.py, reduce model:
VOICE_CONFIG["whisper_model"] = "tiny"  # or "base"
```

**Low FPS**
```python
# In config.py, enable frame skipping:
PERFORMANCE_CONFIG["frame_skip"] = 1  # Process every 2nd frame
```

### Advanced Features

#### Multi-Target Tracking
```
Voice: "track person and bottle"
→ Simultaneously tracks all detected persons and bottles
→ Independent ID assignment per object
```

#### Trajectory Visualization
```
After 5+ frames tracking an object:
→ Dots appear showing object's path
→ Fade effect shows temporal history
→ Helps verify tracking stability
```

#### Occlusion Recovery
```
When object briefly hidden:
→ DeepSORT predicts trajectory
→ Dashed box shows predicted position
→ Upon re-emergence, automatically re-identified
→ Counts as Re-ID event (shown in dashboard)
```

### Competition Submission Checklist

- [ ] All bonus features working
- [ ] Runs 60+ seconds without crashes/memory leaks
- [ ] Voice commands recognized with different accents
- [ ] Dashboard displays all metrics
- [ ] FPS > 20 on target hardware
- [ ] Comment and docstring coverage >80%
- [ ] Clean git history with meaningful commits

### Future Enhancements

1. **Multi-Camera Support** - Track across camera feeds
2. **GPU Memory Optimization** - Reduce model size further
3. **Custom Model Training** - Fine-tune YOLO on custom classes
4. **Gesture Control** - Add hand pose recognition
5. **Cloud Integration** - Stream tracking data to server

### References

- [Ultralytics YOLO Docs](https://docs.ultralytics.com/)
- [DeepSORT Paper](https://arxiv.org/abs/1703.07402)
- [OpenAI Whisper](https://github.com/openai/whisper)
- [OpenCV Docs](https://docs.opencv.org/)

### License

Roboyaan Competition 2026

---

**Built with ❤️ for competition excellence**
