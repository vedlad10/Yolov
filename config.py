"""
Configuration file for Target-Specific Object Detection & Tracking System
"""

# ============================================================================
# YOLO Detection Configuration
# ============================================================================
YOLO_CONFIG = {
    "model_name": "yolov8m",  # Options: yolov8n, yolov8s, yolov8m, yolov8l, yolov8x
    "confidence_threshold": 0.5,  # Detection confidence threshold
    "iou_threshold": 0.45,  # NMS IOU threshold
    "device": "cuda",  # Options: cuda, cpu (auto-detected)
    "half_precision": True,  # Use FP16 for faster inference
    "imgsz": 416,  # Inference size
}

# ============================================================================
# DeepSORT Tracking Configuration
# ============================================================================
TRACKER_CONFIG = {
    "max_age": 10,  # Maximum frames to keep track without detection
    "min_hits": 3,  # Number of hits needed to create track
    "iou_threshold": 0.3,  # IoU threshold for matching
    "max_iou_distance": 0.7,  # Max distance for IoU matching
    "max_euclidean_distance": 0.7,  # Max distance for appearance matching
}

# ============================================================================
# Voice Command Configuration
# ============================================================================
VOICE_CONFIG = {
    "whisper_model": "base",  # Options: tiny, base, small, medium, large
    "sample_rate": 16000,  # Audio sample rate
    "chunk_duration": 2.0,  # Seconds per audio chunk
    "language": "en",  # Language code
    "confidence_threshold": 0.7,  # Minimum transcription confidence
}

# ============================================================================
# Camera Configuration
# ============================================================================
CAMERA_CONFIG = {
    "camera_id": 0,  # Camera device ID (0 for default)
    "frame_width": 1280,  # Input frame width
    "frame_height": 720,  # Input frame height
    "fps": 30,  # Target FPS
    "auto_scale": True,  # Auto-scale resolution based on GPU
}

# ============================================================================
# Display Configuration
# ============================================================================
DISPLAY_CONFIG = {
    "display_width": 1280,
    "display_height": 720,
    "window_name": "Target Tracker - Roboyaan Competition",
    "show_dashboard": True,  # Show telemetry overlay
    "show_trajectory": True,  # Draw trajectory history
    "trajectory_length": 15,  # Number of past positions to show
    "box_thickness": 2,
    "text_thickness": 1,
    "text_scale": 0.6,
}

# ============================================================================
# Performance & Optimization
# ============================================================================
PERFORMANCE_CONFIG = {
    "fps_averaging_window": 30,  # Frames to average for FPS calculation
    "target_fps": 30,  # Target FPS
    "frame_skip": 0,  # Skip every Nth frame (0 = no skipping)
    "monitor_memory": True,  # Monitor GPU memory usage
    "enable_profiling": False,  # Display timing breakdown
}

# ============================================================================
# COCO Dataset Classes (80 classes for YOLOv8)
# ============================================================================
COCO_CLASSES = {
    0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 4: "airplane",
    5: "bus", 6: "train", 7: "truck", 8: "boat", 9: "traffic light",
    10: "fire hydrant", 11: "stop sign", 12: "parking meter", 13: "bench",
    14: "cat", 15: "dog", 16: "horse", 17: "sheep", 18: "cow", 19: "elephant",
    20: "bear", 21: "zebra", 22: "giraffe", 23: "backpack", 24: "umbrella",
    25: "handbag", 26: "tie", 27: "suitcase", 28: "frisbee", 29: "skis",
    30: "snowboard", 31: "sports ball", 32: "kite", 33: "baseball bat",
    34: "baseball glove", 35: "skateboard", 36: "surfboard", 37: "tennis racket",
    38: "bottle", 39: "wine glass", 40: "cup", 41: "fork", 42: "knife",
    43: "spoon", 44: "bowl", 45: "banana", 46: "apple", 47: "sandwich",
    48: "orange", 49: "broccoli", 50: "carrot", 51: "hot dog", 52: "pizza",
    53: "donut", 54: "cake", 55: "chair", 56: "couch", 57: "potted plant",
    58: "bed", 59: "dining table", 60: "toilet", 61: "tv", 62: "laptop",
    63: "mouse", 64: "remote", 65: "keyboard", 66: "microwave", 67: "oven",
    68: "toaster", 69: "sink", 70: "refrigerator", 71: "book", 72: "clock",
    73: "vase", 74: "scissors", 75: "teddy bear", 76: "hair drier", 77: "toothbrush",
    78: "unused", 79: "unused"
}

# ============================================================================
# Color Palette for Visualization
# ============================================================================
COLOR_PALETTE = {
    "high_confidence": (0, 255, 0),  # Green for >85% confidence (BGR)
    "medium_confidence": (0, 165, 255),  # Orange for 50-85%
    "low_confidence": (0, 0, 255),  # Red for <50%
    "text": (255, 255, 255),  # White text
    "trajectory": (150, 150, 255),  # Light red for trajectory
    "background": (0, 0, 0),  # Black for telemetry background
}

# ============================================================================
# Logging Configuration
# ============================================================================
LOG_CONFIG = {
    "enable_logging": True,
    "log_level": "INFO",  # Options: DEBUG, INFO, WARNING, ERROR
    "log_file": "target_tracker.log",
}


def get_device():
    """Auto-detect GPU availability and set device"""
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


# ============================================================================
# Adaptive Configuration based on Device
# ============================================================================
def adapt_config_to_device():
    """Adapt configuration based on available GPU"""
    device = get_device()
    YOLO_CONFIG["device"] = device
    
    if device == "cpu":
        # Reduce resolution and model size for CPU
        YOLO_CONFIG["model_name"] = "yolov8n"  # Use nano model
        YOLO_CONFIG["imgsz"] = 320
        CAMERA_CONFIG["auto_scale"] = True
        PERFORMANCE_CONFIG["frame_skip"] = 1
    
    return device
