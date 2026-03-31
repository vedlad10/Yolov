"""
YOLO Detection wrapper
"""

import cv2
import numpy as np
from utils.performance import TimerContext


class YOLODetector:
    """YOLO-based object detector"""
    
    def __init__(self, config):
        """
        Initialize YOLO detector
        
        Args:
            config: Configuration dictionary from config.py
        """
        self.config = config
        self.model = None
        self.device = config["device"]
        self.confidence_threshold = config["confidence_threshold"]
        self.iou_threshold = config["iou_threshold"]
        
        self._load_model()
    
    def _load_model(self):
        """Load YOLO model"""
        try:
            from ultralytics import YOLO
            
            model_name = self.config["model_name"]
            print(f"Loading {model_name} model...")
            
            self.model = YOLO(f"{model_name}.pt")
            self.model.to(self.device)
            
            print(f"✓ Model loaded on {self.device}")
            
        except ImportError:
            raise ImportError(
                "ultralytics not installed. "
                "Install with: pip install ultralytics"
            )
        except Exception as e:
            print(f"✗ Failed to load model: {e}")
            raise
    
    def detect(self, frame, performance_monitor=None):
        """
        Detect objects in frame
        
        Args:
            frame: Input frame (BGR image)
            performance_monitor: Performance monitor object (optional)
        
        Returns:
            List of detections with format:
            [{'class': int, 'class_name': str, 'confidence': float, 
              'box': [x1, y1, x2, y2]}, ...]
        """
        def record_time(elapsed_ms):
            if performance_monitor:
                performance_monitor.record_inference_time(elapsed_ms)
        
        with TimerContext(callback=record_time):
            # Run detection
            results = self.model(
                frame,
                conf=self.confidence_threshold,
                iou=self.iou_threshold,
                device=self.device,
                half=self.config.get("half_precision", True),
                imgsz=self.config.get("imgsz", 416),
                verbose=False
            )
        
        # Parse results
        detections = []
        if results and len(results) > 0:
            boxes = results[0].boxes
            
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                class_id = int(box.cls[0].item())
                confidence = float(box.conf[0].item())
                
                # Get class name from COCO classes
                from config import COCO_CLASSES
                class_name = COCO_CLASSES.get(class_id, f"Unknown_{class_id}")
                
                detections.append({
                    'class': class_id,
                    'class_name': class_name,
                    'confidence': confidence,
                    'box': [int(x1), int(y1), int(x2), int(y2)]
                })
        
        return detections
    
    def get_model_info(self):
        """Get model information"""
        if self.model:
            return {
                'model_name': self.config["model_name"],
                'device': self.device,
                'classes': 80  # COCO has 80 classes
            }
        return None
