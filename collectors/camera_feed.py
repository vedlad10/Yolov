"""
Camera feed capture
"""

import cv2
import numpy as np


class CameraCapture:
    """Handle camera input and frame capture"""
    
    def __init__(self, config):
        """
        Initialize camera capture
        
        Args:
            config: Configuration dictionary from config.py
        """
        self.config = config
        self.cap = None
        self.frame_count = 0
        self.original_size = None
        self.current_size = None
        
        self._initialize_camera()
    
    def _initialize_camera(self):
        """Initialize camera and set properties"""
        camera_id = self.config.get("camera_id", 0)
        
        try:
            self.cap = cv2.VideoCapture(camera_id)
            
            if not self.cap.isOpened():
                raise RuntimeError(f"Failed to open camera {camera_id}")
            
            # Set camera properties
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.get("frame_width", 1280))
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.get("frame_height", 720))
            self.cap.set(cv2.CAP_PROP_FPS, self.config.get("fps", 30))
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Minimize buffering for real-time
            
            # Get actual frame size
            actual_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self.original_size = (actual_width, actual_height)
            self.current_size = self.original_size
            
            print(f"✓ Camera initialized: {actual_width}x{actual_height} @ "
                  f"{self.cap.get(cv2.CAP_PROP_FPS):.1f} FPS")
            
        except Exception as e:
            print(f"✗ Failed to initialize camera: {e}")
            raise
    
    def read(self):
        """
        Read next frame from camera
        
        Returns:
            Tuple (success: bool, frame: np.ndarray or None)
        """
        if not self.cap:
            return False, None
        
        ret, frame = self.cap.read()
        
        if ret:
            self.frame_count += 1
            return True, frame
        
        return False, None
    
    def get_frame_count(self):
        """Get number of frames read"""
        return self.frame_count
    
    def get_frame_size(self):
        """Get current frame size (W, H)"""
        return self.current_size
    
    def get_fps(self):
        """Get camera FPS"""
        if self.cap:
            return self.cap.get(cv2.CAP_PROP_FPS)
        return 0
    
    def release(self):
        """Release camera resources"""
        if self.cap:
            self.cap.release()
            print("✓ Camera released")
    
    def __enter__(self):
        """Context manager entry"""
        return self
    
    def __exit__(self, *args):
        """Context manager exit"""
        self.release()


class FrameBuffer:
    """Buffer for managing frames with optional skipping"""
    
    def __init__(self, skip_frames=0):
        """
        Initialize frame buffer
        
        Args:
            skip_frames: Skip every Nth frame for performance (0 = no skipping)
        """
        self.skip_frames = skip_frames
        self.frame_counter = 0
        self.last_processed_frame = None
    
    def should_process(self):
        """Check if current frame should be processed"""
        self.frame_counter += 1
        
        if self.skip_frames == 0:
            return True
        
        return self.frame_counter % (self.skip_frames + 1) == 0
    
    def get_frame_counter(self):
        """Get total frames seen"""
        return self.frame_counter
