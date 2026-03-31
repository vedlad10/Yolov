"""
Performance monitoring and metrics tracking
"""

import time
from collections import deque
import numpy as np


class PerformanceMonitor:
    """Track FPS, inference time, and performance metrics"""
    
    def __init__(self, window_size=30):
        self.window_size = window_size
        self.frame_times = deque(maxlen=window_size)
        self.inference_times = deque(maxlen=window_size)
        self.tracking_times = deque(maxlen=window_size)
        self.rendering_times = deque(maxlen=window_size)
        
        self.frame_count = 0
        self.start_time = time.time()
        self.last_frame_time = self.start_time
        
        # Tracking metrics
        self.id_switches_avoided = 0
        self.reidentification_events = 0
        self.current_tracked_objects = 0
        self.lost_objects = 0
    
    def tick_frame(self):
        """Call at the beginning of each frame"""
        current_time = time.time()
        
        if self.frame_count > 0:
            frame_time = current_time - self.last_frame_time
            self.frame_times.append(frame_time)
        
        self.last_frame_time = current_time
        self.frame_count += 1
    
    def record_inference_time(self, elapsed_time):
        """Record YOLO inference time in milliseconds"""
        self.inference_times.append(elapsed_time)
    
    def record_tracking_time(self, elapsed_time):
        """Record tracking computation time in milliseconds"""
        self.tracking_times.append(elapsed_time)
    
    def record_rendering_time(self, elapsed_time):
        """Record rendering time in milliseconds"""
        self.rendering_times.append(elapsed_time)
    
    def get_fps(self):
        """Get current average FPS"""
        if not self.frame_times:
            return 0
        return 1.0 / np.mean(self.frame_times)
    
    def get_avg_inference_time(self):
        """Get average inference time in milliseconds"""
        if not self.inference_times:
            return 0
        return np.mean(self.inference_times)
    
    def get_avg_tracking_time(self):
        """Get average tracking time in milliseconds"""
        if not self.tracking_times:
            return 0
        return np.mean(self.tracking_times)
    
    def get_avg_rendering_time(self):
        """Get average rendering time in milliseconds"""
        if not self.rendering_times:
            return 0
        return np.mean(self.rendering_times)
    
    def get_metrics_string(self):
        """Return formatted metrics string for display"""
        fps = self.get_fps()
        inf_time = self.get_avg_inference_time()
        track_time = self.get_avg_tracking_time()
        render_time = self.get_avg_rendering_time()
        
        return (f"FPS: {fps:.1f} | Inference: {inf_time:.1f}ms | "
                f"Tracking: {track_time:.1f}ms | Render: {render_time:.1f}ms")
    
    def get_tracking_metrics_string(self):
        """Return formatted tracking metrics string"""
        return (f"Tracked: {self.current_tracked_objects} | "
                f"Lost: {self.lost_objects} | "
                f"ID Switches Avoided: {self.id_switches_avoided} | "
                f"Re-ID Events: {self.reidentification_events}")
    
    def update_tracking_metrics(self, tracked_count, lost_count):
        """Update tracking object counts"""
        self.current_tracked_objects = tracked_count
        self.lost_objects = lost_count
    
    def increment_id_switches_avoided(self):
        """Increment counter for avoided ID switches"""
        self.id_switches_avoided += 1
    
    def increment_reidentification_events(self):
        """Increment counter for re-identification events"""
        self.reidentification_events += 1
    
    def get_total_elapsed_time(self):
        """Get total elapsed time since start"""
        return time.time() - self.start_time


class TimerContext:
    """Context manager for timing code blocks"""
    
    def __init__(self, callback=None, label=""):
        self.callback = callback
        self.label = label
        self.start_time = None
        self.elapsed_time = None
    
    def __enter__(self):
        self.start_time = time.time()
        return self
    
    def __exit__(self, *args):
        self.elapsed_time = (time.time() - self.start_time) * 1000  # Convert to ms
        
        if self.callback:
            self.callback(self.elapsed_time)
    
    def get_elapsed_ms(self):
        """Get elapsed time in milliseconds"""
        if self.elapsed_time is not None:
            return self.elapsed_time
        return 0
