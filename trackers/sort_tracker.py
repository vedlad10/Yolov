"""
DeepSORT tracking wrapper
"""

import numpy as np
from utils.performance import TimerContext


class DeepSortTracker:
    """Wrapper around DeepSORT tracker"""
    
    def __init__(self, config):
        """
        Initialize DeepSORT tracker
        
        Args:
            config: Configuration dictionary from config.py
        """
        self.config = config
        self.tracker = None
        self._load_tracker()
        
        # Tracking state
        self.track_history = {}
        self.last_update_frame = 0
        self.frame_count = 0
    
    def _load_tracker(self):
        """Load DeepSORT tracker"""
        try:
            from deep_sort_realtime.deepsort_tracker import DeepSort
            
            print("Initializing DeepSORT tracker...")
            
            self.tracker = DeepSort(

                max_age=self.config.get("max_age", 10),
                n_init=self.config.get("min_hits", 3),
                nn_budget=100
            )
            
            print("✓ DeepSORT tracker initialized")
            
        except ImportError:
            raise ImportError(
                "deep-sort-realtime not installed. "
                "Install with: pip install deep-sort-realtime"
            )
        except Exception as e:
            print(f"✗ Failed to initialize tracker: {e}")
            raise
    
    def update(self, detections, frame, performance_monitor=None):
        """
        Update tracker with new detections
        
        Args:
            detections: List of detection dicts with 'box', 'class_name', 'confidence'
            frame: Current frame (for appearance features)
            performance_monitor: Performance monitor object (optional)
        
        Returns:
            List of tracked objects: {'track_id': int, 'class_name': str, 
                                      'box': [x1, y1, x2, y2], 'confidence': float, 
                                      'state': 'active'|'lost'}
        """
        def record_time(elapsed_ms):
            if performance_monitor:
                performance_monitor.record_tracking_time(elapsed_ms)
        
        with TimerContext(callback=record_time):
            # Convert detections to DeepSORT format
            detections_list = []
            detection_indices = []
            
            for idx, det in enumerate(detections):
                x1, y1, x2, y2 = det['box']
                width = x2 - x1
                height = y2 - y1
                
                # DeepSORT expects [left, top, width, height, confidence]
                detections_list.append(([x1, y1, width, height], det['confidence'], det['class_name']))
                detection_indices.append(idx)
            
            # Run DeepSORT update
            if self.tracker and detections_list:
                tracks = self.tracker.update_tracks(detections_list, frame=frame)
            else:
                tracks = []
        
        # Format output
        tracked_objects = []
        self.frame_count += 1
        
        for track in tracks:
            if not track.is_confirmed():
                continue
            
            track_id = track.track_id
            bbox = track.to_tlwh()  # top-left, width, height
            x1, y1, w, h = bbox
            x2, y2 = x1 + w, y1 + h
            
            # Get class name from corresponding detection
            class_name = "unknown"
            confidence = 0.5
            
            for det in detections:
                d_x1, d_y1, d_x2, d_y2 = det['box']
                # Check if bbox approximately matches detection
                if self._boxes_overlap(x1, y1, x2, y2, d_x1, d_y1, d_x2, d_y2):
                    class_name = det['class_name']
                    confidence = det['confidence']
                    break
            
            tracked_objects.append({
                'track_id': track_id,
                'class_name': class_name,
                'box': [int(x1), int(y1), int(x2), int(y2)],
                'confidence': float(confidence),
                'state': 'active'
            })
            
            # Store in history
            if track_id not in self.track_history:
                self.track_history[track_id] = {
                    'class_name': class_name,
                    'positions': [],
                    'created_frame': self.frame_count,
                    're_identification_count': 0
                }
            
            # Update position history (keep last 30 positions)
            self.track_history[track_id]['positions'].append([x1, y1, x2, y2])
            if len(self.track_history[track_id]['positions']) > 30:
                self.track_history[track_id]['positions'].pop(0)
        
        # Cleanup old history entries
        stale_track_ids = [
            tid for tid, hist in self.track_history.items()
            if self.frame_count - hist['created_frame'] > 100
        ]
        for tid in stale_track_ids:
            del self.track_history[tid]
        
        return tracked_objects
    
    def _boxes_overlap(self, x1_a, y1_a, x2_a, y2_a, x1_b, y1_b, x2_b, y2_b):
        """Check if two bounding boxes overlap"""
        # Simple check: if boxes overlap in both dimensions
        x_overlap = x1_a <= x2_b and x1_b <= x2_a
        y_overlap = y1_a <= y2_b and y1_b <= y2_a
        return x_overlap and y_overlap
    
    def get_track_trajectory(self, track_id, length=15):
        """
        Get trajectory history for a track
        
        Args:
            track_id: ID of the track
            length: Number of recent positions to return
            
        Returns:
            List of [x1, y1, x2, y2] boxes or empty list if not found
        """
        if track_id not in self.track_history:
            return []
        
        positions = self.track_history[track_id]['positions']
        return positions[-length:] if positions else []
    
    def get_reidentification_count(self, track_id):
        """Get number of times this track was re-identified"""
        if track_id in self.track_history:
            return self.track_history[track_id]['re_identification_count']
        return 0
    
    def increment_reidentification(self, track_id):
        """Increment re-identification counter for a track"""
        if track_id in self.track_history:
            self.track_history[track_id]['re_identification_count'] += 1
