"""
Frame rendering and bounding box visualization
"""

import cv2
import numpy as np
from config import COLOR_PALETTE


class FrameRenderer:
    """Render tracked objects on frames"""
    
    def __init__(self, config):
        """
        Initialize renderer
        
        Args:
            config: Configuration dictionary from config.py
        """
        self.config = config
        self.colors = COLOR_PALETTE
        self.text_scale = config.get("text_scale", 0.6)
        self.text_thickness = config.get("text_thickness", 1)
        self.box_thickness = config.get("box_thickness", 2)
    
    def get_box_color(self, confidence):
        """Get color based on confidence level"""
        if confidence > 0.85:
            return self.colors["high_confidence"]
        elif confidence > 0.5:
            return self.colors["medium_confidence"]
        else:
            return self.colors["low_confidence"]
    
    def draw_bounding_box(self, frame, box, track_id, class_name, confidence, is_lost=False):
        """
        Draw bounding box on frame
        
        Args:
            frame: Frame to draw on
            box: [x1, y1, x2, y2] bounding box
            track_id: Tracking ID
            class_name: Object class name
            confidence: Detection confidence
            is_lost: Whether object is in lost state
        """
        x1, y1, x2, y2 = box
        
        # Get color
        if is_lost:
            color = (100, 100, 100)  # Gray for lost
            thickness = 1
            style = cv2.LINE_DASHED if hasattr(cv2, 'LINE_DASHED') else cv2.LINE_SOLID
        else:
            color = self.get_box_color(confidence)
            thickness = self.box_thickness
            style = cv2.LINE_SOLID
        
        # Draw rectangle
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness, lineType=style)
        
        # Create label
        label = f"[ID:{track_id}] {class_name} ({confidence:.0%})"
        
        # Get text size for background
        (text_width, text_height), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, self.text_scale, self.text_thickness
        )
        
        # Draw text background
        bg_color = (50, 50, 50)
        cv2.rectangle(
            frame,
            (x1, y1 - text_height - baseline - 5),
            (x1 + text_width + 5, y1),
            bg_color,
            -1
        )
        
        # Draw text
        cv2.putText(
            frame,
            label,
            (x1 + 3, y1 - baseline - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            self.text_scale,
            self.colors["text"],
            self.text_thickness
        )
    
    def draw_trajectory(self, frame, positions, track_id, max_length=15):
        """
        Draw trajectory history of a track
        
        Args:
            frame: Frame to draw on
            positions: List of [x1, y1, x2, y2] boxes
            track_id: Tracking ID
            max_length: Maximum trajectory length to show
        """
        if len(positions) < 2:
            return
        
        # Keep only recent positions
        positions = positions[-max_length:]
        
        # Draw dots and connecting lines
        for i, pos in enumerate(positions):
            x1, y1, x2, y2 = pos
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            
            # Fade effect - earlier positions are fainter
            alpha = int(255 * (i + 1) / len(positions))
            color_faded = tuple(int(c * alpha / 255) for c in self.colors["trajectory"])
            
            # Draw dot
            radius = max(1, 2 - i // 8)
            cv2.circle(frame, (cx, cy), radius, color_faded, -1)
            
            # Draw line to previous position
            if i > 0:
                prev_pos = positions[i - 1]
                px1, py1, px2, py2 = prev_pos
                pcx, pcy = (px1 + px2) // 2, (py1 + py2) // 2
                cv2.line(frame, (pcx, pcy), (cx, cy), color_faded, 1)
    
    def render_tracked_objects(self, frame, tracked_objects, tracker, show_trajectory=True):
        """
        Render all tracked objects on frame
        
        Args:
            frame: Frame to render on
            tracked_objects: List of tracked object dicts
            tracker: Tracker object (for trajectory access)
            show_trajectory: Whether to show trajectory
        """
        for obj in tracked_objects:
            track_id = obj['track_id']
            is_lost = obj.get('state') == 'lost'
            
            # Draw bounding box
            self.draw_bounding_box(
                frame,
                obj['box'],
                track_id,
                obj['class_name'],
                obj['confidence'],
                is_lost=is_lost
            )
            
            # Draw trajectory if enabled
            if show_trajectory and tracker:
                trajectory = tracker.get_track_trajectory(track_id, length=15)
                if trajectory:
                    self.draw_trajectory(frame, trajectory, track_id)
