"""
Dashboard and telemetry overlay
"""

import cv2
import numpy as np
from config import COLOR_PALETTE


class TelemetryDashboard:
    """Display performance and tracking telemetry on frame"""
    
    def __init__(self, config):
        """
        Initialize dashboard
        
        Args:
            config: Configuration dictionary from config.py
        """
        self.config = config
        self.colors = COLOR_PALETTE
        self.font = cv2.FONT_HERSHEY_SIMPLEX
        self.font_scale = 0.5
        self.font_thickness = 1
    
    def draw_dashboard(self, frame, performance_monitor, tracking_registry, active_targets=None):
        """
        Draw telemetry dashboard on frame
        
        Args:
            frame: Frame to draw on
            performance_monitor: PerformanceMonitor object
            tracking_registry: TrackingRegistry object
            active_targets: List of active target class names
        """
        # Create semi-transparent overlay
        overlay = frame.copy()
        
        # Dashboard position and size
        x_start = 10
        y_start = 10
        line_height = 22
        box_height = 130
        box_width = 350
        
        # Draw semi-transparent background
        cv2.rectangle(
            overlay,
            (x_start, y_start),
            (x_start + box_width, y_start + box_height),
            self.colors["background"],
            -1
        )
        
        # Blend with original frame
        cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)
        
        # Prepare text lines
        y_pos = y_start + 18
        
        # Line 1: FPS and inference time
        fps = performance_monitor.get_fps()
        inf_time = performance_monitor.get_avg_inference_time()
        line1 = f"FPS: {fps:.1f} | Inference: {inf_time:.1f}ms"
        cv2.putText(frame, line1, (x_start + 10, y_pos),
                   self.font, self.font_scale, self.colors["text"], self.font_thickness)
        
        # Line 2: Tracking and performance time
        y_pos += line_height
        track_time = performance_monitor.get_avg_tracking_time()
        render_time = performance_monitor.get_avg_rendering_time()
        line2 = f"Track: {track_time:.1f}ms | Render: {render_time:.1f}ms"
        cv2.putText(frame, line2, (x_start + 10, y_pos),
                   self.font, self.font_scale, self.colors["text"], self.font_thickness)
        
        # Line 3: Active tracking stats
        y_pos += line_height
        stats = tracking_registry.get_tracking_stats()
        total = stats['total_active']
        by_class = stats['objects_per_class']
        class_str = ", ".join([f"{cls}({cnt})" for cls, cnt in by_class.items()])
        if class_str:
            line3 = f"Tracked: {total} | {class_str}"
        else:
            line3 = f"Tracked: {total} (waiting for target...)"
        cv2.putText(frame, line3, (x_start + 10, y_pos),
                   self.font, self.font_scale, self.colors["text"], self.font_thickness)
        
        # Line 4: Active targets
        y_pos += line_height
        if active_targets:
            targets_str = ", ".join(active_targets)
            line4 = f"Targets: {targets_str}"
        else:
            line4 = "Targets: None (say: 'track [object]')"
        cv2.putText(frame, line4, (x_start + 10, y_pos),
                   self.font, self.font_scale, (0, 255, 0), self.font_thickness)
        
        # Line 5: Tracking quality metrics
        y_pos += line_height
        id_switches = stats.get('id_switches_avoided', 0)
        reids = stats.get('reidentification_events', 0)
        line5 = f"ID Switches Avoided: {id_switches} | Re-IDs: {reids}"
        cv2.putText(frame, line5, (x_start + 10, y_pos),
                   self.font, self.font_scale, self.colors["text"], self.font_thickness)
    
    def draw_corner_info(self, frame, corner_text, position="top-right", bg_color=(0, 0, 0)):
        """
        Draw information in corner of frame
        
        Args:
            frame: Frame to draw on
            corner_text: Text to display
            position: "top-right", "top-left", "bottom-right", "bottom-left"
            bg_color: Background color
        """
        (text_width, text_height), baseline = cv2.getTextSize(
            corner_text, self.font, self.font_scale, self.font_thickness
        )
        
        # Padding
        pad = 5
        text_width += 2 * pad
        text_height += 2 * pad
        
        # Determine position
        h, w = frame.shape[:2]
        
        if position == "top-right":
            x, y = w - text_width - 10, 10 + text_height
        elif position == "top-left":
            x, y = 10, 10 + text_height
        elif position == "bottom-right":
            x, y = w - text_width - 10, h - 10
        else:  # bottom-left
            x, y = 10, h - 10
        
        # Draw background
        cv2.rectangle(frame, (x, y - text_height), (x + text_width, y + baseline + 5),
                     bg_color, -1)
        
        # Draw text
        cv2.putText(frame, corner_text, (x + pad, y - baseline - pad),
                   self.font, self.font_scale, (255, 255, 255), self.font_thickness)
