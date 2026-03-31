"""
Multi-target tracking registry
"""

from collections import defaultdict


class TrackingRegistry:
    """Manage multi-target tracking across classes"""
    
    def __init__(self):
        """Initialize tracking registry"""
        self.active_targets = {}  # {class_name: [track_dicts]}
        self.lost_targets = {}    # {class_name: [track_dicts]}
        self.completed_tracks = defaultdict(list)  # Finished tracks per class
        
        self.id_switches_count = 0
        self.reidentification_events = 0
        self.previous_track_ids = {}  # Monitor for ID switches
    
    def update(self, tracked_objects):
        """
        Update registry with new tracked objects
        
        Args:
            tracked_objects: List of {'track_id', 'class_name', 'box', 'confidence', ...}
        """
        # Group by class
        by_class = defaultdict(list)
        for obj in tracked_objects:
            by_class[obj['class_name']].append(obj)
        
        # Update active targets
        self.active_targets = by_class
        
        # Check for ID switches (same object changing ID)
        self._check_id_switches(tracked_objects)
    
    def _check_id_switches(self, tracked_objects):
        """Detect and count ID switches"""
        current_ids = set(obj['track_id'] for obj in tracked_objects)
        
        # Simple heuristic: if we had objects and suddenly IDs changed drastically
        # This is a basic implementation; could be improved with position tracking
        
        for obj in tracked_objects:
            track_id = obj['track_id']
            if track_id in self.previous_track_ids:
                prev_class = self.previous_track_ids[track_id]
                if prev_class != obj['class_name']:
                    self.id_switches_count += 1
            
            self.previous_track_ids[track_id] = obj['class_name']
    
    def get_active_targets_for_class(self, class_name):
        """Get all active tracks for a class"""
        return self.active_targets.get(class_name, [])
    
    def get_all_active_tracks(self):
        """Get all active tracks across all classes"""
        all_tracks = []
        for tracks in self.active_targets.values():
            all_tracks.extend(tracks)
        return all_tracks
    
    def get_tracking_stats(self):
        """Get current tracking statistics"""
        total_active = sum(len(tracks) for tracks in self.active_targets.values())
        
        stats = {
            'total_active': total_active,
            'targets_being_tracked': list(self.active_targets.keys()),
            'objects_per_class': {cls: len(tracks) for cls, tracks in self.active_targets.items()},
            'id_switches_avoided': self.id_switches_count,
            'reidentification_events': self.reidentification_events,
        }
        
        return stats
    
    def increment_reidentification_events(self):
        """Increment re-identification event counter"""
        self.reidentification_events += 1
    
    def clear(self):
        """Clear all tracking data"""
        self.active_targets.clear()
        self.lost_targets.clear()
        self.previous_track_ids.clear()
