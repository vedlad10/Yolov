"""
Target filtering and matching
"""

from difflib import SequenceMatcher
from config import COCO_CLASSES


class TargetFilter:
    """Filter detections to match target objects"""
    
    def __init__(self):
        """Initialize filter with COCO class names"""
        self.coco_classes = {v.lower(): k for k, v in COCO_CLASSES.items()}
        self.active_targets = []  # List of target class names
    
    def set_targets(self, target_names):
        """
        Set target objects to track
        
        Args:
            target_names: List of target class names (e.g., ['bottle', 'person'])
        """
        if isinstance(target_names, str):
            target_names = [target_names]
        
        # Normalize targets
        self.active_targets = [name.lower() for name in target_names]
        print(f"✓ Active targets set to: {self.active_targets}")
    
    def clear_targets(self):
        """Clear all active targets"""
        self.active_targets = []
    
    def matches_target(self, class_name):
        """
        Check if class name matches any active target
        
        Uses fuzzy matching for robustness against slight variations
        
        Args:
            class_name: Detected class name
            
        Returns:
            True if matches, False otherwise
        """
        class_name_lower = class_name.lower()
        
        # First try exact match
        if class_name_lower in self.active_targets:
            return True
        
        # Then try fuzzy matching for variations
        for target in self.active_targets:
            similarity = self._fuzzy_match(class_name_lower, target)
            if similarity > 0.85:  # 85% similarity threshold
                return True
        
        return False
    
    def _fuzzy_match(self, str1, str2):
        """
        Calculate fuzzy string match ratio
        
        Args:
            str1, str2: Strings to compare
            
        Returns:
            Similarity ratio (0.0 to 1.0)
        """
        return SequenceMatcher(None, str1, str2).ratio()
    
    def filter_detections(self, detections):
        """
        Filter detections to only include targets
        
        Args:
            detections: List of detection dicts from YOLO
            
        Returns:
            Filtered list of detections matching active targets
        """
        if not self.active_targets:
            return []
        
        filtered = []
        for detection in detections:
            if self.matches_target(detection['class_name']):
                filtered.append(detection)
        
        # Sort by confidence (highest first)
        filtered.sort(key=lambda x: x['confidence'], reverse=True)
        
        return filtered
    
    def parse_voice_command(self, command_text):
        """
        Parse voice command to extract target names
        
        Supports formats like:
        - "track bottle"
        - "find person"
        - "track person and laptop"
        - "track bottle, person, cup"
        
        Args:
            command_text: Transcribed voice command
            
        Returns:
            List of target names found, or None if invalid
        """
        # Normalize command
        command_text = command_text.lower().strip()
        
        # Extract action (track, find, etc.)
        action_keywords = ['track', 'find', 'detect', 'search', 'look for']
        action_found = False
        
        for keyword in action_keywords:
            if command_text.startswith(keyword):
                action_found = True
                # Remove action from command
                command_text = command_text[len(keyword):].strip()
                break
        
        if not action_found:
            return None
        
        # Split by common delimiters (and, comma, space)
        targets = []
        
        # Handle "and" separator
        if ' and ' in command_text:
            parts = command_text.split(' and ')
            targets.extend(parts)
        else:
            # Handle comma separator or treat as single target
            if ',' in command_text:
                parts = command_text.split(',')
                targets.extend(parts)
            else:
                targets = [command_text]
        
        # Clean up targets
        targets = [t.strip() for t in targets if t.strip()]
        
        # Validate targets against COCO classes
        valid_targets = []
        for target in targets:
            # Check if exact match
            if target in self.coco_classes or target in [v.lower() for v in COCO_CLASSES.values()]:
                valid_targets.append(target)
            else:
                # Try to find closest match using fuzzy matching
                best_match = None
                best_ratio = 0
                
                for coco_class in self.coco_classes.keys():
                    ratio = self._fuzzy_match(target, coco_class)
                    if ratio > best_ratio:
                        best_ratio = ratio
                        best_match = coco_class
                
                # Accept if similarity > 0.75
                if best_match and best_ratio > 0.75:
                    valid_targets.append(best_match)
        
        return valid_targets if valid_targets else None
