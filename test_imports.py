import sys
sys.path.insert(0, '.')

print("Testing imports...")
try:
    from config import YOLO_CONFIG, TRACKER_CONFIG, CAMERA_CONFIG
    print("✓ Config loaded")
    
    from detectors.yolo_detector import YOLODetector
    print("✓ YOLODetector imported")
    
    from trackers.sort_tracker import DeepSortTracker
    print("✓ DeepSortTracker imported")
    
    print("\n✓ All imports successful!")
    print("✓ Ready to run: python main.py")
    
except Exception as e:
    print(f"✗ Error: {e}")
    import traceback
    traceback.print_exc()
