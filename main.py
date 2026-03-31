"""
Target-Specific Object Detection and Tracking System
Roboyaan Competition - Software Domain Task

Main entry point for the tracking system
"""

import cv2
import sys
import time

# Import configuration
import config

# Import components
from detectors.yolo_detector import YOLODetector
from detectors.filter import TargetFilter
from trackers.sort_tracker import DeepSortTracker
from trackers.registry import TrackingRegistry
from collectors.camera_feed import CameraCapture
from collectors.audio_input import AudioCapture, VoiceCommandProcessor
from visualizers.render import FrameRenderer
from visualizers.dashboard import TelemetryDashboard
from utils.performance import PerformanceMonitor


def initialize_system():
    """Initialize all system components"""
    
    print("\n" + "="*60)
    print("Target-Specific Object Detection & Tracking System")
    print("Roboyaan Competition - Software Domain Task")
    print("="*60 + "\n")
    
    # Adapt configuration to device
    device = config.adapt_config_to_device()
    print(f"Device: {device}\n")
    
    try:
        # Initialize components
        print("Initializing components...")
        
        yolo_detector = YOLODetector(config.YOLO_CONFIG)
        target_filter = TargetFilter()
        tracker = DeepSortTracker(config.TRACKER_CONFIG)
        tracking_registry = TrackingRegistry()
        
        camera = CameraCapture(config.CAMERA_CONFIG)
        
        try:
            voice_processor = VoiceCommandProcessor(config.VOICE_CONFIG)
            audio_capture = AudioCapture(config.VOICE_CONFIG)
            voice_enabled = True
        except Exception as e:
            print(f"⚠ Voice input disabled: {e}\n")
            voice_processor = None
            audio_capture = None
            voice_enabled = False
        
        frame_renderer = FrameRenderer(config.DISPLAY_CONFIG)
        telemetry_dashboard = TelemetryDashboard(config.DISPLAY_CONFIG)
        performance_monitor = PerformanceMonitor(
            window_size=config.PERFORMANCE_CONFIG["fps_averaging_window"]
        )
        
        print("✓ All components initialized successfully\n")
        
        return {
            'yolo_detector': yolo_detector,
            'target_filter': target_filter,
            'tracker': tracker,
            'tracking_registry': tracking_registry,
            'camera': camera,
            'voice_processor': voice_processor,
            'audio_capture': audio_capture,
            'frame_renderer': frame_renderer,
            'telemetry_dashboard': telemetry_dashboard,
            'performance_monitor': performance_monitor,
            'voice_enabled': voice_enabled,
        }
        
    except Exception as e:
        print(f"✗ Failed to initialize system: {e}")
        raise


def setup_voice_input(components):
    """Setup voice command processing"""
    if not components['voice_enabled']:
        return
    
    try:
        voice_processor = components['voice_processor']
        audio_capture = components['audio_capture']
        target_filter = components['target_filter']
        
        audio_capture.start_recording()
        voice_processor.start_background_processing(audio_capture, target_filter)
        
        print("✓ Voice input ready - say: 'track bottle', 'find person', etc.\n")
        
    except Exception as e:
        print(f"⚠ Failed to setup voice input: {e}\n")


def main_loop(components):
    """Main processing loop"""
    
    camera = components['camera']
    yolo_detector = components['yolo_detector']
    target_filter = components['target_filter']
    tracker = components['tracker']
    tracking_registry = components['tracking_registry']
    frame_renderer = components['frame_renderer']
    telemetry_dashboard = components['telemetry_dashboard']
    performance_monitor = components['performance_monitor']
    
    display_width = config.DISPLAY_CONFIG['display_width']
    display_height = config.DISPLAY_CONFIG['display_height']
    window_name = config.DISPLAY_CONFIG['window_name']
    
    print("Starting main loop...")
    print("Controls:")
    print("  - Speak commands for voice control (e.g., 'track bottle')")
    print("  - Press 'q' to quit")
    print("  - Press 'c' to clear targets")
    print("  - Press 's' to take screenshot\n")
    
    frame_skip = config.PERFORMANCE_CONFIG.get('frame_skip', 0)
    frame_counter = 0
    
    try:
        while True:
            # Tick performance monitor
            performance_monitor.tick_frame()
            
            # Read frame from camera
            ret, frame = camera.read()
            if not ret:
                print("✗ Failed to read frame from camera")
                break
            
            frame_counter += 1
            
            # Skip frames if configured
            if frame_skip > 0 and frame_counter % (frame_skip + 1) != 0:
                continue
            
            # Resize frame for display if needed
            original_frame = frame.copy()
            if frame.shape[1] != display_width or frame.shape[0] != display_height:
                frame = cv2.resize(frame, (display_width, display_height))
            
            # YOLO Detection
            detections = yolo_detector.detect(frame, performance_monitor)
            
            # Filter by target
            filtered_detections = target_filter.filter_detections(detections)
            
            # DeepSORT Tracking
            tracked_objects = tracker.update(filtered_detections, frame, performance_monitor)
            
            # Update tracking registry
            tracking_registry.update(tracked_objects)
            
            # Rendering
            render_start = time.time()
            frame_renderer.render_tracked_objects(
                frame,
                tracked_objects,
                tracker,
                show_trajectory=config.DISPLAY_CONFIG.get('show_trajectory', True)
            )
            
            # Draw telemetry dashboard
            telemetry_dashboard.draw_dashboard(
                frame,
                performance_monitor,
                tracking_registry,
                active_targets=target_filter.active_targets
            )
            
            render_time = (time.time() - render_start) * 1000
            performance_monitor.record_rendering_time(render_time)
            
            # Update tracking metrics
            stats = tracking_registry.get_tracking_stats()
            performance_monitor.update_tracking_metrics(
                stats['total_active'],
                0  # TODO: Calculate lost objects
            )
            
            # Display frame
            cv2.imshow(window_name, frame)
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                print("\n✓ Quit requested")
                break
            elif key == ord('c'):
                print("✓ Targets cleared")
                target_filter.clear_targets()
            elif key == ord('s'):
                filename = f"screenshot_{frame_counter}.png"
                cv2.imwrite(filename, frame)
                print(f"✓ Screenshot saved: {filename}")
            
    except KeyboardInterrupt:
        print("\n✓ Interrupted by user")
    except Exception as e:
        print(f"✗ Error in main loop: {e}")
        import traceback
        traceback.print_exc()
    finally:
        print("\nCleaning up...")
        cv2.destroyAllWindows()
        camera.release()
        
        if components['voice_enabled']:
            components['voice_processor'].stop_background_processing()
            components['audio_capture'].stop_recording()
            components['audio_capture'].release()
        
        # Print final statistics
        print("\nFinal Statistics:")
        print(f"  Frames processed: {performance_monitor.frame_count}")
        print(f"  Average FPS: {performance_monitor.get_fps():.1f}")
        print(f"  Total time: {performance_monitor.get_total_elapsed_time():.1f}s")
        print(f"  ID switches avoided: {tracking_registry.id_switches_count}")
        print(f"  Re-identification events: {tracking_registry.reidentification_events}\n")


def main():
    """Main entry point"""
    try:
        components = initialize_system()
        setup_voice_input(components)
        main_loop(components)
        
    except Exception as e:
        print(f"\n✗ Fatal error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    print("✓ System shutdown complete")


if __name__ == "__main__":
    main()
