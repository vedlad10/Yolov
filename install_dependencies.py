"""
Requirements installer script
Run this to install all needed dependencies
"""

import subprocess
import sys


def install_dependencies():
    """Install all required packages"""
    
    packages = [
        # Core dependencies
        "numpy>=1.24.0",
        "opencv-python>=4.8.0",
        
        # YOLO Detection
        "ultralytics>=8.0.0",
        "torch>=2.0.0",
        "torchvision>=0.15.0",
        
        # DeepSORT Tracking
        "deep-sort-realtime>=1.1.0",
        
        # Voice Command Processing
        "openai-whisper>=20231214",
        
        # Audio Capture
        "pyaudio>=0.2.13",
    ]
    
    print("Installing dependencies...\n")
    
    for package in packages:
        print(f"Installing {package}...")
        try:
            subprocess.check_call(
                [sys.executable, "-m", "pip", "install", package],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL
            )
            print(f"  ✓ {package} installed\n")
        except subprocess.CalledProcessError:
            print(f"  ✗ Failed to install {package}")
            print(f"  Try running: pip install {package}\n")
    
    print("✓ Installation complete")


if __name__ == "__main__":
    install_dependencies()
