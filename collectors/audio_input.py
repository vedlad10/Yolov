"""
Audio input and voice command capture
"""

import threading
import queue
import numpy as np


class AudioCapture:
    """Capture audio from microphone"""
    
    def __init__(self, config):
        """
        Initialize audio capture
        
        Args:
            config: Configuration dictionary from config.py
        """
        self.config = config
        self.stream = None
        self.audio_data = None
        self.is_recording = False
        self.audio_queue = queue.Queue()
        self.recording_thread = None
        
        self._setup_audio()
    
    def _setup_audio(self):
        """Setup audio stream"""
        try:
            import pyaudio
            
            self.p = pyaudio.PyAudio()
            
            self.stream = self.p.open(
                format=pyaudio.paFloat32,
                channels=1,
                rate=self.config.get("sample_rate", 16000),
                input=True,
                frames_per_buffer=int(
                    self.config.get("sample_rate", 16000) * 
                    self.config.get("chunk_duration", 2.0)
                ),
                stream_callback=self._audio_callback
            )
            
            print("✓ Audio capture initialized")
            
        except ImportError:
            print("✗ pyaudio not installed. Install with: pip install pyaudio")
            raise
        except Exception as e:
            print(f"✗ Failed to initialize audio: {e}")
            raise
    
    def _audio_callback(self, in_data, frame_count, time_info, status):
        """Callback for audio stream"""
        if status:
            print(f"Audio error: {status}")
        
        # Convert byte data to numpy array
        audio_data = np.frombuffer(in_data, dtype=np.float32)
        self.audio_queue.put(audio_data)
        
        return (in_data, 0)  # 0 = continue recording
    
    def start_recording(self):
        """Start recording audio"""
        if self.stream:
            self.stream.start_stream()
            self.is_recording = True
            print("✓ Audio recording started")
    
    def stop_recording(self):
        """Stop recording audio"""
        if self.stream:
            self.stream.stop_stream()
            self.is_recording = False
            print("✓ Audio recording stopped")
    
    def get_audio_chunk(self, timeout=None):
        """
        Get next audio chunk from queue
        
        Args:
            timeout: Wait timeout in seconds
            
        Returns:
            Audio data (numpy array) or None if timeout
        """
        try:
            return self.audio_queue.get(timeout=timeout)
        except queue.Empty:
            return None
    
    def release(self):
        """Release audio resources"""
        if self.stream:
            self.stop_recording()
            self.stream.close()
        
        if self.p:
            self.p.terminate()
        
        print("✓ Audio resources released")
    
    def __enter__(self):
        """Context manager entry"""
        return self
    
    def __exit__(self, *args):
        """Context manager exit"""
        self.release()


class VoiceCommandProcessor:
    """Process voice commands using Whisper"""
    
    def __init__(self, config):
        """
        Initialize voice command processor
        
        Args:
            config: Configuration dictionary from config.py
        """
        self.config = config
        self.model = None
        self.is_processing = False
        self.command_queue = queue.Queue()
        self.processing_thread = None
        
        self._load_whisper_model()
    
    def _load_whisper_model(self):
        """Load Whisper model"""
        try:
            import whisper
            
            model_name = self.config.get("whisper_model", "base")
            print(f"Loading Whisper {model_name} model...")
            
            self.model = whisper.load_model(model_name)
            print(f"✓ Whisper {model_name} model loaded")
            
        except ImportError:
            print("✗ openai-whisper not installed. Install with: pip install openai-whisper")
            raise
        except Exception as e:
            print(f"✗ Failed to load Whisper model: {e}")
            raise
    
    def transcribe_audio(self, audio_data):
        """
        Transcribe audio data to text
        
        Args:
            audio_data: Audio numpy array
            
        Returns:
            Transcribed text or None if error
        """
        if not self.model:
            return None
        
        try:
            # Whisper expects audio at 16kHz, mono
            result = self.model.transcribe(
                audio_data,
                language=self.config.get("language", "en"),
                fp16=False,  # Disable for CPU
                verbose=False
            )
            
            text = result.get("text", "").strip()
            confidence = result.get("probability", 0)
            
            if confidence < self.config.get("confidence_threshold", 0.7):
                return None
            
            return text if text else None
            
        except Exception as e:
            print(f"✗ Transcription error: {e}")
            return None
    
    def queue_command(self, command_text):
        """
        Queue a voice command for processing
        
        Args:
            command_text: Transcribed command text
        """
        self.command_queue.put(command_text)
    
    def get_latest_command(self, timeout=None):
        """
        Get latest queued command
        
        Args:
            timeout: Wait timeout in seconds
            
        Returns:
            Command text or None
        """
        try:
            return self.command_queue.get(timeout=timeout)
        except queue.Empty:
            return None
    
    def start_background_processing(self, audio_source, filter_processor):
        """
        Start background thread for voice command processing
        
        Args:
            audio_source: AudioCapture object
            filter_processor: TargetFilter object to update targets
        """
        def process_loop():
            while self.is_processing:
                chunk = audio_source.get_audio_chunk(timeout=0.5)
                if chunk is not None:
                    text = self.transcribe_audio(chunk)
                    if text:
                        targets = filter_processor.parse_voice_command(text)
                        if targets:
                            filter_processor.set_targets(targets)
                            print(f"Voice command recognized: {targets}")
        
        self.is_processing = True
        self.processing_thread = threading.Thread(target=process_loop, daemon=True)
        self.processing_thread.start()
        print("✓ Voice command processor thread started")
    
    def stop_background_processing(self):
        """Stop background processing thread"""
        self.is_processing = False
        if self.processing_thread:
            self.processing_thread.join(timeout=2)
        print("✓ Voice command processor stopped")
    
    def release(self):
        """Release voice processor resources"""
        self.stop_background_processing()
        print("✓ Voice command processor released")
    
    def __enter__(self):
        """Context manager entry"""
        return self
    
    def __exit__(self, *args):
        """Context manager exit"""
        self.release()
