import cv2
import time
from datetime import timedelta

def setup_video_capture(video_path):
    """Setup video capture"""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Failed to open video: {video_path}")
    return cap

def get_video_properties(cap):
    """Get video properties"""
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    return total_frames, fps, width, height

def setup_video_writer(output_path, fps, width, height):
    """Setup video writer"""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    return cv2.VideoWriter(output_path, fourcc, fps, (width, height))

class ProgressTracker:
    """Track and display progress"""
    def __init__(self, total_frames):
        self.total_frames = total_frames
        self.start_time = time.time()
        self.frame_idx = 0
    
    def update(self, frame_idx, tracked_objects):
        """Update progress and return status string"""
        self.frame_idx = frame_idx
        elapsed = time.time() - self.start_time
        
        if frame_idx > 0:
            fps = frame_idx / elapsed
            eta_seconds = (self.total_frames - frame_idx) / fps
            eta = timedelta(seconds=int(eta_seconds))
        else:
            fps = 0
            eta = timedelta(seconds=0)
        
        progress_percent = (frame_idx / self.total_frames) * 100
        
        return f"Frame {frame_idx}/{self.total_frames} | {progress_percent:.1f}% | FPS: {fps:.2f} | Tracked: {len(tracked_objects)} | ETA: {eta}"