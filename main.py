import cv2
import time
from config import *
from detection.detector import setup_detector, detect_objects
from reid.reid_utils import setup_reid_model, build_reid_transforms, extract_embedding_from_crop
from tracking.tracker import PersonTracker
from utils.video_utils import setup_video_capture, get_video_properties, setup_video_writer, ProgressTracker
from utils.visualization import draw_tracking_info, save_crop

def main():
    # Setup device
    print(f"Using device: {DEVICE}")
    
    # Setup models
    seg_model = setup_detector(DEVICE)
    reid_model = setup_reid_model("osnet_ain_x1_0", 1000, REID_WEIGHTS_PATH, DEVICE)
    reid_transform = build_reid_transforms()
    
    # Setup tracker
    tracker = PersonTracker(MAX_MISSED_FRAMES)
    
    # Setup video processing
    cap = setup_video_capture(VIDEO_PATH)
    total_frames, fps, width, height = get_video_properties(cap)
    out = setup_video_writer(OUTPUT_VIDEO, fps, width, height)
    
    # Setup progress tracking
    progress = ProgressTracker(total_frames)
    
    print(f"Processing video: {VIDEO_PATH} | {total_frames} frames, {fps:.2f} FPS")
    
    # Main processing loop
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        print(f"\n--- Frame {frame_idx} ---")
        
        # Detect objects
        detections = detect_objects(seg_model, frame, DEVICE, DETECTION_SCORE_THR)
        print(f"Detected {len(detections)} persons with score ≥ {DETECTION_SCORE_THR}")
        
        # Extract embeddings
        det_embs = []
        for idx, det in enumerate(detections):
            x1, y1, x2, y2 = det["bbox"]
            if x2 - x1 < 10 or y2 - y1 < 10:
                print(f"  Skipping detection {idx}: too small")
                det_embs.append(None)
                continue
            crop = frame[y1:y2, x1:x2].copy()
            emb = extract_embedding_from_crop(crop, reid_model, reid_transform, DEVICE, UPSCALE_FACTOR)
            det_embs.append(emb)
            print(f"  Detection {idx}: embedding {'OK' if emb is not None else 'None'}")
        
        # Match detections to tracks
        assigned_tracks = tracker.match_detections_to_tracks(
            detections, det_embs, frame_idx,
            SIMILARITY_WEIGHT, MIN_COMBINED_THR,
            COSINE_MATCH_THR, IOU_MATCH_THR
        )
        
        # Cleanup old tracks
        tracker.mark_missed_and_cleanup(frame_idx)
        print(f"Active tracks: {list(tracker.tracks.keys())}")
        
        # Draw tracking info
        frame_with_tracks = draw_tracking_info(frame, detections, assigned_tracks, tracker.tracks)
        
        # Save crops
        if SAVE_CROPS:
            for di, det in enumerate(detections):
                tid = assigned_tracks.get(di, None)
                if tid is None:
                    continue
                x1, y1, x2, y2 = det["bbox"]
                crop = frame[y1:y2, x1:x2].copy()
                save_crop(crop, CROP_SAVE_DIR, frame_idx, tid)
        
        # Write frame
        out.write(frame_with_tracks)
        frame_idx += 1
        
        # Log progress
        if frame_idx % LOG_INTERVAL == 0:
            status = progress.update(frame_idx, tracker.tracks)
            print(status)
    
    # Cleanup
    cap.release()
    out.release()
    cv2.destroyAllWindows()
    
    # Final status
    final_status = progress.update(frame_idx, tracker.tracks)
    print(f"\n✅ Tracking complete!")
    print(final_status)
    print(f"🎥 Output video saved to: {OUTPUT_VIDEO}")
    print(f"📸 Crops saved to: {CROP_SAVE_DIR}")

if __name__ == "__main__":
    main()