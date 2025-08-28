import cv2
import os

def draw_tracking_info(frame, detections, assigned_tracks, tracks):
    """Draw tracking information on frame"""
    for di, det in enumerate(detections):
        tid = assigned_tracks.get(di, None)
        if tid is None:
            continue
        
        x1, y1, x2, y2 = det["bbox"]
        color = tracks[tid]["color"]
        
        # Draw mask if present
        if det["mask"] is not None:
            mask = det["mask"]
            try:
                mask_resized = cv2.resize(mask.astype(np.uint8), (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_NEAREST)
                colored_mask = np.zeros_like(frame, dtype=np.uint8)
                colored_mask[mask_resized == 1] = color
                frame = cv2.addWeighted(frame, 1.0, colored_mask, 0.4, 0)
            except Exception:
                pass
        
        # Draw bounding box and label
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f"Person {tid}"
        cv2.putText(frame, label, (x1, max(15, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    
    return frame

def save_crop(crop, crop_dir, frame_idx, track_id):
    """Save cropped image"""
    if crop.size > 0:
        import uuid
        fname = f"{crop_dir}/frame_{frame_idx:06d}_pid_{track_id}_{uuid.uuid4().hex[:6]}.jpg"
        try:
            cv2.imwrite(fname, crop)
            return fname
        except Exception as e:
            print("Error saving crop:", e)
    return None