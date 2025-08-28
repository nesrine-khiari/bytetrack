import numpy as np
import uuid
from collections import deque

class PersonTracker:
    def __init__(self, max_missed_frames=90):
        self.next_track_id = 0
        self.tracks = {}
        self.max_missed_frames = max_missed_frames
    
    def create_track(self, bbox, emb, frame_idx):
        """Create a new track"""
        tid = self.next_track_id
        self.next_track_id += 1
        self.tracks[tid] = {
            "bbox": bbox,
            "embeddings": [emb],
            "avg_emb": emb,
            "last_seen": frame_idx,
            "missed": 0,
            "age": 1,
            "color": self.get_color(tid)
        }
        return tid
    
    def update_track(self, tid, bbox, emb, frame_idx):
        """Update an existing track"""
        tr = self.tracks[tid]
        tr["bbox"] = bbox
        tr["embeddings"].append(emb)
        tr["avg_emb"] = np.mean(tr["embeddings"][-10:], axis=0)  # running average (last 10)
        tr["last_seen"] = frame_idx
        tr["missed"] = 0
        tr["age"] += 1
    
    def mark_missed_and_cleanup(self, frame_idx):
        """Mark missed tracks and cleanup old ones"""
        to_del = []
        for tid, tr in self.tracks.items():
            if frame_idx - tr["last_seen"] > 0:
                tr["missed"] = frame_idx - tr["last_seen"]
            if tr["missed"] > self.max_missed_frames:
                to_del.append(tid)
        for tid in to_del:
            del self.tracks[tid]
    
    def get_color(self, track_id):
        """Get consistent color for a track ID"""
        np.random.seed(int(track_id) + 12345)
        return tuple(np.random.randint(40, 230, 3).tolist())
    
    def cosine_sim(self, a, b):
        """Calculate cosine similarity"""
        a = a.reshape(-1)
        b = b.reshape(-1)
        a = a / (np.linalg.norm(a) + 1e-12)
        b = b / (np.linalg.norm(b) + 1e-12)
        return float(np.dot(a, b))
    
    def iou_box(self, a, b):
        """Calculate IoU between two boxes"""
        xa1, ya1, xa2, ya2 = a
        xb1, yb1, xb2, yb2 = b
        xi1 = max(xa1, xb1)
        yi1 = max(ya1, yb1)
        xi2 = min(xa2, xb2)
        yi2 = min(ya2, yb2)
        iw = max(0, xi2 - xi1)
        ih = max(0, yi2 - yi1)
        inter = iw * ih
        area_a = max(0, xa2 - xa1) * max(0, ya2 - ya1)
        area_b = max(0, xb2 - xb1) * max(0, yb2 - yb1)
        union = area_a + area_b - inter + 1e-12
        return inter / union
    
    def match_detections_to_tracks(self, detections, det_embs, frame_idx, 
                                  similarity_weight=0.6, min_combined_thr=0.3,
                                  cosine_match_thr=0.4, iou_match_thr=0.4):
        """Match detections to existing tracks"""
        assigned_tracks = {}
        unmatched_dets = set(range(len(detections)))
        unmatched_tracks = set(self.tracks.keys())
        
        if len(detections) > 0 and len(self.tracks) > 0:
            det_idxs = list(range(len(detections)))
            track_ids = list(self.tracks.keys())
            sim_matrix = np.zeros((len(det_idxs), len(track_ids)), dtype=float)
            
            for di in det_idxs:
                for tj, tid in enumerate(track_ids):
                    cos_s = 0.0
                    if det_embs[di] is not None and self.tracks[tid]["avg_emb"] is not None:
                        cos_s = self.cosine_sim(det_embs[di], self.tracks[tid]["avg_emb"])
                    iou_s = self.iou_box(detections[di]["bbox"], self.tracks[tid]["bbox"])
                    combined = similarity_weight * cos_s + (1 - similarity_weight) * iou_s
                    sim_matrix[di, tj] = combined
            
            while True:
                idx = np.unravel_index(np.argmax(sim_matrix), sim_matrix.shape)
                best_val = sim_matrix[idx]
                if best_val <= 0:
                    break
                di, tj = idx
                tid = track_ids[tj]
                det_emb = det_embs[di]
                cos_ok = det_emb is not None and self.cosine_sim(det_emb, self.tracks[tid]["avg_emb"]) >= cosine_match_thr
                iou_ok = self.iou_box(detections[di]["bbox"], self.tracks[tid]["bbox"]) >= iou_match_thr
                if best_val >= min_combined_thr and (cos_ok or iou_ok):
                    assigned_tracks[di] = tid
                    unmatched_dets.discard(di)
                    unmatched_tracks.discard(tid)
                    sim_matrix[di, :] = -1
                    sim_matrix[:, tj] = -1
                else:
                    sim_matrix[di, tj] = -1
                if np.all(sim_matrix <= -0.5):
                    break
        
        # Create new tracks for unmatched detections
        for di in list(unmatched_dets):
            emb = det_embs[di]
            if emb is None:
                continue  # Skip creating tracks without embeddings
            bbox = detections[di]["bbox"]
            tid = self.create_track(bbox, emb, frame_idx)
            assigned_tracks[di] = tid
        
        # Update matched tracks
        for di, tid in assigned_tracks.items():
            emb = det_embs[di] if det_embs[di] is not None else self.tracks[tid]["avg_emb"]
            self.update_track(tid, detections[di]["bbox"], emb, frame_idx)
        
        return assigned_tracks