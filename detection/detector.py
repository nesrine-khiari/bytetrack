import torchvision
import torch
from torchvision.transforms import functional as F
import numpy as np

def setup_detector(device):
    """Setup Mask R-CNN detector"""
    print("Loading Mask R-CNN (torchvision pretrained on COCO)...")
    model = torchvision.models.detection.maskrcnn_resnet50_fpn(pretrained=True)
    model.eval().to(device)
    return model

def detect_objects(model, frame, device, score_threshold=0.8):
    """Detect objects in a frame"""
    img_tensor = F.to_tensor(frame).to(device)
    with torch.no_grad():
        outputs = model([img_tensor])[0]
    
    boxes = outputs["boxes"].cpu().numpy()
    labels = outputs["labels"].cpu().numpy()
    scores = outputs["scores"].cpu().numpy()
    masks = outputs.get("masks")
    
    # Filter for persons with sufficient score
    person_indices = [i for i, lab in enumerate(labels) if lab == 1 and scores[i] >= score_threshold]
    
    detections = []
    for i in person_indices:
        x1, y1, x2, y2 = boxes[i].astype(int).tolist()
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
        score = float(scores[i])
        mask = None
        if masks is not None:
            raw_mask = masks[i, 0].cpu().numpy()
            mask = (raw_mask > 0.5).astype(np.uint8)
        detections.append({
            "bbox": (x1, y1, x2, y2),
            "score": score,
            "mask": mask
        })
    
    return detections