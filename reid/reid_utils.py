import torchreid
from torchreid.data.transforms import build_transforms
import cv2
import numpy as np
from PIL import Image
import torch

def setup_reid_model(model_name, num_classes, weights_path, device):
    """Setup ReID model"""
    print("Loading OSNet (torchreid)...")
    model = torchreid.models.build_model(
        name=model_name, num_classes=num_classes, pretrained=True
    )
    if weights_path:
        torchreid.utils.load_pretrained_weights(model, weights_path)
    model.to(device)
    model.eval()
    return model

def build_reid_transforms(height=256, width=128):
    """Build transforms for ReID"""
    _, transform_test = build_transforms(
        height=height, width=width,
        norm_mean=[0.485, 0.456, 0.406],
        norm_std=[0.229, 0.224, 0.225],
        is_train=False,
    )
    return transform_test

def resize_for_reid(img, target_h=256, target_w=128):
    return cv2.resize(img, (target_w, target_h))

def l2_normalize(x, eps=1e-12):
    norm = np.linalg.norm(x)
    return x / (norm + eps)

def extract_embedding_from_crop(crop_bgr, model, transform, device, upscale_factor=1.5):
    """Extract embedding from a crop"""
    if crop_bgr is None or crop_bgr.size == 0:
        return None
    
    # Optionally upscale
    if upscale_factor != 1.0:
        crop_bgr = cv2.resize(crop_bgr, None, fx=upscale_factor, fy=upscale_factor)
    
    # Resize to expected size
    crop_rgb = cv2.cvtColor(resize_for_reid(crop_bgr), cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(crop_rgb)
    tensor = transform(pil).unsqueeze(0).to(device)
    
    with torch.no_grad():
        feat = model(tensor)
    
    emb = feat.cpu().numpy().reshape(-1)
    emb = l2_normalize(emb)
    return emb