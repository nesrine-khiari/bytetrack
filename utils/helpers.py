import numpy as np

def get_color(track_id):
    """Get consistent color for a track ID"""
    np.random.seed(int(track_id) + 12345)
    return tuple(np.random.randint(40, 230, 3).tolist())