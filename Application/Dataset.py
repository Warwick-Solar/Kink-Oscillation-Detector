import os
import numpy as np
import pandas as pd
import cv2
import scipy as sp
import torch
import torchvision.transforms as T
from torch.utils.data import Dataset
import warnings
from Augmentations import augment


TRANSFORM = T.Compose([
            T.Resize((250, 250), antialias=True)
    ])


def apply_clahe_to_video(frames, clip_limit=2.0, tile_grid_size=(8, 8)):
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    enhanced_frames = []

    for f in frames:
        # Ensure frame is in 8-bit format
        f_uint8 = cv2.normalize(f, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        f_clahe = clahe.apply(f_uint8)
        enhanced_frames.append(f_clahe.astype(np.float32))  # keep float32 for further processing

    return np.stack(enhanced_frames)  # shape: (T, H, W)

def enhancement(frames):
     # 1. Temporal median filtering
    frames = sp.ndimage.median_filter(frames, size=(3, 1, 1))
    # 2. Spatial Gaussian smoothing
    frames = sp.ndimage.filters.gaussian_filter(frames, sigma=(0, 1, 1)) 
    # 3. CLAHE per-frame
    frames = apply_clahe_to_video(frames)
    return frames

def normilise(frames):
        p_low, p_high = np.percentile(frames, [0.01, 99.99])
        frames = np.clip(frames, p_low, p_high)
        # scale frames values to (0,1)
        frames = (frames - frames.min()) /  (frames.max() - frames.min())
        frames = (frames - 0.485) / 0.229
        return frames

def read_video(video_path, max_len, batch_like=False, is_augmented=False, two_channels=False, enhance=False):
    cap = cv2.VideoCapture(video_path)
    frames = []
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        frames.append(frame)
    cap.release()

    raw_frames = np.array(frames).astype(np.float32) # (T, H, W)

    if enhance:
        raw_frames = enhancement(raw_frames)
    
    diff_frames = np.diff(raw_frames, axis=0)

    raw_frames = raw_frames[0:-1]

    if two_channels:
        raw_frames = normilise(raw_frames)
        diff_frames = normilise(diff_frames)
        frames = np.stack([raw_frames, diff_frames], axis=1)  # (T, 2, H, W)
    else:
        diff_frames = normilise(diff_frames)
        # add aditional channel axis
        frames = diff_frames[:, np.newaxis, :, :]  # (T, 1, H, W)
    
    if is_augmented:
        frames = augment(frames)
    
    while frames.shape[0] < max_len:
        frames = np.concatenate((frames, frames), axis=0)
    frames = frames[:max_len, :, :, :]
    
    frames = torch.from_numpy(frames)  # Convert to tensor
    
    # Apply transformations
    frames = TRANSFORM(frames)

    if batch_like:
        frames = frames.unsqueeze(0)
    
    return frames.to(torch.float32)
    

class KinkOscDataset(Dataset):
    def __init__(self, labels_path, max_len=100, is_dir_path=True, is_augmented=False, two_channels=False, enhance=False):
        self.is_dir_path = is_dir_path
        self.max_len = max_len
        self.is_augmented = is_augmented
        self.two_channels = two_channels
        self.enhance = enhance

        if self.is_dir_path:
            self.labels = [
                os.path.join(labels_path, f) for f in os.listdir(labels_path) if f.endswith(".mp4")
            ]
        else:
            self.labels = pd.read_csv(labels_path)
       

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        if self.is_dir_path:
            path = self.labels[idx]
            label = 2
        else:
            path, label = self.labels.iloc[idx]

        data = read_video(
            path, max_len=self.max_len, 
            is_augmented=self.is_augmented, 
            two_channels=self.two_channels,
            enhance = self.enhance 
        )
    
        return data.to(torch.float32), torch.tensor(label, dtype=torch.long)