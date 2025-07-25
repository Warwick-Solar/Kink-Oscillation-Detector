import os
import tempfile
import subprocess
import numpy as np
import cv2
import streamlit as st
from Dataset import normilise, enhancement


def read_numpy(input_path):
    """Read raw video frames into a NumPy array (T, H, W)."""
    cap = cv2.VideoCapture(input_path)
    frames = []
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        frames.append(frame)
    cap.release()
    return np.array(frames).astype(np.float32)


def numpy_to_mp4(frames, fps=10):
    """
    Convert NumPy frames to browser-friendly MP4 (H.264, yuv420p),
    preserving raw brightness without normalisation assumptions.
    """
    if frames.ndim == 3:
        H, W = frames[0].shape
        is_color = False
    elif frames.ndim == 4 and frames.shape[-1] == 3:
        H, W = frames[0].shape[:2]
        is_color = True
    else:
        raise ValueError("Frames must be (T, H, W) or (T, H, W, 3)")

    tmp_raw = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    tmp_raw.close()
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(tmp_raw.name, fourcc, fps, (W, H), isColor=True)

    for frame in frames:
        if not is_color and frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        out.write(frame)
    out.release()

    # Convert to H.264/yuv420p
    tmp_final = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    tmp_final.close()
    cmd = [
        "ffmpeg", "-y",
        "-i", tmp_raw.name,
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        tmp_final.name,
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    os.remove(tmp_raw.name)
    return tmp_final.name


def play_numpy_frames(input_path, label="Raw", fps=10, enhance=False, diff=False):
    """
    Convert NumPy frames to MP4 (H.264) and play in Streamlit.
    Args:
        frames (np.ndarray): Array of shape (T, H, W) or (T, H, W, 3).
        label (str): Video label for display.
        fps (int): Frames per second for the video.
    """
    try:
        frames = read_numpy(input_path)

        if enhance:
            frames = enhancement(frames)

        if diff:
            frames = np.diff(frames, axis=0)
            frames = normilise(frames)

        frames = to_uint8(frames)

        mp4_path = numpy_to_mp4(frames, fps=fps)
        st.markdown(f"**{label}**")
        with open(mp4_path, "rb") as f:
            st.video(f.read(), loop=True, autoplay=True)
        os.remove(mp4_path)
    except Exception as e:
        st.error(f"Could not play processed video: {e}")


def to_uint8(frames):
    frames = 255 * (frames - frames.min())/(frames.max() - frames.min())
    frames = frames.astype(np.uint8)
    return frames





