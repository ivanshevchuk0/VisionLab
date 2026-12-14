import numpy as np


def capture_background(cap, num_frames=60):
    if num_frames <= 0:
        raise ValueError("The number of frames must be positive.")

    frames = []
    for _ in range(num_frames):
        ret, frame = cap.read()
        if not ret:
            raise RuntimeError("Failed to capture a background frame.")
        frames.append(frame)

    return np.median(frames, axis=0).astype(np.uint8)
