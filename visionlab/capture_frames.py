import numpy as np
# import cv2 as cv


def capture_background(cap, num_frames=60):
    if num_frames <= 0:
        raise ValueError("The number of frames must be positive! ")

    frames = []
    for _ in range(num_frames):
        ret, frame = cap.read()
        if not ret:
            raise RuntimeError("Failed to capture a frame!")
        frames.append(frame)

    # OpenCV typically represents pixels as 8-bit unsigned integers
    # np.median return float64
    # this creates an entirely new image from the calculated median values
    background = np.median(frames, axis=0).astype(
        np.uint8
    )  # go through one pixel position on every picture finding median, visiting all the pixels
    return background
