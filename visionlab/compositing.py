import numpy as np
import cv2 as cv


def apply_cloak(frame, background, mask):
    # Expand the mask over the color fringe and soften the blend at its border.
    kernel = np.ones((3, 3), np.uint8)
    mask = cv.dilate(mask, kernel, iterations=2)
    mask = cv.GaussianBlur(mask, (5, 5), 0)
    alpha = mask.astype(np.float32) / 255.0
    alpha = alpha[:, :, np.newaxis]

    background_part = background * alpha
    frame_part = frame * (1 - alpha)
    result = background_part + frame_part

    return result.astype(np.uint8)


def apply_cloak_roi(frame, background, mask):
    kernel = np.ones((3, 3), np.uint8)
    mask = cv.dilate(mask, kernel, iterations=2)
    mask = cv.GaussianBlur(mask, (5, 5), 0)

    x, y, w, h = cv.boundingRect(mask)

    if w == 0 or h == 0:
        return frame.copy()

    roi = np.s_[y : y + h, x : x + w]

    alpha = mask[roi].astype(np.float32) / 255.0
    alpha = alpha[:, :, np.newaxis]

    blended = (background[roi] * alpha + frame[roi] * (1 - alpha)).astype(np.uint8)

    if w == frame.shape[1] and h == frame.shape[0]:
        return blended

    result = frame.copy()
    result[roi] = blended

    return result
