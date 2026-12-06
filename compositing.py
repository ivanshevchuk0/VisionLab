import numpy as np
import cv2 as cv


def apply_cloak(frame, background, mask):
    # only selected background pixels, everything else is black(extract the background behind the red object)
    background_part = cv.bitwise_and(background, background, mask=mask)

    mask_inv = cv.bitwise_not(mask)
    frame_part = cv.bitwise_and(frame, frame, mask=mask_inv)

    result = cv.add(frame_part, background_part)
    return result
