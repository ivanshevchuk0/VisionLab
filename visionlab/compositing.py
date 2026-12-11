import numpy as np
import cv2 as cv


def apply_cloak(frame, background, mask):
    kernel = np.ones((3, 3), np.uint8)
    mask = cv.dilate(mask, kernel, iterations=2)
    mask = cv.GaussianBlur(mask, (5, 5), 0)
    # R=\alpha B+(1-\alpha)F
    # normalize the mask
    alpha = mask.astype(np.float32) / 255.0
    alpha = alpha[:, :, np.newaxis]  # now it's shaped as [480, 640, 1]

    background_part = background * alpha
    frame_part = frame * (
        1 - alpha
    )  # inverse the alpha, but the problem is that we have red residue of the cloack, therefore, the delition algorithm is introduced.
    result = background_part + frame_part

    # only selected background pixels, everything else is black(extract the background behind the red object)
    # background_part = cv.bitwise_and(background, background, mask=mask)
    # mask_inv = cv.bitwisqe_not(mask)
    # frame_part = cv.bitwise_and(frame, frame, mask=mask_inv)
    # result = cv.add(frame_part, background_part)

    return result.astype(np.uint8)
