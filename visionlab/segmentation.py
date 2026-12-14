import numpy as np
import cv2 as cv

DEFAULT_HSV = (12, 165, 130, 30)


def threshold_red(frame, upper_hue, lower_hue, saturation, value):
    hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)

    # Red straddles the wraparound point of OpenCV's 0–179 hue scale.
    lower_red1 = np.array([0, saturation, value], dtype=np.uint8)
    upper_red1 = np.array([upper_hue, 255, 255], dtype=np.uint8)
    lower_red2 = np.array([lower_hue, saturation, value], dtype=np.uint8)
    upper_red2 = np.array([179, 255, 255], dtype=np.uint8)

    mask1 = cv.inRange(hsv, lower_red1, upper_red1)
    mask2 = cv.inRange(hsv, lower_red2, upper_red2)
    return cv.bitwise_or(mask1, mask2)


def detect_color(frame, upper_hue, lower_hue, saturation, value):
    mask = threshold_red(frame, upper_hue, lower_hue, saturation, value)
    return filter_components(refine_mask(mask))


def refine_mask(mask):
    kernel = np.ones((3, 3), np.uint8)
    mask = cv.morphologyEx(mask, cv.MORPH_OPEN, kernel)  # erosion -> dilation
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, kernel)  # dilation -> erosion
    return mask


def filter_components(mask):
    total_labels, label_ids, stats, _ = cv.connectedComponentsWithStats(mask)

    if total_labels == 1:
        return mask

    max_area = 0
    largest_label = 0

    for i in range(1, total_labels):
        area = stats[i, cv.CC_STAT_AREA]
        if area > max_area:
            max_area = area
            largest_label = i

    return (label_ids == largest_label).astype(np.uint8) * 255
