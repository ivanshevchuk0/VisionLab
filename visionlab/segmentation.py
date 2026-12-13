import numpy as np
import cv2 as cv


def detect_color(frame, upper_hue, lower_hue, saturation, value):
    # convert from bgr to hsv
    hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)

    # range
    # OpenCV uses different numerical representation of HSV
    # H(openCV) = H(st.)/2
    # S(openCV) = (S(st.)/100) * 255
    # V(openCV) = (V(st.)/100) * 255

    lower_red1 = np.array([0, saturation, value], dtype=np.uint8)
    upper_red1 = np.array([upper_hue, 255, 255], dtype=np.uint8)

    lower_red2 = np.array([lower_hue, saturation, value], dtype=np.uint8)
    upper_red2 = np.array([179, 255, 255], dtype=np.uint8)

    # If a pixel's values fall within the specified range,
    # the corresponding pixel in the output mask is set to 255 (white);
    # otherwise, it is set to 0 (black)
    mask1 = cv.inRange(hsv, lower_red1, upper_red1)
    mask2 = cv.inRange(hsv, lower_red2, upper_red2)

    # # combine masks
    mask = cv.bitwise_or(mask1, mask2)

    # Bitwise AND between frame and itself preserves the original colors.
    # The mask determines which pixels are copied to the resulting image.
    # Pixels where the mask is 0 remain black.

    # if mask_pixel != 0:
    # result_pixel = frame_pixel & frame_pixel
    # else:
    # result_pixel = 0

    # result = cv.bitwise_and(frame, frame, mask=mask)

    refined = refine_mask(mask)
    result = filter_components(refined)
    cv.imshow("Mask 1", mask1)
    cv.imshow("Mask 2", mask2)
    cv.imshow("Raw Mask", mask)
    cv.imshow("Refined Mask", refined)
    cv.imshow("Filtered Mask", result)

    return result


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

    # example
    # label_ids = np.array([
    # [0, 0, 0, 0],
    # [0, 1, 2, 2],
    # [0, 1, 2, 2],
    # [0, 3, 0, 0]
    # ])
    # largest_label = 2
    return (label_ids == largest_label).astype(np.uint8) * 255
