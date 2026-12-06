import numpy as np
import cv2 as cv


def detect_color(frame):
    # convert from bgr to hsv
    hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)

    # range
    # OpenCV uses different numerical representation of HSV
    # H(openCV) = H(st.)/2
    # S(openCV) = (S(st.)/100) * 255
    # V(openCV) = (V(st.)/100) * 255
    lower_red1 = np.array([0, 120, 70], dtype=np.uint8)
    upper_red1 = np.array([10, 255, 255], dtype=np.uint8)
    lower_red2 = np.array([170, 120, 70], dtype=np.uint8)
    upper_red2 = np.array([179, 255, 255], dtype=np.uint8)

    # If a pixel's values fall within the specified range,
    # the corresponding pixel in the output mask is set to 255 (white);
    # otherwise, it is set to 0 (black)
    mask1 = cv.inRange(hsv, lower_red1, upper_red1)
    mask2 = cv.inRange(hsv, lower_red2, upper_red2)

    # combine masks
    mask = cv.bitwise_or(mask1, mask2)

    return mask1, mask2
