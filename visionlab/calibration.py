import cv2 as cv

from visionlab.segmentation import DEFAULT_HSV

WINDOW_NAME = "Color Palette"
TRACKBARS = (
    ("Low hue max", 90),
    ("High hue min", 179),
    ("Saturation min", 255),
    ("Value min", 255),
)


def on_change(_):
    pass


def create_calibration_window():
    cv.namedWindow(WINDOW_NAME)
    for (name, maximum), default in zip(TRACKBARS, DEFAULT_HSV):
        cv.createTrackbar(name, WINDOW_NAME, default, maximum, on_change)


def get_calibration_values():
    return tuple(cv.getTrackbarPos(name, WINDOW_NAME) for name, _ in TRACKBARS)
