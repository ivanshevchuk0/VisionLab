import cv2 as cv

WINDOW_NAME = "Color Palette"

def onChange(_):
    pass

def create_calibration_window():
    cv.namedWindow("Color Palette")
    cv.createTrackbar("Hue - 1", WINDOW_NAME, 12, 90, onChange)
    cv.createTrackbar("Hue - 2", WINDOW_NAME, 165, 179, onChange)
    cv.createTrackbar("Saturation", WINDOW_NAME, 130, 255, onChange)
    cv.createTrackbar("Value", WINDOW_NAME, 30, 255, onChange)

def get_calibration_values():
    upper_hue = cv.getTrackbarPos("Hue - 1", "Color Palette")
    lower_hue = cv.getTrackbarPos("Hue - 2", "Color Palette")
    saturation = cv.getTrackbarPos("Saturation", "Color Palette")
    value = cv.getTrackbarPos("Value", "Color Palette")

    return upper_hue, lower_hue, saturation, value