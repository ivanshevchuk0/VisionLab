import cv2 as cv
import numpy as np

from visionlab.segmentation import detect_color, filter_components, refine_mask


def test_detect_red():
    frame = np.zeros((5, 5, 3), dtype=np.uint8)
    frame[:, :] = (0, 0, 255)

    mask = detect_color(frame, 12, 165, 130, 30)

    assert mask.shape == (5, 5)
    assert mask.dtype == np.uint8
    assert np.all(mask == 255)

def test_detect_mixed_colors():
    frame = np.zeros((10, 10, 3), dtype=np.uint8)
    frame[:, :5] = (0, 0, 255) # left half 
    frame[:, 5:] = (255, 0, 0) # right half

    mask = detect_color(frame, 12, 165, 130, 30) # detects red color

    assert mask.shape == (10, 10)
    assert mask.dtype == np.uint8
    assert np.all(mask[:, :5] == 255) # detected 
    assert np.all(mask[:, 5:] == 0) # was not detected


def test_detect_red_across_hue_wraparound(monkeypatch):
    def fail_if_displayed(*args):
        raise AssertionError("Segmentation should not open a window")

    monkeypatch.setattr(cv, "imshow", fail_if_displayed)
    hsv = np.full((10, 15, 3), (0, 255, 255), dtype=np.uint8)
    hsv[:, 5:10, 0] = 179
    hsv[:, 10:, 1] = 0

    frame = cv.cvtColor(hsv, cv.COLOR_HSV2BGR)
    mask = detect_color(frame, 12, 165, 130, 30)

    assert np.all(mask[:, :10] == 255)
    assert np.all(mask[:, 10:] == 0)


def test_refine_mask():
    mask = np.zeros((100, 100), dtype=np.uint8)

    mask[30:70, 30:70] = 255  # Main object
    mask[10, 10] = 255       # Noise
    mask[50, 50] = 0         # Small hole

    refined = refine_mask(mask)

    assert refined[10, 10] == 0
    assert refined[50, 50] == 255
    assert refined[40, 40] == 255
    assert refined.shape == (100, 100)
    assert refined.dtype == np.uint8

def test_filter_components():
    mask = np.zeros((100, 100), dtype=np.uint8)

    mask[10:20, 10:20] = 255  # Small component
    mask[30:70, 30:70] = 255  # Largest component
    mask[80:95, 80:95] = 255  # Medium component

    filtered = filter_components(mask)

    assert np.all(filtered[10:20, 10:20] == 0)
    assert np.all(filtered[80:95, 80:95] == 0)
    assert np.all(filtered[30:70, 30:70] == 255)

    assert filtered.shape == (100, 100)
    assert filtered.dtype == np.uint8
