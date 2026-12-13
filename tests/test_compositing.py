import numpy as np
from visionlab.compositing import apply_cloak


def test_cloak_full_mask():
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    frame[:, :] = (255, 0, 0)

    background = np.zeros((100, 100, 3), dtype=np.uint8)
    background[:, :] = (0, 255, 0)

    mask = np.full((100, 100), 255, dtype=np.uint8)

    result = apply_cloak(frame, background, mask)

    assert np.array_equal(result, background)
    assert result.shape == (100, 100, 3)
    assert result.dtype == np.uint8

def test_cloak_empty_mask():
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    frame[:, :] = (255, 0, 0)

    background = np.zeros((100, 100, 3), dtype=np.uint8)
    background[:, :] = (0, 255, 0)

    mask = np.full((100, 100), 0, dtype=np.uint8)

    result = apply_cloak(frame, background, mask)

    assert np.array_equal(result, frame)
    assert result.shape == (100, 100, 3)
    assert result.dtype == np.uint8