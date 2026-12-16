import numpy as np
from visionlab.compositing import apply_cloak, apply_cloak_roi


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


def test_roi_equivalence():
    rng = np.random.default_rng(42)

    frame = rng.integers(0, 256, (100, 150, 3), dtype=np.uint8)
    background = rng.integers(0, 256, (100, 150, 3), dtype=np.uint8)

    empty = np.zeros((100, 150), dtype=np.uint8)
    full = np.full((100, 150), 255, dtype=np.uint8)

    partial = empty.copy()
    partial[20:70, 30:90] = 255

    edge = empty.copy()
    edge[:30, :40] = 255

    disconnected = partial.copy()
    disconnected[-10:, -10:] = 255

    for mask in [empty, full, partial, edge, disconnected]:
        original = apply_cloak(frame, background, mask)
        optimized = apply_cloak_roi(frame, background, mask)

        assert np.array_equal(original, optimized)
