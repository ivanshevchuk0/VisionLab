from visionlab.metrics import PerformanceMetrics
import pytest


def test_initialization():
    metrics = PerformanceMetrics()

    # fps
    assert metrics.fps == 0.0
    assert metrics.avg_fps == 0.0
    assert metrics.fps_count == 0
    assert metrics.total_time == 0.0

    # processing
    assert metrics.processing_latency == 0.0
    assert metrics.total_processing_time == 0.0
    assert metrics.avg_processing_latency == 0.0
    assert metrics.processing_count == 0

@pytest.fixture
def metrics():
    return PerformanceMetrics()

def test_average_processing_latency(metrics):
    metrics.update_processing(0.1)
    metrics.update_processing(0.2)
    metrics.update_processing(0.3)

    assert metrics.processing_count == 3
    assert metrics.fps_count == 0

    assert metrics.processing_latency == pytest.approx(300)
    assert metrics.total_processing_time == pytest.approx(600)
    assert metrics.avg_processing_latency == pytest.approx(200)

def test_average_fps(metrics):
    metrics.update_fps(0.1)
    metrics.update_fps(0.2)
    metrics.update_fps(0.3)

    assert metrics.fps_count == 3
    assert metrics.processing_count == 0

    assert metrics.total_time == pytest.approx(0.6)
    assert metrics.fps == pytest.approx(1/0.3)
    assert metrics.avg_fps == pytest.approx(3/0.6) 
