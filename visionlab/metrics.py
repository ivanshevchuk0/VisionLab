
class PerformanceMetrics:
    def __init__(self):
        # fps
        self.fps = 0.0
        self.avg_fps = 0.0
        self.fps_count = 0
        self.total_time = 0.0

        # processing
        self.processing_latency = 0.0
        self.total_processing_time = 0.0
        self.avg_processing_latency = 0.0
        self.processing_count = 0

    def update_processing(self, elapsed):
        self.processing_count += 1
        self.processing_latency = elapsed * 1000
        self.total_processing_time += self.processing_latency
        self.avg_processing_latency = self.total_processing_time / self.processing_count

    def update_fps(self, elapsed):
        self.fps_count += 1
        self.total_time += elapsed
        self.fps = 1 / elapsed
        self.avg_fps = self.fps_count / self.total_time
