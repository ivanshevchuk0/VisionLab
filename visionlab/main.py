import cv2 as cv
from time import perf_counter

from visionlab.capture_frames import capture_background
from visionlab.segmentation import detect_color
from visionlab.calibration import create_calibration_window, get_calibration_values
from visionlab.compositing import apply_cloak_roi
from visionlab.metrics import PerformanceMetrics


def main():
    cap = cv.VideoCapture(0)
    try:
        if not cap.isOpened():
            print("Cannot open camera")
            raise SystemExit(1)

        print("Keep the scene clear while capturing the background.")
        background = capture_background(cap)

        metrics = PerformanceMetrics()

        create_calibration_window()

        while True:
            start = perf_counter()
            ret, frame = cap.read()
            if not ret:
                print("Cannot read a camera frame")
                break

            hsv_values = get_calibration_values()
            start_proc = perf_counter()
            mask = detect_color(frame, *hsv_values)
            final_result = apply_cloak_roi(frame, background, mask)
            end_proc = perf_counter()
            cv.imshow("Selected Mask", mask)
            metrics.update_processing(end_proc - start_proc)

            font = cv.FONT_HERSHEY_SIMPLEX
            cv.putText(
                final_result,
                f"Loop FPS: {metrics.fps:.2f}",
                (40, 40),
                font,
                1,
                (0, 255, 0),
                2,
            )
            cv.putText(
                final_result,
                f"Avg. loop FPS: {metrics.avg_fps:.2f}",
                (40, 80),
                font,
                1,
                (0, 255, 0),
                2,
            )
            cv.putText(
                final_result,
                f"Processing: {metrics.processing_latency:.2f} ms",
                (40, 120),
                font,
                1,
                (0, 255, 0),
                2,
            )
            cv.putText(
                final_result,
                f"AVG. Processing: {metrics.avg_processing_latency:.2f} ms",
                (40, 160),
                font,
                1,
                (0, 255, 0),
                2,
            )
            cv.imshow("Result", final_result)
            key = cv.waitKey(1)

            end = perf_counter()

            metrics.update_fps(end - start)

            if key == ord("q"):
                break
            elif key == ord("r"):
                background = capture_background(cap)

    except RuntimeError as e:
        print(e)
        raise SystemExit(1)
    finally:
        cap.release()
        cv.destroyAllWindows()


if __name__ == "__main__":
    main()