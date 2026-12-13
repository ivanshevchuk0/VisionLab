import cv2 as cv
from time import perf_counter

from capture_frames import capture_background
from segmentation import detect_color
from calibration import create_calibration_window, get_calibration_values
from compositing import apply_cloak
from metrics import PerformanceMetrics


def main():
    cap = cv.VideoCapture(
        0
    )  # it better not to put this inside of the try block, because cv.VideoCapture(0) could raise an exception before it was assigned
    try:
        if not cap.isOpened():
            print("Cannot open camera")
            raise SystemExit(1)  # even if we exit here, the finally bock is executed

        background = capture_background(cap, 60)

        metrics = PerformanceMetrics()

        create_calibration_window()

        while True:
            start = perf_counter()
            ret, frame = cap.read()
            if not ret:
                print("Can't receive frame! ")
                break

            # processing
            start_proc = perf_counter()
            hsv_values = get_calibration_values()  # tuple
            mask = detect_color(frame, *hsv_values)
            final_result = apply_cloak(frame, background, mask)
            end_proc = perf_counter()
            cv.imshow("Mask", mask)
            metrics.update_processing(end_proc - start_proc)

            font = cv.FONT_HERSHEY_SIMPLEX
            cv.putText(
                final_result,
                f"FPS: {metrics.fps:.2f}",
                (40, 40),
                font,
                1,
                (0, 255, 0),
                2,
            )
            cv.putText(
                final_result,
                f"AVG. FPS: {metrics.avg_fps:.2f}",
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
                background = capture_background(cap, 60)

    except RuntimeError as e:
        print(e)
        raise SystemExit(1)
    finally:
        cap.release()
        cv.destroyAllWindows()


if __name__ == "__main__":
    main()
