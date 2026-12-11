import cv2 as cv
from time import perf_counter
import math

from capture_frames import capture_background
from segmentation import detect_color
from compositing import apply_cloak


def main():
    cap = cv.VideoCapture(
        0
    )  # it better not to put this inside of the try block, because cv.VideoCapture(0) could raise an exception before it was assigned
    try:
        if not cap.isOpened():
            print("Cannot open camera")
            raise SystemExit(1)  # even if we exit here, the finally bock is executed

        background = capture_background(cap, 60)
        fps = 0.0
        avg_fps = 0.0
        fps_count = 0
        total_time = 0.0
        while True:
            start = perf_counter()
            ret, frame = cap.read()
            if not ret:
                print("Can't receive frame! ")
                break
            mask = detect_color(frame)
            # cv.imshow("frame", frame)
            # cv.imshow("Mask", mask)

            final_result = apply_cloak(frame, background, mask)

            font = cv.FONT_HERSHEY_SIMPLEX
            cv.putText(final_result, f"FPS: {fps:.2f}", (40, 40), font, 1, (0, 255, 0), 2)
            cv.putText(final_result, f"AVG. FPS: {avg_fps:.2f}", (40, 80), font, 1, (0, 255, 0), 2)
            cv.imshow("Result", final_result)
            key = cv.waitKey(1)

            end = perf_counter()
            elapsed = end - start

            total_time += elapsed
            fps_count += 1

            fps = 1/elapsed
            avg_fps = fps_count/total_time

            if key == ord("q"):
                break

    except RuntimeError as e:
        print(e)
        raise SystemExit(1)
    finally:
        cap.release()
        cv.destroyAllWindows()

if __name__ == "__main__":
    main()
