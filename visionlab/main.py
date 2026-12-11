import cv2 as cv

from src.capture_frames import capture_background
from visionlab.segmentation import detect_color
from src.compositing import apply_cloak


def main():
    cap = cv.VideoCapture(
        0
    )  # it better not to put this inside of the try block, because cv.VideoCapture(0) could raise an exception before it was assigned
    try:
        if not cap.isOpened():
            print("Cannot open camera")
            raise SystemExit(1)  # even if we exit here, the finally bock is executed

        background = capture_background(cap, 60)

        while True:
            ret, frame = cap.read()
            if not ret:
                print("Can't receive frame! ")
                break
            mask = detect_color(frame)
            
            # cv.imshow("frame", frame)
            # cv.imshow("Mask", mask)

            final_result = apply_cloak(frame, background, mask)
            cv.imshow("Result", final_result)
            if cv.waitKey(1) == ord("q"):
                break

    except RuntimeError as e:
        print(e)
        raise SystemExit(1)
    finally:
        cap.release()
        cv.destroyAllWindows()

if __name__ == "__main__":
    main()
