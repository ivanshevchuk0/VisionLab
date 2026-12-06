import cv2 as cv

from capture_frames import capture_background
from segmentation import detect_color


def main():
    cap = cv.VideoCapture(
        0
    )  # it better not to put this inside of the try block, because cv.VideoCapture(0) could raise an exception before it was assigned
    try:
        if not cap.isOpened():
            print("Cannot open camera")
            raise SystemExit(1)  # even if we exit here, the finally bock is executed

        background = capture_background(cap, 60)
        mask1, mask2 = detect_color(background)

        cv.imshow("Background", background)
        cv.imshow("Mask 1", mask1)
        cv.imshow("Mask 2", mask2)

        cv.waitKey(0)
    except RuntimeError as e:
        print(e)
        raise SystemExit(1)
    finally:
        cap.release()
        cv.destroyAllWindows()

    # while True:
    #     ret, frame = cap.read()

    #     if not ret:
    #         print("Can't receive frame! ")
    #         break

    #     cv.imshow("frame", frame)

    #     if cv.waitKey(1) == ord("q"):
    #         break


if __name__ == "__main__":
    main()
