import numpy as np
import cv2 as cv

cap = cv.VideoCapture(0)
if not cap.isOpened():
    print("Cannot open camera")
    raise SystemExit(1)

while True:
    ret, frame = cap.read()

    if not ret:
        print("Can't receive frame! ")
        break

    cv.imshow("frame", frame)

    if cv.waitKey(1) == ord("q"):
        break

cap.release()
cv.destroyAllWindows()
