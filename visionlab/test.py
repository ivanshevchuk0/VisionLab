import numpy as np
import cv2 as cv

cap = cv.VideoCapture(0)  # capture
if not cap.isOpened: # checking whether cap have initialized the capture
    print("Cannot open camera")
    exit()
while True:
    # capture frame-by-frame
    ret, frame = cap.read()  # ret is true, if the frame was successfully captured

    if not ret:
        print("Can't receive frame! ")
        break

    gray = cv.cvtColor(
        frame, cv.COLOR_BGR2GRAY
    )  # use this func to convert image from one color space to another

    cv.imshow("frame", gray)
    if cv.waitKey(1) == ord("q"):  # waits 1 ms
        # waitKey returns integer key code, equal to ASCII
        #  #ord() converts a character into its Unicode code point, which is identical to ASCII for standard ASCII characters
        break


cap.release()
cv.destroyAllWindows()
