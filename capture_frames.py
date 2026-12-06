import numpy as np
import cv2 as cv

cap = cv.VideoCapture(0)
if not cap.isOpened():
    print("Cannot open camera")
    raise SystemExit(1)

frames = []

for i in range(60):
    ret, frame = cap.read()
    if not ret:
        print("Can't receive frame! ")
        cap.release()
        raise SystemExit(1)
    frames.append(frame)

background = np.median(frames, axis=0).astype(np.uint8) # go through one pixel position on every picture finding median, visiting all the pixels
print(background.shape)
print(background.dtype)
cv.imshow("Median image", background)
cv.waitKey(0) # wait indefinitely until the key is pressed

cap.release()
cv.destroyAllWindows()
