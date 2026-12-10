from ultralytics import YOLO
import cv2
import matplotlib

model = YOLO("runs/detect/train7/weights/best.pt")

cam = cv2.VideoCapture(0)

while True:
    ret,frame = cam.read()
    if not ret: break

    # frame = cv2.flip(frame,1)

    results = model(frame,conf=0.2, iou=0.7, verbose=False)

    box = results[0].plot()
    cv2.imshow("live feed", box)

    if cv2.waitKey(1) & 0xFF==ord('q'): break

cam.release()
cv2.destroyAllWindows()