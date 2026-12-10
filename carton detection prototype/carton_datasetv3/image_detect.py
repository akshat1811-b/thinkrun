from ultralytics import YOLO
import cv2

model = YOLO("runs/detect/train/weights/best.pt")

results = model("test_images/test3.jpeg", conf=0.1, verbose=False)
annotated = results[0].plot()

cv2.imshow("Result", annotated)
cv2.waitKey(0)
cv2.destroyAllWindows()
