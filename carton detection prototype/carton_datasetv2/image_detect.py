from ultralytics import YOLO
import cv2
import matplotlib

model = YOLO("runs/detect/train/weights/best.pt")

results = model("test_images/test3.jpeg", conf=0.5, verbose=False)
new_img = results[0].plot()

cv2.imshow("img", new_img)
cv2.waitKey(0)
cv2.destroyAllWindows()