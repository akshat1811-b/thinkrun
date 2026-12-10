from ultralytics import YOLO
import cv2
import matplotlib

model = YOLO("runs/detect/train7/weights/best.pt")

image_path = "test_images/test2.jpeg"

results = model(image_path, conf=0.5, verbose=False)

new_image = results[0].plot()
print("Loaded classes:", model.names)
print("Boxes object:", results[0].boxes)


cv2.imshow("ans",new_image)
cv2.waitKey(0)
cv2.destroyAllWindows()