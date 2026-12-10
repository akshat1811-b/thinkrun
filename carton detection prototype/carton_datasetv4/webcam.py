from ultralytics import YOLO
import cv2
import logging

logging.getLogger("ultralytics").setLevel(logging.ERROR)

def test():
    model = YOLO("runs/detect/train5/weights/best.pt")

    cap = cv2.VideoCapture(0)

    window_name = "Carton Detection - Fullscreen"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(
        window_name,
        cv2.WND_PROP_FULLSCREEN,
        cv2.WINDOW_FULLSCREEN
    )

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame, conf=0.8, verbose=False)
        annotated = results[0].plot()

        cv2.imshow(window_name, annotated)


        if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
            break

        # Exit on ESC or q
        key = cv2.waitKey(1)
        if key == 27 or key == ord('q'):  # ESC or q
            break

    cap.release()
    cv2.destroyAllWindows()

# if __name__ == "__main__":
#     main()


import numpy as np

from ultralytics import YOLO
import cv2

model = YOLO("runs/detect/train/weights/best.pt")

def detect_carton(image_bytes):
    # Convert bytes → OpenCV image
    np_arr = np.frombuffer(image_bytes, np.uint8)
    frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    results = model(frame, conf=0.8, verbose=False)

    detections = []
    for box in results[0].boxes:
        detections.append({
            "cls": int(box.cls[0]),
            "conf": float(box.conf[0]),
            "xyxy": box.xyxy[0].tolist()
        })

    return detections