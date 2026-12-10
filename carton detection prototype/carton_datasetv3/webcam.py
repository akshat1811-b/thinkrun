from ultralytics import YOLO
import cv2
import logging

logging.getLogger("ultralytics").setLevel(logging.ERROR)

def main():
    model = YOLO("runs/detect/train/weights/best.pt")  # update trainX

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

        results = model(frame, conf=0.5, verbose=False)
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

if __name__ == "__main__":
    main()
