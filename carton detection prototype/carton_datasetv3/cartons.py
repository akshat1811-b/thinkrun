from  ultralytics import YOLO
import cv2
import matplotlib

def main():
    model = YOLO("yolov8n.pt")

    model.train(
        data = "data.yaml",
        epochs=100,
        imgsz=640,
        batch=8,
        workers=0
    )

if __name__ == "__main__":
    main()