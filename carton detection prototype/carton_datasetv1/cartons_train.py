from ultralytics import YOLO
def main():
    model = YOLO("runs/detect/train7/weights/best.pt")

    model.train(
        data="data.yaml",
        epochs = 20,
        imgsz=640,
        batch=8
    )

if __name__ == "__main__":
    main()