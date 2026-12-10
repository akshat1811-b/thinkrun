from ultralytics import YOLO

def main():
    model = YOLO("cartons_dataset/yolo11n.pt")

    model.train(
        data="cartons_dataset/data.yaml",
        epochs=15,
        imgsz=640,
        batch=8,
        device=0,
        workers=4,
        optimizer="SGD",
        lr0=0.01,
        momentum=0.937,
        project="runs",
        name="carton_detector3"
    )

if __name__ == "__main__":
    main()