from ultralytics import YOLO

# Load trained model
model = YOLO("runs/detect/runs/carton_detector3/weights/best.pt")

# Run prediction
results = model.predict(
    source="images/c1_2.JPG",   # Change to your image
    conf=0.3,
    save=True,
    show=True
)