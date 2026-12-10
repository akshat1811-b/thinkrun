from fastapi import FastAPI, File, UploadFile
import numpy as np
from image_detect import carton_name_from_byte
from collections import Counter
# from webcam import detect_carton, test

app = FastAPI()

@app.post("/detect")
async def detect(file: UploadFile = File(...)):
    image_bytes = await file.read()
    # detections = detect_carton(image_bytes)
    carton_names = carton_name_from_byte(image_bytes)
    counts = dict(Counter(carton_names))

    return {
        "success": True,
        "detections": carton_names,
        "counted": counts
    }