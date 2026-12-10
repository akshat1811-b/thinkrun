# from ultralytics import YOLO
# import cv2
#
# # def test(file):
# model = YOLO("runs/detect/train5/weights/best.pt")
#
# results = model("test_images/try1.jpeg", conf=0.5, verbose=False)
# annotated = results[0].plot()
#
# cv2.imshow("Result", annotated)
#
#
# cv2.waitKey(0)
# cv2.destroyAllWindows()



# from ultralytics import YOLO
#
# model = YOLO("runs/detect/train/weights/best.pt")
#
# def get_carton_names(image_path):
#     results = model(image_path, conf=0.5, verbose=False)
#     r = results[0]
#
#     class_ids = r.boxes.cls.tolist()
#     carton_names = [model.names[int(i)] for i in class_ids]
#
#     return carton_names




from ultralytics import YOLO
import cv2
import numpy as np

model = YOLO("runs/detect/train5/weights/best.pt")

def carton_name_from_byte(image_bytes: bytes):
    np_img = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(np_img, cv2.IMREAD_COLOR)

    results = model(img, conf=0.5, verbose=False)
    r = results[0]

    class_ids = r.boxes.cls.tolist()
    carton_names = [model.names[int(i)] for i in class_ids]

    return carton_names