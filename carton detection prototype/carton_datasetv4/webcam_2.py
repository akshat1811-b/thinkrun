from ultralytics import YOLO
import cv2
from collections import Counter


MODEL_PATH = "runs/detect/train5/weights/best.pt"

IGNORE_CLASSES = {"siri seeds", "ghee"}
DISPLAY_CLASSES = ["coffee day", "marie-top"]  # fixed order

CONF_THRESHOLD = 0.3

HOLD_FRAMES = 15        # label & count persistence
BOX_HOLD_FRAMES = 10    # box persistence (increase = slower boxes)

# Colors (BGR)
BOX_COLOR = (0, 255, 0)
TEXT_COLOR = (0, 255, 0)
COUNT_COLOR = (0, 0, 255)

FONT_SCALE = 1.2
THICKNESS = 3


# Load model
model = YOLO(MODEL_PATH)

# Open webcam
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Cannot open webcam")
    exit()

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# Fullscreen window
window_name = "Carton Detection"
cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
cv2.setWindowProperty(
    window_name,
    cv2.WND_PROP_FULLSCREEN,
    cv2.WINDOW_FULLSCREEN
)

# -------- TEMPORAL STATE --------
frame_count = 0

last_seen = {}       # class -> last frame seen
last_count = {}      # class -> last count

last_boxes = {}      # class -> list of boxes
last_box_seen = {}   # class -> last frame seen
# --------------------------------

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1
    annotated_frame = frame.copy()

    results = model(frame, conf=CONF_THRESHOLD, verbose=False)
    r = results[0]

    current_counts = Counter()
    current_boxes = {}

    if r.boxes is not None and len(r.boxes) > 0:
        for box, cls_id in zip(r.boxes.xyxy, r.boxes.cls):
            cls = model.names[int(cls_id)]

            if cls in IGNORE_CLASSES:
                continue
            if cls not in DISPLAY_CLASSES:
                continue

            current_counts[cls] += 1
            last_seen[cls] = frame_count

            current_boxes.setdefault(cls, []).append(box)
            last_box_seen[cls] = frame_count

    final_counts = {}

    for cls, cnt in current_counts.items():
        final_counts[cls] = cnt
        last_count[cls] = cnt

    for cls in DISPLAY_CLASSES:
        if cls not in final_counts:
            if cls in last_seen and frame_count - last_seen[cls] <= HOLD_FRAMES:
                final_counts[cls] = last_count.get(cls, 0)
            else:
                final_counts[cls] = 0

    stable_boxes = {}

    for cls in DISPLAY_CLASSES:
        if cls in current_boxes:
            stable_boxes[cls] = current_boxes[cls]
            last_boxes[cls] = current_boxes[cls]

        elif cls in last_boxes and frame_count - last_box_seen.get(cls, 0) <= BOX_HOLD_FRAMES:
            stable_boxes[cls] = last_boxes[cls]

        else:
            last_boxes.pop(cls, None)
            last_box_seen.pop(cls, None)

    for cls, boxes in stable_boxes.items():
        for box in boxes:
            x1, y1, x2, y2 = map(int, box)

            cv2.rectangle(
                annotated_frame,
                (x1, y1),
                (x2, y2),
                BOX_COLOR,
                2
            )

            cv2.putText(
                annotated_frame,
                cls,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                FONT_SCALE,
                TEXT_COLOR,
                THICKNESS
            )

    h, w, _ = annotated_frame.shape
    y = 50

    for cls in DISPLAY_CLASSES:
        count = final_counts.get(cls, 0)
        text = f"{cls}: {count}"

        (tw, _), _ = cv2.getTextSize(
            text,
            cv2.FONT_HERSHEY_SIMPLEX,
            FONT_SCALE,
            THICKNESS
        )

        x = 20

        cv2.putText(
            annotated_frame,
            text,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            FONT_SCALE,
            COUNT_COLOR,
            THICKNESS
        )
        y += 50

    cv2.imshow(window_name, annotated_frame)

    # Exit
    key = cv2.waitKey(1)
    if key == ord('q') or key == 27:
        break

cap.release()
cv2.destroyAllWindows()
