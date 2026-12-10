from ultralytics import YOLO
import cv2

model = YOLO("runs/detect/train2/weights/best.pt")

cam = cv2.VideoCapture(0)

class_names = {
    0: "apple",
    1: "banana",
    2: "grape",
    3: "orange",
    4: "pineapple",
    5: "watermelon",
}

fruits_count = {
    "apple" : set(),
    "banana" : set(),
    "orange" : set(),
    "grape" : set(),
    "pineapple" : set(),
    "watermelon" : set()
}

last_seen = {name: {} for name in class_names.values()}
missed_frames = 10

cv2.namedWindow("cam", cv2.WINDOW_NORMAL)
cv2.setWindowProperty(
    "cam",
    cv2.WND_PROP_FULLSCREEN,
    cv2.WINDOW_FULLSCREEN
)


while True:


    ret,frame = cam.read()
    if not ret: break
    # this is if cam is busy for any other application
    frame = cv2.flip(frame,1)

    # results = model(frame)
    results = model.track(frame, persist=True, tracker="botsort.yaml", conf=0.35)

    for fruit in list(last_seen.keys()):
        for tid in list(last_seen[fruit].keys()):
            last_seen[fruit][tid]+=1
    #total = set()

    # results give outcome of applying model on frame, that result has bounding boxes
    for r in results:
        if r.boxes.id is None: continue

        for box,tid in zip(r.boxes, r.boxes.id):
            tid = int(tid)
            #total.add(tid)
            cl = int(box.cls[0])
            conf = float(box.conf[0])
            fruit_name = class_names.get(cl)

            if fruit_name is None: continue

            last_seen[fruit_name][tid] = 0
            fruits_count[fruit_name].add(tid)

            x1,y1,x2,y2 = map(int,box.xyxy[0])

            label = f"{fruit_name} {conf:.2f}"

            cv2.rectangle(frame,(x1,y1),(x2,y2), (0,255,0), 1)
            cv2.putText(frame, label, (x1,y1-10), cv2.FONT_HERSHEY_SIMPLEX ,0.5, (0,255,0), 1)

    for fruit in list(last_seen.keys()):
        for tid in list(last_seen[fruit].keys()):
            if last_seen[fruit][tid] > missed_frames:
                last_seen[fruit].pop(tid)
                fruits_count[fruit].discard(tid)


    y_offset = 40
    for fruit, ids in fruits_count.items():
        text = f"{fruit}: {len(ids)}"
        cv2.putText(
            frame,
            text,
            (20, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )
        y_offset += 30



    cv2.imshow("cam",frame)

    if cv2.waitKey(1) & 0xFF == ord('q') : break

cam.release()
cv2.destroyAllWindows()





# step 1: setup of camera etc
# step 2: making boxes on the frames
# step 3: introducing tracker
# step 4: integrating tracker with set
# step 5: printing the individual set lengths with fruit names