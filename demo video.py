import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from ultralytics import YOLO
import cv2

MODEL_S = r"C:\Users\LENOVO\Desktop\DL FINAL EXAM\runs\detect\cardd_yolov8s\weights\best.pt"
VIDEO   = r"C:\Users\LENOVO\Desktop\DL FINAL EXAM\GMC Yukon Crash Repair  Side Collision Damage Rebuild - Peter K (720p, h264).mp4"

model = YOLO(MODEL_S)

CLASS_NAMES = [
    "dent",
    "scratch",
    "crack",
    "glass shatter",
    "lamp broken",
    "tire flat"
]

CONF_THRESHOLD = 0.55
MAX_ASPECT     = 1.4
MIN_BOX_AREA   = 0.01
MAX_BOX_AREA   = 0.60


def filter_boxes(results, frame_area, W, H):

    keep = []

    for i, box in enumerate(results.boxes):

        x1, y1, x2, y2 = box.xyxy[0].tolist()

        bw = x2 - x1
        bh = y2 - y1

        aspect = bh / (bw + 1e-6)
        area_pct = (bw * bh) / frame_area
        cx = (x1 + x2) / 2

        if aspect > MAX_ASPECT:
            continue

        if area_pct < MIN_BOX_AREA:
            continue

        if area_pct > MAX_BOX_AREA:
            continue

        if cx < W * 0.25:
            continue

        keep.append(i)

    return results.boxes[keep]


cap = cv2.VideoCapture(VIDEO)

W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

frame_area = W * H

cap.release()


results_gen = model.predict(
    source=VIDEO,
    conf=CONF_THRESHOLD,
    save=True,
    stream=True,
    name="car_damage_filtered",
    workers=0,
    vid_stride=10
)

for results in results_gen:

    filtered_boxes = filter_boxes(results, frame_area, W, H)

    results.boxes = filtered_boxes

print("✅ Done!")
print("📁 Saved → runs/detect/car_damage_filtered/")