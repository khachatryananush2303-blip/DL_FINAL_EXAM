import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

from ultralytics import YOLO

YAML_PATH = r'C:\Users\LENOVO\Desktop\CarDD_YOLO\cardd.yaml'

model = YOLO('yolov8s.pt')

results = model.train(
    data=YAML_PATH,
    epochs=30,
    imgsz=640,
    batch=8,
    name='cardd_yolov8s',
    device=0,
    patience=10,
    save=True,
    plots=True,
    amp=False,
    workers=0,
    cls=1.0
)

print("✅ YOLOv8s Training complete!")