import os

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

from ultralytics import YOLO

if __name__ == '__main__':
    YAML_PATH = r'C:\Users\LENOVO\Desktop\CarDD_YOLO\cardd.yaml'
    MODEL_N = r'C:\Users\LENOVO\Desktop\DL FINAL EXAM\runs\detect\cardd_yolov8n-5\weights\best.pt'
    MODEL_S = r'C:\Users\LENOVO\Desktop\DL FINAL EXAM\runs\detect\cardd_yolov8s\weights\best.pt'

    print("Evaluating YOLOv8n...")
    model_n = YOLO(MODEL_N)
    metrics_n = model_n.val(data=YAML_PATH, split='test', workers=0)

    print("\nEvaluating YOLOv8s...")
    model_s = YOLO(MODEL_S)
    metrics_s = model_s.val(data=YAML_PATH, split='test', workers=0)

    print("\n=== FINAL RESULTS ===")
    print(
        f"YOLOv8n — mAP50: {metrics_n.box.map50:.3f}, P: {metrics_n.box.mp:.3f}, R: {metrics_n.box.mr:.3f}, mAP50-95: {metrics_n.box.map:.3f}")
    print(
        f"YOLOv8s — mAP50: {metrics_s.box.map50:.3f}, P: {metrics_s.box.mp:.3f}, R: {metrics_s.box.mr:.3f}, mAP50-95: {metrics_s.box.map:.3f}")

    # Per class
    print("\nYOLOv8n per-class mAP50:", metrics_n.box.maps)
    print("YOLOv8s per-class mAP50:", metrics_s.box.maps)