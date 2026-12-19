"""
detect_vehicles.py

Runs YOLOv8n (pretrained on COCO) on extracted frames to detect
vehicles (car, truck, bus, motorcycle) for the
Vision-Based Accident Detection on Highways project.

Usage:
    python detect_vehicles.py --frames data/frames --output data/detections
"""

import os
import argparse
import cv2
from ultralytics import YOLO

# COCO class IDs relevant to vehicles on a highway
VEHICLE_CLASSES = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}


def detect_vehicles(frames_dir, output_dir, confidence=0.4):
    if not os.path.exists(frames_dir):
        print(f"Error: frames folder not found at {frames_dir}")
        return

    os.makedirs(output_dir, exist_ok=True)

    # Loads yolov8n.pt automatically on first run (downloads ~6MB weights)
    print("Loading YOLOv8n model...")
    model = YOLO("yolov8n.pt")

    frame_files = sorted(
        f for f in os.listdir(frames_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))
    )

    if not frame_files:
        print(f"No image frames found in {frames_dir}")
        return

    print(f"Found {len(frame_files)} frames. Running detection...")

    total_vehicle_count = 0

    for filename in frame_files:
        frame_path = os.path.join(frames_dir, filename)
        frame = cv2.imread(frame_path)

        results = model(frame, conf=confidence, verbose=False)[0]

        vehicle_count = 0
        for box in results.boxes:
            class_id = int(box.cls[0])
            if class_id in VEHICLE_CLASSES:
                vehicle_count += 1
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                label = f"{VEHICLE_CLASSES[class_id]} {float(box.conf[0]):.2f}"
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, label, (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (0, 255, 0), 2)

        total_vehicle_count += vehicle_count
        out_path = os.path.join(output_dir, filename)
        cv2.imwrite(out_path, frame)
        print(f"{filename}: {vehicle_count} vehicle(s) detected")

    print(f"\nDone. Processed {len(frame_files)} frames, "
          f"{total_vehicle_count} total vehicle detections. "
          f"Annotated frames saved to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Detect vehicles in extracted frames using YOLOv8n")
    parser.add_argument("--frames", type=str, default="data/frames", help="Folder of input frames")
    parser.add_argument("--output", type=str, default="data/detections", help="Folder to save annotated frames")
    parser.add_argument("--conf", type=float, default=0.4, help="Detection confidence threshold")
    args = parser.parse_args()

    detect_vehicles(args.frames, args.output, args.conf)
