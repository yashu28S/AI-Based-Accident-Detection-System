"""
track_motion.py

Tracks detected vehicles across consecutive frames using a simple
centroid tracker, then flags sudden changes in speed/direction that
may indicate a collision, for the
Vision-Based Accident Detection on Highways project.

Requires: run detect_vehicles.py logic internally (re-runs YOLO) so it
has bounding boxes to track between frames.

Usage:
    python track_motion.py --frames data/frames --output data/tracked
"""

import os
import argparse
import math
import cv2
from ultralytics import YOLO

VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

# How far (in pixels) a centroid can move between frames and still be
# considered the "same" vehicle. Tune this based on your frame size/fps.
MAX_MATCH_DISTANCE = 80

# If a vehicle's frame-to-frame displacement changes by more than this
# factor compared to its recent average, flag it as anomalous.
ANOMALY_SPEED_RATIO = 2.5
MIN_HISTORY_FOR_ANOMALY = 3


def centroid(box):
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2, (y1 + y2) / 2)


def distance(p1, p2):
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def track_motion(frames_dir, output_dir, confidence=0.4):
    if not os.path.exists(frames_dir):
        print(f"Error: frames folder not found at {frames_dir}")
        return

    os.makedirs(output_dir, exist_ok=True)

    print("Loading YOLOv8n model...")
    model = YOLO("yolov8n.pt")

    frame_files = sorted(
        f for f in os.listdir(frames_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))
    )
    if not frame_files:
        print(f"No image frames found in {frames_dir}")
        return

    print(f"Found {len(frame_files)} frames. Tracking vehicle motion...")

    # tracks: track_id -> {"centroid": (x,y), "history": [displacement,...]}
    tracks = {}
    next_track_id = 0
    anomaly_log = []

    for frame_idx, filename in enumerate(frame_files):
        frame_path = os.path.join(frames_dir, filename)
        frame = cv2.imread(frame_path)

        results = model(frame, conf=confidence, verbose=False)[0]

        detections = []
        for box in results.boxes:
            class_id = int(box.cls[0])
            if class_id in VEHICLE_CLASSES:
                xyxy = tuple(map(int, box.xyxy[0]))
                detections.append(xyxy)

        current_centroids = [centroid(d) for d in detections]
        matched_track_ids = set()
        assignments = {}  # detection index -> track_id

        # Match each detection to the closest existing track
        for det_idx, c in enumerate(current_centroids):
            best_track_id = None
            best_dist = MAX_MATCH_DISTANCE
            for track_id, track in tracks.items():
                if track_id in matched_track_ids:
                    continue
                d = distance(c, track["centroid"])
                if d < best_dist:
                    best_dist = d
                    best_track_id = track_id

            if best_track_id is not None:
                assignments[det_idx] = best_track_id
                matched_track_ids.add(best_track_id)
            else:
                # New vehicle enters tracking
                tracks[next_track_id] = {"centroid": c, "history": []}
                assignments[det_idx] = next_track_id
                next_track_id += 1

        # Update tracks with new positions, compute displacement, check anomalies
        for det_idx, c in enumerate(current_centroids):
            track_id = assignments[det_idx]
            track = tracks[track_id]
            prev_centroid = track["centroid"]
            displacement = distance(c, prev_centroid)

            history = track["history"]
            if len(history) >= MIN_HISTORY_FOR_ANOMALY:
                avg_recent = sum(history[-MIN_HISTORY_FOR_ANOMALY:]) / MIN_HISTORY_FOR_ANOMALY
                if avg_recent > 0 and displacement > avg_recent * ANOMALY_SPEED_RATIO:
                    anomaly_log.append({
                        "frame": filename,
                        "track_id": track_id,
                        "displacement": round(displacement, 1),
                        "avg_recent": round(avg_recent, 1),
                    })
                    box = detections[det_idx]
                    cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]), (0, 0, 255), 3)
                    cv2.putText(frame, "ANOMALY", (box[0], box[1] - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                else:
                    box = detections[det_idx]
                    cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]), (0, 255, 0), 2)
            else:
                box = detections[det_idx]
                cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]), (0, 255, 0), 2)

            history.append(displacement)
            track["centroid"] = c

        out_path = os.path.join(output_dir, filename)
        cv2.imwrite(out_path, frame)

    print(f"\nDone. Tracked {next_track_id} unique vehicle(s) across {len(frame_files)} frames.")
    if anomaly_log:
        print(f"\n{len(anomaly_log)} potential anomaly event(s) detected:")
        for a in anomaly_log:
            print(f"  {a['frame']} | track {a['track_id']} | "
                  f"jump: {a['displacement']}px (recent avg: {a['avg_recent']}px)")
    else:
        print("\nNo anomalies detected (expected for normal traffic footage).")
    print(f"\nAnnotated frames saved to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Track vehicle motion across frames and flag anomalies")
    parser.add_argument("--frames", type=str, default="data/frames", help="Folder of input frames")
    parser.add_argument("--output", type=str, default="data/tracked", help="Folder to save annotated frames")
    parser.add_argument("--conf", type=float, default=0.4, help="Detection confidence threshold")
    args = parser.parse_args()

    track_motion(args.frames, args.output, args.conf)
