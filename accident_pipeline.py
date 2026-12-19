"""
accident_pipeline.py

Complete Stage 2 working pipeline for the
Vision-Based Accident Detection on Highways project.

Pipeline:
    Video -> Frame Extraction (target FPS) -> Vehicle Detection (YOLOv8n)
    -> Motion Tracking -> Rule-Based Accident Classification -> Report

Usage:
    python accident_pipeline.py --video data/sample.mp4 --output data/pipeline_output
"""

import os
import argparse
import math
import json
import cv2
from ultralytics import YOLO

VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

MAX_MATCH_DISTANCE = 80
ANOMALY_SPEED_RATIO = 2.5
MIN_HISTORY_FOR_ANOMALY = 3
OVERLAP_IOU_THRESHOLD = 0.15  # boxes overlapping more than this = possible collision


def centroid(box):
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2, (y1 + y2) / 2)


def distance(p1, p2):
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def iou(box_a, box_b):
    xa1, ya1, xa2, ya2 = box_a
    xb1, yb1, xb2, yb2 = box_b

    inter_x1, inter_y1 = max(xa1, xb1), max(ya1, yb1)
    inter_x2, inter_y2 = min(xa2, xb2), min(ya2, yb2)
    inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)

    area_a = (xa2 - xa1) * (ya2 - ya1)
    area_b = (xb2 - xb1) * (yb2 - yb1)
    union = area_a + area_b - inter_area
    return inter_area / union if union > 0 else 0


def extract_frames(video_path, frames_dir, target_fps):
    os.makedirs(frames_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    source_fps = cap.get(cv2.CAP_PROP_FPS) or 30
    frame_interval = max(1, round(source_fps / target_fps))

    print(f"Source FPS: {source_fps:.2f} | Target FPS: {target_fps} | Saving every {frame_interval} frame(s)")

    frame_count, saved_count = 0, 0
    timestamps = {}  # filename -> timestamp in seconds

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_count % frame_interval == 0:
            filename = f"frame_{saved_count:05d}.jpg"
            cv2.imwrite(os.path.join(frames_dir, filename), frame)
            timestamps[filename] = round(frame_count / source_fps, 2)
            saved_count += 1
        frame_count += 1

    cap.release()
    print(f"Extracted {saved_count} frames from {frame_count} total frames.")
    return timestamps


def run_pipeline(video_path, output_dir, target_fps=5, confidence=0.4):
    if not os.path.exists(video_path):
        print(f"Error: video not found at {video_path}")
        return

    frames_dir = os.path.join(output_dir, "frames")
    annotated_dir = os.path.join(output_dir, "annotated")
    os.makedirs(annotated_dir, exist_ok=True)

    print("\n=== Step 1: Frame Extraction ===")
    timestamps = extract_frames(video_path, frames_dir, target_fps)

    print("\n=== Step 2 & 3: Detection + Motion Tracking ===")
    model = YOLO("yolov8n.pt")

    frame_files = sorted(f for f in os.listdir(frames_dir) if f.endswith(".jpg"))
    tracks = {}
    next_track_id = 0
    events = []

    for filename in frame_files:
        frame = cv2.imread(os.path.join(frames_dir, filename))
        results = model(frame, conf=confidence, verbose=False)[0]

        detections = [tuple(map(int, box.xyxy[0])) for box in results.boxes
                      if int(box.cls[0]) in VEHICLE_CLASSES]
        current_centroids = [centroid(d) for d in detections]

        matched_ids = set()
        assignments = {}
        for det_idx, c in enumerate(current_centroids):
            best_id, best_dist = None, MAX_MATCH_DISTANCE
            for track_id, track in tracks.items():
                if track_id in matched_ids:
                    continue
                d = distance(c, track["centroid"])
                if d < best_dist:
                    best_dist, best_id = d, track_id
            if best_id is not None:
                assignments[det_idx] = best_id
                matched_ids.add(best_id)
            else:
                tracks[next_track_id] = {"centroid": c, "history": []}
                assignments[det_idx] = next_track_id
                next_track_id += 1

        frame_flag = False
        frame_confidence = 0.0
        frame_reasons = []

        # Motion anomaly check
        for det_idx, c in enumerate(current_centroids):
            track_id = assignments[det_idx]
            track = tracks[track_id]
            displacement = distance(c, track["centroid"])
            history = track["history"]

            if len(history) >= MIN_HISTORY_FOR_ANOMALY:
                avg_recent = sum(history[-MIN_HISTORY_FOR_ANOMALY:]) / MIN_HISTORY_FOR_ANOMALY
                if avg_recent > 0 and displacement > avg_recent * ANOMALY_SPEED_RATIO:
                    frame_flag = True
                    frame_reasons.append(f"track {track_id} sudden motion change")
                    frame_confidence = max(frame_confidence, min(0.9, displacement / (avg_recent * ANOMALY_SPEED_RATIO) * 0.5))

            history.append(displacement)
            track["centroid"] = c

        # Overlap/collision check between all detected boxes this frame
        for i in range(len(detections)):
            for j in range(i + 1, len(detections)):
                overlap = iou(detections[i], detections[j])
                if overlap > OVERLAP_IOU_THRESHOLD:
                    frame_flag = True
                    frame_reasons.append(f"vehicle overlap (IoU={overlap:.2f})")
                    frame_confidence = max(frame_confidence, min(0.95, 0.5 + overlap))

        # Annotate frame
        for idx, box in enumerate(detections):
            color = (0, 0, 255) if frame_flag else (0, 255, 0)
            cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]), color, 2)
        if frame_flag:
            cv2.putText(frame, f"ACCIDENT SUSPECTED ({frame_confidence:.2f})", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        cv2.imwrite(os.path.join(annotated_dir, filename), frame)

        if frame_flag:
            events.append({
                "frame": filename,
                "timestamp_sec": timestamps.get(filename, None),
                "confidence": round(frame_confidence, 2),
                "reasons": frame_reasons,
            })

    print("\n=== Step 4: Classification Report ===")
    report = {
        "video": video_path,
        "total_frames_analyzed": len(frame_files),
        "unique_vehicles_tracked": next_track_id,
        "accident_events_flagged": len(events),
        "events": events,
    }

    report_path = os.path.join(output_dir, "report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    print(f"Analyzed {len(frame_files)} frames, tracked {next_track_id} unique vehicles.")
    if events:
        print(f"\n{len(events)} potential accident event(s) flagged:")
        for e in events:
            print(f"  t={e['timestamp_sec']}s | {e['frame']} | confidence={e['confidence']} | {', '.join(e['reasons'])}")
    else:
        print("\nNo accident events flagged.")
    print(f"\nFull report saved to {report_path}")
    print(f"Annotated frames saved to {annotated_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the full accident detection pipeline on a video")
    parser.add_argument("--video", type=str, default="data/sample.mp4", help="Path to input video")
    parser.add_argument("--output", type=str, default="data/pipeline_output", help="Output directory")
    parser.add_argument("--fps", type=int, default=5, help="Target extraction FPS")
    parser.add_argument("--conf", type=float, default=0.4, help="Detection confidence threshold")
    args = parser.parse_args()

    run_pipeline(args.video, args.output, args.fps, args.conf)
