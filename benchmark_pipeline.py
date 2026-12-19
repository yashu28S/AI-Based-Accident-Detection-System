"""
benchmark_pipeline.py

Benchmarks the accident detection pipeline across:
  - Different target FPS values (1, 2, 5, 10, 30)
  - Different input resolutions
  - Frame-read/resize time vs. YOLO inference time (separated)
  - A traditional OpenCV background-subtraction baseline for comparison

Outputs a results table (printed + saved as CSV) for your Stage 3
optimization report.

Usage:
    python benchmark_pipeline.py --video data/sample.mp4 --output data/benchmark_results.csv
"""

import os
import time
import argparse
import csv
import cv2
import numpy as np
from ultralytics import YOLO

VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

FPS_OPTIONS = [1, 2, 5, 10, 30]
RESOLUTIONS = [(320, 240), (480, 360), (640, 480)]


def get_frames_at_fps(video_path, target_fps):
    """Reads the video once and returns the subset of frames matching target_fps."""
    cap = cv2.VideoCapture(video_path)
    source_fps = cap.get(cv2.CAP_PROP_FPS) or 30
    frame_interval = max(1, round(source_fps / target_fps))

    frames = []
    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_count % frame_interval == 0:
            frames.append(frame)
        frame_count += 1
    cap.release()
    return frames, source_fps


def benchmark_yolo(model, frames, resolution):
    """Runs YOLO on each frame at given resolution, timing frame-prep and inference separately."""
    total_prep_time = 0.0
    total_infer_time = 0.0
    total_detections = 0

    for frame in frames:
        t0 = time.perf_counter()
        resized = cv2.resize(frame, resolution)
        t1 = time.perf_counter()

        results = model(resized, conf=0.4, verbose=False, imgsz=resolution[0])[0]
        t2 = time.perf_counter()

        detections = sum(1 for box in results.boxes if int(box.cls[0]) in VEHICLE_CLASSES)

        total_prep_time += (t1 - t0)
        total_infer_time += (t2 - t1)
        total_detections += detections

    n = max(1, len(frames))
    return {
        "avg_prep_ms": round((total_prep_time / n) * 1000, 2),
        "avg_infer_ms": round((total_infer_time / n) * 1000, 2),
        "avg_detections": round(total_detections / n, 2),
    }


def benchmark_mog2(frames, resolution):
    """Traditional OpenCV background subtraction baseline (no deep learning)."""
    subtractor = cv2.createBackgroundSubtractorMOG2(detectShadows=True)
    total_time = 0.0
    total_contours = 0

    for frame in frames:
        resized = cv2.resize(frame, resolution)
        t0 = time.perf_counter()
        mask = subtractor.apply(resized)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        significant = [c for c in contours if cv2.contourArea(c) > 500]
        t1 = time.perf_counter()

        total_time += (t1 - t0)
        total_contours += len(significant)

    n = max(1, len(frames))
    return {
        "avg_time_ms": round((total_time / n) * 1000, 2),
        "avg_blobs": round(total_contours / n, 2),
    }


def run_benchmark(video_path, output_csv):
    if not os.path.exists(video_path):
        print(f"Error: video not found at {video_path}")
        return

    print("Loading YOLOv8n model...")
    model = YOLO("yolov8n.pt")

    print("Warming up model...")
    dummy = np.zeros((480, 640, 3), dtype=np.uint8)
    model(dummy, verbose=False)

    rows = []

    for target_fps in FPS_OPTIONS:
        print(f"\n--- Target FPS: {target_fps} ---")
        frames, source_fps = get_frames_at_fps(video_path, target_fps)
        print(f"Extracted {len(frames)} frames (source video is {source_fps:.1f} FPS)")

        for resolution in RESOLUTIONS:
            print(f"  Resolution {resolution[0]}x{resolution[1]} ...")

            yolo_stats = benchmark_yolo(model, frames, resolution)
            mog2_stats = benchmark_mog2(frames, resolution)

            max_feasible_fps = round(
                1000 / (yolo_stats["avg_prep_ms"] + yolo_stats["avg_infer_ms"]), 2
            ) if (yolo_stats["avg_prep_ms"] + yolo_stats["avg_infer_ms"]) > 0 else 0

            row = {
                "target_fps": target_fps,
                "resolution": f"{resolution[0]}x{resolution[1]}",
                "num_frames": len(frames),
                "yolo_avg_frame_prep_ms": yolo_stats["avg_prep_ms"],
                "yolo_avg_inference_ms": yolo_stats["avg_infer_ms"],
                "yolo_avg_detections_per_frame": yolo_stats["avg_detections"],
                "yolo_max_feasible_fps": max_feasible_fps,
                "mog2_avg_time_ms": mog2_stats["avg_time_ms"],
                "mog2_avg_blobs_per_frame": mog2_stats["avg_blobs"],
            }
            rows.append(row)

            print(f"    YOLO: prep={yolo_stats['avg_prep_ms']}ms  infer={yolo_stats['avg_infer_ms']}ms  "
                  f"detections={yolo_stats['avg_detections']}  max_feasible_fps={max_feasible_fps}")
            print(f"    MOG2: time={mog2_stats['avg_time_ms']}ms  blobs={mog2_stats['avg_blobs']}")

    with open(output_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nBenchmark complete. Results saved to {output_csv}")
    print("\nKey takeaway to look for: compare 'yolo_max_feasible_fps' across resolutions.")
    print("This tells you the REAL ceiling your hardware can achieve for YOLO inference,")
    print("independent of your chosen target_fps for frame extraction.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark FPS/resolution/detector options")
    parser.add_argument("--video", type=str, default="data/sample.mp4", help="Path to input video")
    parser.add_argument("--output", type=str, default="data/benchmark_results.csv", help="CSV output path")
    args = parser.parse_args()

    run_benchmark(args.video, args.output)