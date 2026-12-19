"""
extract_frames.py

Extracts frames from a video at a target FPS for the
Vision-Based Accident Detection on Highways project.

Usage:
    python extract_frames.py --video data/sample.mp4 --output data/frames --fps 5
"""

import cv2
import os
import argparse


def extract_frames(video_path, output_dir, target_fps=5):
    if not os.path.exists(video_path):
        print(f"Error: video file not found at {video_path}")
        return

    os.makedirs(output_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: could not open video {video_path}")
        return

    source_fps = cap.get(cv2.CAP_PROP_FPS)
    if source_fps == 0:
        print("Warning: could not read source FPS, assuming 30")
        source_fps = 30

    # How many source frames to skip to hit the target FPS
    frame_interval = max(1, round(source_fps / target_fps))

    print(f"Source video FPS: {source_fps:.2f}")
    print(f"Target extraction FPS: {target_fps}")
    print(f"Saving every {frame_interval} frame(s)")

    frame_count = 0
    saved_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_count % frame_interval == 0:
            filename = os.path.join(output_dir, f"frame_{saved_count:05d}.jpg")
            cv2.imwrite(filename, frame)
            saved_count += 1

        frame_count += 1

    cap.release()
    print(f"Done. Read {frame_count} frames, saved {saved_count} frames to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract frames from a video at a target FPS")
    parser.add_argument("--video", type=str, default="data/sample.mp4", help="Path to input video")
    parser.add_argument("--output", type=str, default="data/frames", help="Directory to save extracted frames")
    parser.add_argument("--fps", type=int, default=5, help="Target extraction frame rate")
    args = parser.parse_args()

    extract_frames(args.video, args.output, args.fps)
