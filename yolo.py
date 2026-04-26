import argparse
import time

import cv2
from ultralytics import YOLO


# Only detect these classes.
ANIMAL_CLASSES = {"bird", "cat", "dog"}

# OpenCV uses BGR color format.
CLASS_COLORS = {
    "dog": (0, 255, 0),
    "cat": (255, 0, 0),
    "bird": (0, 255, 255),
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Read from Mac camera, detect animals with YOLO, and save annotated MP4."
    )
    parser.add_argument(
        "--model",
        default="yolo11n.pt",
        help="YOLO model path or model name (default: yolo11n.pt)",
    )
    parser.add_argument(
        "--output",
        default="annotated_output.mp4",
        help="Output MP4 path (default: annotated_output.mp4)",
    )
    parser.add_argument(
        "--camera-index",
        type=int,
        default=0,
        help="Mac camera index (default: 0)",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=1280,
        help="Capture width (default: 1280)",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=720,
        help="Capture height (default: 720)",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=30.0,
        help="Output FPS fallback if camera FPS is unavailable (default: 30)",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.35,
        help="Confidence threshold (default: 0.35)",
    )
    return parser.parse_args()


def open_mac_camera(camera_index, width, height):
    # AVFoundation is the native camera backend on macOS.
    cap = cv2.VideoCapture(camera_index, cv2.CAP_AVFOUNDATION)
    if not cap.isOpened():
        # Fallback in case AVFoundation backend is unavailable in this OpenCV build.
        cap = cv2.VideoCapture(camera_index)

    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {camera_index}.")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


def get_output_writer(output_path, frame_width, frame_height, fps):
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open output file: {output_path}")
    return writer


def annotate_animals(frame, result):
    annotated = frame.copy()
    boxes = result.boxes
    counts = {"dog": 0, "cat": 0, "bird": 0}

    if boxes is None or len(boxes) == 0:
        return annotated, counts

    names = result.names

    for box in boxes:
        class_id = int(box.cls.item())
        class_name = names.get(class_id, str(class_id)).lower()
        if class_name not in ANIMAL_CLASSES:
            continue

        counts[class_name] += 1

        conf = float(box.conf.item())
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

        color = CLASS_COLORS.get(class_name, (200, 200, 200))
        label = f"{class_name} {conf:.2f}"

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            annotated,
            label,
            (x1, max(25, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2,
            cv2.LINE_AA,
        )

    return annotated, counts


def build_terminal_message(counts):
    timestamp = time.strftime("%H:%M:%S")
    parts = []

    if counts["dog"]:
        suffix = "dog" if counts["dog"] == 1 else "dogs"
        parts.append(f"{counts['dog']} {suffix}")

    if counts["cat"]:
        suffix = "cat" if counts["cat"] == 1 else "cats"
        parts.append(f"{counts['cat']} {suffix}")

    if counts["bird"]:
        suffix = "bird" if counts["bird"] == 1 else "birds"
        parts.append(f"{counts['bird']} {suffix}")

    if not parts:
        return f"no animals found at {timestamp}"

    return f"{', '.join(parts)} found at {timestamp}"


def main():
    args = parse_args()

    model = YOLO(args.model)
    cap = open_mac_camera(args.camera_index, args.width, args.height)

    camera_fps = cap.get(cv2.CAP_PROP_FPS)
    output_fps = camera_fps if camera_fps and camera_fps > 0 else args.fps

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = get_output_writer(args.output, frame_width, frame_height, output_fps)

    print("Running animal detection from Mac camera.")
    print(f"Model: {args.model}")
    print(f"Output file: {args.output}")
    print("Press Ctrl+C to stop recording.")

    frame_count = 0
    start_time = time.time()
    last_log_time = 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Camera read failed; stopping.")
                break

            results = model.predict(frame, conf=args.conf, verbose=False)
            annotated, counts = annotate_animals(frame, results[0])
            writer.write(annotated)

            now = time.time()
            if now - last_log_time >= 1.0:
                print(build_terminal_message(counts))
                last_log_time = now

            frame_count += 1
    except KeyboardInterrupt:
        print("Stopping by user request.")
    finally:
        cap.release()
        writer.release()

    elapsed = max(1e-6, time.time() - start_time)
    print(f"Saved {frame_count} frames to {args.output} ({frame_count / elapsed:.2f} FPS avg).")


if __name__ == "__main__":
    main()
