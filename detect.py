"""
Object Detection with YOLOv8
-----------------------------
Supports:
  - Webcam (live)
  - Image files (.jpg, .png, etc.)
  - Video files (.mp4, .avi, etc.)

Requirements:
  pip install ultralytics opencv-python gradio

Usage:
  python detect.py              → launches the Gradio web UI
  python detect.py --webcam     → opens webcam directly (no UI)
"""

import cv2
import argparse
import gradio as gr
import numpy as np
from collections import Counter
from ultralytics import YOLO

# ─────────────────────────────────────────
# Load the pre-trained YOLOv8 model
# ─────────────────────────────────────────
model = YOLO("yolov8s.pt")  # Downloads automatically on first run (~6MB)


# ─────────────────────────────────────────
# CORE: Run detection on a single frame/image
# ─────────────────────────────────────────
def detect_objects(frame: np.ndarray, confidence: float = 0.5) -> np.ndarray:
    """Run YOLOv8 on a frame and return annotated image."""
    results = model(frame, conf=confidence)[0]
    return results.plot()  # draws boxes + labels on image


# ─────────────────────────────────────────
# Build detection summary text
# ─────────────────────────────────────────
def build_summary(results) -> str:
    """Turn YOLOv8 results into a readable markdown table."""
    detections = []
    for box in results.boxes:
        class_id   = int(box.cls[0])
        label      = model.names[class_id]      # e.g. "person", "sneaker"
        conf_score = float(box.conf[0]) * 100   # e.g. 87.3

        detections.append((label, conf_score))

    if not detections:
        return (
            "### ❌ No objects detected\n\n"
            "**Tips to fix this:**\n"
            "- Lower the **Confidence Threshold** to **0.25 – 0.40**\n"
            "- Make sure the object is one of YOLOv8's 80 classes (person, car, shoe, bottle, etc.)\n"
            "- Try a clearer or better-lit image"
        )

    lines = [
        f"### ✅ Found **{len(detections)}** object(s)\n",
        "| # | Object | Confidence |",
        "|---|--------|------------|",
    ]

    for i, (label, conf) in enumerate(detections, 1):
        filled = int(conf // 10)
        bar    = "█" * filled + "░" * (10 - filled)
        lines.append(f"| {i} | 🏷️ **{label}** | `{bar}` {conf:.1f}% |")

    # Summary count if duplicates
    counts = Counter(label for label, _ in detections)
    if len(counts) < len(detections):
        lines.append("\n**Object counts:**")
        for obj, cnt in counts.most_common():
            lines.append(f"- {obj}: {cnt}×")

    return "\n".join(lines)


# ─────────────────────────────────────────
# MODE 1: Webcam (direct OpenCV window)
# ─────────────────────────────────────────
def run_webcam(confidence: float = 0.5):
    """Open webcam and run real-time object detection."""
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("❌ Could not open webcam.")
        return

    print("📷 Webcam started. Press 'Q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        output = detect_objects(frame, confidence)
        cv2.imshow("YOLOv8 Object Detection | Press Q to quit", output)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("✅ Webcam closed.")


# ─────────────────────────────────────────
# MODE 2: Gradio Web UI
# ─────────────────────────────────────────

def gradio_detect_image(image: np.ndarray, confidence: float):
    """
    Gradio handler for image input.
    Returns: (annotated_image, detection_summary_markdown)
    """
    if image is None:
        return None, "⚠️ Please upload an image first."

    results = model(image, conf=confidence)[0]
    annotated = results.plot()       # image with boxes drawn
    summary   = build_summary(results)

    return annotated, summary


def gradio_detect_video(video_path: str, confidence: float):
    """
    Gradio handler for video input.
    Processes each frame and saves output as a new video.
    Returns: (output_video_path, summary_markdown)
    """
    if video_path is None:
        return None, "⚠️ Please upload a video first."

    cap    = cv2.VideoCapture(video_path)
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps    = cap.get(cv2.CAP_PROP_FPS) or 30

    import os
    # Use correct Windows temp dir (C:\Users\<name>\AppData\Local\Temp)
    temp_dir = os.environ.get("TEMP") or os.environ.get("TMP") or os.getcwd()
    output_path = os.path.join(temp_dir, "detected_output.mp4")

    writer = cv2.VideoWriter(
        output_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    all_labels = []
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results      = model(frame, conf=confidence)[0]
        output_frame = results.plot()
        writer.write(output_frame)

        # Collect labels across all frames for summary
        for box in results.boxes:
            all_labels.append(model.names[int(box.cls[0])])

        frame_count += 1
        if frame_count % 30 == 0:
            print(f"  Processed {frame_count} frames...")

    cap.release()
    writer.release()

    # Build video summary
    if not all_labels:
        summary = "### ❌ No objects detected in video.\n\nTry lowering the confidence threshold."
    else:
        counts = Counter(all_labels)
        lines  = [
            f"### ✅ Video processed — {frame_count} frames\n",
            f"**Total detections across all frames: {len(all_labels)}**\n",
            "| Object | Detections |",
            "|--------|------------|",
        ]
        for obj, cnt in counts.most_common():
            lines.append(f"| 🏷️ **{obj}** | {cnt} times |")

        summary = "\n".join(lines)

    print(f"✅ Done! {frame_count} frames processed.")
    return output_path, summary


def launch_ui():
    """Launch the Gradio web interface."""

    with gr.Blocks(title="YOLOv8 Object Detection") as demo:

        gr.Markdown("# 🎯 Object Detection — YOLOv8")
        gr.Markdown("Detect objects in **images**, **videos**, or your **webcam feed**.")

        confidence_slider = gr.Slider(
            minimum=0.1, maximum=1.0, value=0.35, step=0.05,
            label="🎚️ Confidence Threshold",
            info="Recommended: 0.25–0.50  |  Lower = detects more  |  Higher = fewer false positives"
        )

        # ── Image Tab ──────────────────────────────────────────────────
        with gr.Tab("🖼️ Image Detection"):
            with gr.Row():
                img_input  = gr.Image(label="Upload Image or Use Webcam", sources=["upload", "webcam"])
                img_output = gr.Image(label="Detection Result")

            img_btn     = gr.Button("🔍 Detect Objects", variant="primary", size="lg")
            img_summary = gr.Markdown(label="Detection Summary")

            img_btn.click(
                fn=gradio_detect_image,
                inputs=[img_input, confidence_slider],
                outputs=[img_output, img_summary]
            )

        # ── Video Tab ──────────────────────────────────────────────────
        with gr.Tab("🎥 Video Detection"):
            with gr.Row():
                vid_input  = gr.Video(label="Upload Video (.mp4, .avi, ...)")
                vid_output = gr.Video(label="Detection Result")

            vid_btn     = gr.Button("🔍 Process Video", variant="primary", size="lg")
            vid_summary = gr.Markdown(label="Detection Summary")

            vid_btn.click(
                fn=gradio_detect_video,
                inputs=[vid_input, confidence_slider],
                outputs=[vid_output, vid_summary]
            )

        gr.Markdown(
            """
            ---
            **Model:** YOLOv8n — pre-trained on COCO (80 object classes)  
            **Detects:** person, car, dog, cat, chair, bottle, phone, sneaker, and 72 more.
            """
        )

    demo.launch(theme=gr.themes.Soft())


# ─────────────────────────────────────────
# Entry Point
# ─────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="YOLOv8 Object Detection")
    parser.add_argument("--webcam", action="store_true",
                        help="Run direct webcam detection (OpenCV window)")
    parser.add_argument("--conf", type=float, default=0.5,
                        help="Confidence threshold (default: 0.5)")
    args = parser.parse_args()

    if args.webcam:
        run_webcam(confidence=args.conf)
    else:
        print("🚀 Launching Gradio UI...")
        launch_ui()