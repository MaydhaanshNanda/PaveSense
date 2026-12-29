"""RoadML Gradio Web Demo for Hugging Face Spaces (Free CPU Tier).

Detects 4 road damage classes on Indian roads using YOLO26 nano:
  0: D00: Longitudinal
  1: D10: Transverse (rare in India — only 68 instances)
  2: D20: Alligator
  3: D40: Pothole
"""

import tempfile
import time
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
from PIL import Image
from ultralytics import YOLO

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BEST_WEIGHTS = Path("models/roadml_best.pt")
FALLBACK_WEIGHTS = Path("yolo26n.pt")
SAMPLES_DIR = Path("assets/samples")

# Human-readable labels and BGR colors for OpenCV drawing
CLASS_LABELS = {
    0: "D00: Longitudinal",
    1: "D10: Transverse",
    2: "D20: Alligator",
    3: "D40: Pothole",
}
CLASS_COLORS_BGR = {
    0: (255, 140, 0),    # blue-orange-ish -> crisp amber in RGB? Wait: BGR! Let's use clear BGR:
    1: (0, 200, 255),    # yellow-gold (D10)
    2: (255, 100, 0),    # blue (D20)
    3: (0, 60, 255),     # red-orange (D40 pothole)
}

# CPU-safe video guardrails
MAX_VIDEO_SECONDS = 8.0
TARGET_VIDEO_FPS = 5.0
MAX_FRAME_SIDE = 640

# ---------------------------------------------------------------------------
# Model loading (with clear fallback warning)
# ---------------------------------------------------------------------------
USING_FALLBACK = not BEST_WEIGHTS.exists()
MODEL_PATH = FALLBACK_WEIGHTS if USING_FALLBACK else BEST_WEIGHTS
MODEL = YOLO(str(MODEL_PATH))


def _label_and_color(class_id: int) -> tuple[str, tuple[int, int, int]]:
    """Return display label and BGR color for a predicted class ID."""
    if not USING_FALLBACK and class_id in CLASS_LABELS:
        return CLASS_LABELS[class_id], CLASS_COLORS_BGR[class_id]
    # When running fallback base COCO weights, show the model's own class name
    name = MODEL.names.get(class_id, f"Class {class_id}")
    return str(name), (0, 180, 255)


def _draw_boxes(frame_bgr: np.ndarray, boxes) -> tuple[np.ndarray, dict[str, dict]]:
    """Draw color-coded bounding boxes on a BGR frame and collect stats."""
    annotated = frame_bgr.copy()
    stats: dict[str, dict] = {}

    if boxes is None or len(boxes) == 0:
        return annotated, stats

    for box in boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

        label, color = _label_and_color(cls_id)

        # Update summary stats
        if label not in stats:
            stats[label] = {"count": 0, "max_conf": 0.0}
        stats[label]["count"] += 1
        stats[label]["max_conf"] = max(stats[label]["max_conf"], conf)

        # Draw box and label tag
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        text = f"{label} {conf:.2f}"
        (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        top = max(y1, th + baseline + 4)
        cv2.rectangle(annotated, (x1, top - th - baseline - 4), (x1 + tw + 4, top), color, -1)
        cv2.putText(
            annotated,
            text,
            (x1 + 2, top - baseline - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )

    return annotated, stats


def _stats_to_rows(stats: dict[str, dict]) -> list[list]:
    """Convert stats dict into rows for a Gradio Dataframe."""
    if not stats:
        return [["No detections", 0, "0.00"]]
    rows = []
    for label, info in sorted(stats.items()):
        rows.append([label, info["count"], f"{info['max_conf']:.2f}"])
    return rows


def _resize_max_side(frame_bgr: np.ndarray, max_side: int = MAX_FRAME_SIDE) -> np.ndarray:
    """Resize a frame so its longest side is at most `max_side` pixels."""
    h, w = frame_bgr.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return frame_bgr
    scale = max_side / longest
    new_w = max(2, int(round(w * scale / 2) * 2))  # keep even for H.264
    new_h = max(2, int(round(h * scale / 2) * 2))
    return cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------------------
# Tab 1: Image detection
# ---------------------------------------------------------------------------
def predict_image(image: Image.Image | None, conf_threshold: float):
    """Run YOLO inference on a single road image."""
    if image is None:
        return None, [], "Upload an image or click a sample below."

    img_rgb = np.array(image.convert("RGB"))
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

    t0 = time.perf_counter()
    results = MODEL.predict(source=img_bgr, imgsz=640, conf=conf_threshold, verbose=False)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    annotated_bgr, stats = _draw_boxes(img_bgr, results[0].boxes)
    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

    return Image.fromarray(annotated_rgb), _stats_to_rows(stats), f"{elapsed_ms:.1f} ms"


# ---------------------------------------------------------------------------
# Tab 2: Short video detection (CPU-safe)
# ---------------------------------------------------------------------------
def _open_video_writer(out_path: str, fps: float, width: int, height: int):
    """Try H.264 ('avc1') first for browser playback, then fall back to 'mp4v'."""
    for codec in ("avc1", "H264", "mp4v"):
        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(out_path, fourcc, fps, (width, height))
        if writer.isOpened():
            return writer
    raise RuntimeError("Could not open an MP4 VideoWriter with avc1, H264, or mp4v.")


def predict_video(video_path: str | None, conf_threshold: float):
    """Run CPU-safe YOLO inference on the first 8 seconds of a video at 5 FPS."""
    if not video_path:
        return None, []

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise gr.Error("Could not open the uploaded video file.")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frame_step = max(1, int(round(src_fps / TARGET_VIDEO_FPS)))
    max_source_frames = int(src_fps * MAX_VIDEO_SECONDS)

    tmp_file = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    out_path = tmp_file.name
    tmp_file.close()

    writer = None
    total_stats: dict[str, dict] = {}
    frame_idx = 0
    processed_count = 0

    try:
        while frame_idx < max_source_frames:
            ok, frame_bgr = cap.read()
            if not ok:
                break

            if frame_idx % frame_step == 0:
                resized = _resize_max_side(frame_bgr, MAX_FRAME_SIDE)
                # Ensure even dimensions for H.264 compatibility
                h, w = resized.shape[:2]
                even_w, even_h = w - (w % 2), h - (h % 2)
                if even_w != w or even_h != h:
                    resized = resized[:even_h, :even_w]

                results = MODEL.predict(source=resized, imgsz=640, conf=conf_threshold, verbose=False)
                annotated, frame_stats = _draw_boxes(resized, results[0].boxes)

                if writer is None:
                    ah, aw = annotated.shape[:2]
                    writer = _open_video_writer(out_path, TARGET_VIDEO_FPS, aw, ah)
                writer.write(annotated)

                for label, info in frame_stats.items():
                    if label not in total_stats:
                        total_stats[label] = {"count": 0, "max_conf": 0.0}
                    total_stats[label]["count"] += info["count"]
                    total_stats[label]["max_conf"] = max(
                        total_stats[label]["max_conf"], info["max_conf"]
                    )
                processed_count += 1

            frame_idx += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    if processed_count == 0:
        return None, [["No frames processed", 0, "0.00"]]

    return out_path, _stats_to_rows(total_stats)


# ---------------------------------------------------------------------------
# Gradio UI
# ---------------------------------------------------------------------------
def build_demo() -> gr.Blocks:
    sample_images = sorted(str(p) for p in SAMPLES_DIR.glob("*.jpg"))

    with gr.Blocks(title="RoadML — Indian Road Damage Detector") as demo:
        gr.Markdown("# RoadML — Indian Road Damage Detector")
        gr.Markdown(
            "Transfer learning from **Japan -> India** on RDD2022 using **YOLO26 nano (`imgsz=640`)**."
        )

        if USING_FALLBACK:
            gr.Markdown(
                '<div style="background:#fee2e2;border:1px solid #ef4444;color:#991b1b;'
                'padding:12px 16px;border-radius:8px;font-weight:600;">'
                "Demo running fallback base weights — copy trained weights to "
                "<code>models/roadml_best.pt</code> before deployment."
                "</div>"
            )

        with gr.Tabs():
            # Tab 1: Image Detection
            with gr.Tab("Image Detection"):
                with gr.Row():
                    with gr.Column():
                        img_input = gr.Image(type="pil", label="Upload Road Photo")
                        img_conf = gr.Slider(
                            minimum=0.10,
                            maximum=0.80,
                            value=0.25,
                            step=0.05,
                            label="Confidence Threshold",
                        )
                        img_btn = gr.Button("Detect Road Damage", variant="primary")
                    with gr.Column():
                        img_output = gr.Image(type="pil", label="Annotated Image")
                        img_time = gr.Textbox(label="Inference Time", interactive=False)
                        img_table = gr.Dataframe(
                            headers=["Class", "Count", "Max Confidence"],
                            interactive=False,
                            label="Detection Summary",
                        )

                if sample_images:
                    gr.Examples(
                        examples=[[p, 0.25] for p in sample_images],
                        inputs=[img_input, img_conf],
                        label="Sample Indian Road Images (click to load)",
                    )

                img_btn.click(
                    fn=predict_image,
                    inputs=[img_input, img_conf],
                    outputs=[img_output, img_table, img_time],
                )

            # Tab 2: Short Video Detection
            with gr.Tab("Short Video Detection"):
                gr.Markdown(
                    "CPU-safe limits: processes up to the first **8 seconds**, "
                    "resizes frames to **640px max side**, and samples at **5 FPS**."
                )
                with gr.Row():
                    with gr.Column():
                        vid_input = gr.Video(label="Upload Short Road Video")
                        vid_conf = gr.Slider(
                            minimum=0.10,
                            maximum=0.80,
                            value=0.25,
                            step=0.05,
                            label="Confidence Threshold",
                        )
                        vid_btn = gr.Button("Detect in Video", variant="primary")
                    with gr.Column():
                        vid_output = gr.Video(label="Annotated Video")
                        vid_table = gr.Dataframe(
                            headers=["Class", "Total Count", "Max Confidence"],
                            interactive=False,
                            label="Detection Summary (Across Processed Frames)",
                        )

                vid_btn.click(
                    fn=predict_video,
                    inputs=[vid_input, vid_conf],
                    outputs=[vid_output, vid_table],
                )

        gr.Markdown(
            "---\n"
            "**Dataset:** RDD2022 (Arya et al., Figshare DOI "
            "`10.6084/m9.figshare.21431547`).  \n"
            "**Note:** Class `D10` (Transverse Crack) is rare in the India split "
            "(only **68 instances**), so expect lower recall on `D10` compared to "
            "`D00`, `D20`, and `D40`."
        )

    return demo


if __name__ == "__main__":
    build_demo().launch()
