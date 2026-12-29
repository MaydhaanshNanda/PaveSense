"""PaveSense Streamlit Web Demo for Streamlit Community Cloud (Free CPU Tier).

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
import numpy as np
import pandas as pd
import streamlit as st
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
    0: (255, 140, 0),    # blue-orange in RGB / distinct color for D00
    1: (0, 200, 255),    # yellow-gold for D10
    2: (255, 100, 0),    # blue for D20
    3: (0, 60, 255),     # red-orange for D40 pothole
}

# CPU-safe video guardrails
MAX_VIDEO_SECONDS = 8.0
TARGET_VIDEO_FPS = 5.0
MAX_FRAME_SIDE = 640


# ---------------------------------------------------------------------------
# Model loading (cached, with clear fallback flag)
# ---------------------------------------------------------------------------
@st.cache_resource
def load_model() -> tuple[YOLO, bool, Path]:
    """Load trained PaveSense weights if present, otherwise fall back to yolo26n.pt."""
    using_fallback = not BEST_WEIGHTS.exists()
    model_path = FALLBACK_WEIGHTS if using_fallback else BEST_WEIGHTS
    model = YOLO(str(model_path))
    return model, using_fallback, model_path


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------
def _label_and_color(
    model: YOLO, using_fallback: bool, class_id: int
) -> tuple[str, tuple[int, int, int]]:
    """Return display label and BGR color for a predicted class ID."""
    if not using_fallback and class_id in CLASS_LABELS:
        return CLASS_LABELS[class_id], CLASS_COLORS_BGR[class_id]
    # When running fallback base COCO weights, show the model's own class name
    name = model.names.get(class_id, f"Class {class_id}")
    return str(name), (0, 180, 255)


def _draw_boxes(
    frame_bgr: np.ndarray, boxes, model: YOLO, using_fallback: bool
) -> tuple[np.ndarray, dict[str, dict]]:
    """Draw color-coded bounding boxes on a BGR frame and collect stats."""
    annotated = frame_bgr.copy()
    stats: dict[str, dict] = {}

    if boxes is None or len(boxes) == 0:
        return annotated, stats

    for box in boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

        label, color = _label_and_color(model, using_fallback, cls_id)

        if label not in stats:
            stats[label] = {"count": 0, "max_conf": 0.0}
        stats[label]["count"] += 1
        stats[label]["max_conf"] = max(stats[label]["max_conf"], conf)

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


def _stats_to_df(stats: dict[str, dict], count_col: str = "Count") -> pd.DataFrame:
    """Convert stats dict into a clean pandas DataFrame."""
    if not stats:
        return pd.DataFrame(
            [{"Class": "No detections", count_col: 0, "Max Confidence": "0.00"}]
        )
    rows = [
        {
            "Class": label,
            count_col: info["count"],
            "Max Confidence": f"{info['max_conf']:.2f}",
        }
        for label, info in sorted(stats.items())
    ]
    return pd.DataFrame(rows)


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


def _open_video_writer(out_path: str, fps: float, width: int, height: int):
    """Try H.264 ('avc1') first for browser playback, then fall back to 'mp4v'."""
    for codec in ("avc1", "H264", "mp4v"):
        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(out_path, fourcc, fps, (width, height))
        if writer.isOpened():
            return writer
    raise RuntimeError("Could not open an MP4 VideoWriter with avc1, H264, or mp4v.")


# ---------------------------------------------------------------------------
# Inference helpers (reusable for headless verification)
# ---------------------------------------------------------------------------
def predict_image(
    image: Image.Image,
    conf_threshold: float,
    model: YOLO | None = None,
    using_fallback: bool | None = None,
) -> tuple[Image.Image, pd.DataFrame, float]:
    """Run YOLO inference on a single PIL road image."""
    if model is None or using_fallback is None:
        model, using_fallback, _ = load_model()

    img_rgb = np.array(image.convert("RGB"))
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

    t0 = time.perf_counter()
    results = model.predict(source=img_bgr, imgsz=640, conf=conf_threshold, verbose=False)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    annotated_bgr, stats = _draw_boxes(img_bgr, results[0].boxes, model, using_fallback)
    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

    return Image.fromarray(annotated_rgb), _stats_to_df(stats, count_col="Count"), elapsed_ms


def predict_video(
    video_path: str,
    conf_threshold: float,
    model: YOLO | None = None,
    using_fallback: bool | None = None,
) -> tuple[str | None, pd.DataFrame, int]:
    """Run CPU-safe YOLO inference on the first 8 seconds of a video at 5 FPS."""
    if model is None or using_fallback is None:
        model, using_fallback, _ = load_model()

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {video_path}")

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
                h, w = resized.shape[:2]
                even_w, even_h = w - (w % 2), h - (h % 2)
                if even_w != w or even_h != h:
                    resized = resized[:even_h, :even_w]

                results = model.predict(
                    source=resized, imgsz=640, conf=conf_threshold, verbose=False
                )
                annotated, frame_stats = _draw_boxes(
                    resized, results[0].boxes, model, using_fallback
                )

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
        return None, _stats_to_df({}, count_col="Total Count"), 0

    return out_path, _stats_to_df(total_stats, count_col="Total Count"), processed_count


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(
        page_title="PaveSense — Indian Road Damage Detector",
        page_icon="🛣️",
        layout="wide",
    )

    model, using_fallback, model_path = load_model()

    # Sidebar: controls + project info + RDD2022 credit + D10 caveat
    with st.sidebar:
        st.header("Settings")
        conf_threshold = st.slider(
            "Confidence Threshold",
            min_value=0.10,
            max_value=0.80,
            value=0.25,
            step=0.05,
        )
        st.divider()
        st.subheader("About PaveSense")
        st.markdown(
            "Transfer learning from **Japan → India** on RDD2022 using "
            "**YOLO26 nano (`imgsz=640`)**."
        )
        st.markdown(
            "**Classes:**\n"
            "- `D00` Longitudinal Crack\n"
            "- `D10` Transverse Crack\n"
            "- `D20` Alligator Crack\n"
            "- `D40` Pothole"
        )
        st.markdown(
            "**Dataset:** RDD2022 (Arya et al., Figshare DOI "
            "`10.6084/m9.figshare.21431547`)."
        )
        st.info(
            "**D10 rarity caveat:** Class `D10` (Transverse Crack) has only "
            "**68 instances** in the India split, so expect lower recall on "
            "`D10` compared to `D00`, `D20`, and `D40`."
        )
        st.caption(f"Loaded weights: `{model_path}`")

    # Main header
    st.title("PaveSense — Indian Road Damage Detector")
    st.markdown(
        "Detect road cracks and potholes on Indian road imagery using **YOLO26 nano**."
    )

    if using_fallback:
        st.error(
            "⚠️ Demo is running **fallback base weights (`yolo26n.pt`)**, not trained "
            "PaveSense weights. Copy your trained checkpoint to `models/roadml_best.pt` "
            "before deploying so predictions reflect real road damage classes."
        )

    tab_img, tab_vid = st.tabs(["Image Detection", "Short Video Detection"])

    # ------------------------------------------------------------------
    # Tab 1: Image Detection
    # ------------------------------------------------------------------
    with tab_img:
        uploaded_img = st.file_uploader(
            "Upload a road photo",
            type=["jpg", "jpeg", "png", "webp"],
            key="image_uploader",
        )

        sample_images = sorted(SAMPLES_DIR.glob("*.jpg"))
        if sample_images:
            st.markdown("**Or click a bundled sample image:**")
            cols = st.columns(len(sample_images))
            for col, sample_path in zip(cols, sample_images):
                with col:
                    st.image(str(sample_path), use_container_width=True)
                    if st.button(
                        sample_path.stem,
                        key=f"sample_{sample_path.stem}",
                        use_container_width=True,
                    ):
                        st.session_state["selected_sample"] = str(sample_path)

        active_image: Image.Image | None = None
        if uploaded_img is not None:
            active_image = Image.open(uploaded_img)
        elif "selected_sample" in st.session_state:
            sample_path = Path(st.session_state["selected_sample"])
            if sample_path.exists():
                active_image = Image.open(sample_path)

        if active_image is not None:
            annotated_img, summary_df, elapsed_ms = predict_image(
                active_image, conf_threshold, model=model, using_fallback=using_fallback
            )

            col_orig, col_ann = st.columns(2)
            with col_orig:
                st.subheader("Original Image")
                st.image(active_image, use_container_width=True)
            with col_ann:
                st.subheader("Annotated Image")
                st.image(annotated_img, use_container_width=True)

            st.metric("Inference Time", f"{elapsed_ms:.1f} ms")
            st.subheader("Detection Summary")
            st.dataframe(summary_df, use_container_width=True, hide_index=True)
        else:
            st.info("Upload a road photo or click one of the sample images above.")

    # ------------------------------------------------------------------
    # Tab 2: Short Video Detection
    # ------------------------------------------------------------------
    with tab_vid:
        st.markdown(
            "CPU-safe limits: processes up to the first **8 seconds**, "
            "resizes frames to **640px max side**, and samples at **5 FPS**."
        )
        uploaded_vid = st.file_uploader(
            "Upload a short road video",
            type=["mp4", "mov"],
            key="video_uploader",
        )

        if uploaded_vid is not None:
            if st.button("Detect in Video", type="primary"):
                suffix = Path(uploaded_vid.name).suffix or ".mp4"
                with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp_in:
                    tmp_in.write(uploaded_vid.read())
                    in_path = tmp_in.name

                with st.spinner("Processing video frames (CPU-safe 5 FPS)..."):
                    out_path, vid_df, processed_count = predict_video(
                        in_path,
                        conf_threshold,
                        model=model,
                        using_fallback=using_fallback,
                    )

                Path(in_path).unlink(missing_ok=True)

                if out_path is not None and processed_count > 0:
                    st.success(f"Processed {processed_count} frames at 5 FPS.")
                    st.video(out_path)
                    st.subheader("Detection Summary (Across Processed Frames)")
                    st.dataframe(vid_df, use_container_width=True, hide_index=True)
                else:
                    st.warning("No frames could be processed from the uploaded video.")


if __name__ == "__main__":
    main()
