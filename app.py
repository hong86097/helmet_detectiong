"""RoadGuard: interactive YOLO11n motorcycle helmet detection dashboard."""

from __future__ import annotations

import hashlib
import io
import logging
import os
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

from PIL import Image, ImageDraw, ImageFont, ImageOps, UnidentifiedImageError

# ---------- Configuration ----------
ROOT = Path(__file__).resolve().parent
MODEL_PATH = Path(
    os.environ.get(
        "HELMET_MODEL_PATH",
        str(ROOT / "best.pt" if (ROOT / "best.pt").is_file() else ROOT / "weights" / "best.pt"),
    )
)
IMAGE_SIZE = 640
IOU_THRESHOLD = 0.45
DEFAULT_CONFIDENCE = 0.40
MAX_FILE_BYTES = 15 * 1024 * 1024
MAX_PIXELS = 25_000_000
NAMES = ("bicyclist", "driver", "helmet", "no-helmet")
LABELS = ("Bicyclist", "Driver", "Helmet", "No helmet")
COLORS = ("#D08B20", "#2582D6", "#07865E", "#C8394B")
DEFAULT_VIEW = "Helmet focus"
logger = logging.getLogger(__name__)

CSS = """
<style>
.block-container {max-width: 1390px; padding-top: 2.5rem; padding-bottom: 2rem;}
.rg-hero {padding: 30px 34px; margin: 0 0 20px; border-radius:18px;
    background:linear-gradient(118deg,#122639 2%,#173F48 100%); color:#FFFFFF;}
.rg-brand {font-size:12px; letter-spacing:2px; font-weight:800;
    color:#83DDC3; margin-bottom:10px; display:flex; align-items:center; gap:8px;}
.rg-brand::before {content:""; display:inline-block; width:9px; height:9px;
    border-radius:50%; background:#61D6AF;}
.rg-title {font-size:clamp(26px,3vw,39px); font-weight:750; line-height:1.14;
    letter-spacing:-1px; margin-bottom:9px;}
.rg-subtitle {color:#D7E8E8; font-size:14px; line-height:1.65; max-width:740px;}
.rg-legend {display:flex; flex-wrap:wrap; gap:8px 18px; align-items:center;
    margin:5px 0 12px; font-size:13px;}
.rg-legend span {display:inline-flex; gap:7px; align-items:center; white-space:nowrap;}
.rg-dot {display:inline-block; width:10px; height:10px; border-radius:50%;}
div[data-testid="stMetric"] {border:1px solid rgba(128,128,128,.22);
    border-radius:13px; padding:15px 16px; min-height:96px;}
div[data-testid="stMetricValue"] {font-weight:700; letter-spacing:-.5px;}
button[data-testid="stBaseButton-primary"] {background-color:#08785D;
    border-color:#08785D; color:#FFF; font-weight:600;}
button[data-testid="stBaseButton-primary"]:hover {background-color:#075E4B;
    border-color:#075E4B;}
@media(max-width:720px){.rg-hero{padding:22px 20px}.block-container{padding-top:2rem}}
</style>
"""

# ---------- Model and image processing ----------
@dataclass(frozen=True)
class Detection:
    class_id: int
    confidence: float
    xyxy: tuple[float, float, float, float]


def read_image(data: bytes) -> Image.Image:
    if not data:
        raise ValueError("The selected image is empty.")
    if len(data) > MAX_FILE_BYTES:
        raise ValueError("Please upload an image smaller than 15 MB.")
    try:
        with Image.open(io.BytesIO(data)) as source:
            if source.width * source.height > MAX_PIXELS:
                raise ValueError("Please upload an image smaller than 25 megapixels.")
            image = ImageOps.exif_transpose(source).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("This file is not a readable image.") from exc
    image.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
    return image


def validate_names(names) -> None:
    actual = tuple(names.get(i) for i in range(len(NAMES))) if isinstance(names, dict) else tuple(names)
    if actual != NAMES or len(names) != len(NAMES):
        raise ValueError("Incorrect checkpoint: expected bicyclist, driver, helmet, no-helmet in class-ID order.")


def load_model_uncached(checkpoint: str, checkpoint_mtime: int):
    """The timestamp prevents reuse of stale weights when best.pt is replaced."""
    import torch
    from ultralytics import YOLO

    model = YOLO(checkpoint)
    validate_names(model.names)
    device = 0 if torch.cuda.is_available() else "cpu"
    return model, device, Lock()


def detect_helmet(model, device, lock, image: Image.Image, confidence: float):
    """Run one inference and return model detections and actual elapsed time."""
    with lock:
        start = time.perf_counter()
        result = model.predict(
            source=image,
            conf=confidence,
            iou=IOU_THRESHOLD,
            imgsz=IMAGE_SIZE,
            device=device,
            verbose=False,
            max_det=300,
        )[0]
        elapsed = (time.perf_counter() - start) * 1000
        boxes = result.boxes
        if boxes is None:
            return [], elapsed
        detections = [
            Detection(int(cls), float(score), tuple(map(float, xyxy)))
            for cls, score, xyxy in zip(
                boxes.cls.detach().cpu().tolist(),
                boxes.conf.detach().cpu().tolist(),
                boxes.xyxy.detach().cpu().tolist(),
            )
            if 0 <= int(cls) < len(NAMES)
        ]
    return detections, elapsed


def filter_detections(detections, view):
    return [
        item for item in detections
        if view == "All classes" or item.class_id in (2, 3)
    ]


def class_table(detections):
    rows = []
    for i, label in enumerate(LABELS):
        scores = [d.confidence for d in detections if d.class_id == i]
        rows.append({
            "Class": label,
            "Count": len(scores),
            "Average confidence (%)": round(100 * sum(scores) / len(scores), 1) if scores else None,
        })
    return rows


def detail_table(detections):
    return [
        {"Object": i, "Class": LABELS[d.class_id], "Confidence (%)": round(d.confidence * 100, 1)}
        for i, d in enumerate(detections, 1)
    ]


# ---------- Collision-aware annotation rendering ----------
def overlaps(a, b):
    return not (a[2] <= b[0] or a[0] >= b[2] or a[3] <= b[1] or a[1] >= b[3])


def place_label(box, label_w, label_h, width, height, occupied):
    if label_w > width or label_h > height:
        return None
    x1, y1, x2, y2 = box
    options = [
        (x1, y1-label_h-2), (x2-label_w, y1-label_h-2),
        (x1, y1+2), (x2-label_w, y1+2),
        (x1, y2+2), (x2-label_w, y2+2),
        (x1-label_w-2, y1), (x2+2, y1),
        (x1, y2-label_h-2),
    ]
    for x, y in options:
        x = max(0, min(width-label_w, x))
        y = max(0, min(height-label_h, y))
        candidate = (x, y, x+label_w, y+label_h)
        if not any(overlaps(candidate, other) for other in occupied):
            return candidate
    return None


def annotate(image: Image.Image, detections, show_labels=True):
    output = image.copy().convert("RGB")
    draw = ImageDraw.Draw(output)
    width, height = output.size
    stroke = max(2, round(max(width, height) / 550))
    font_size = max(12, min(25, round(max(width, height) * 0.018)))
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", font_size)
    except OSError:
        try:
            font = ImageFont.truetype("arial.ttf", font_size)
        except OSError:
            font = ImageFont.load_default()

    boxes = []
    for idx, det in enumerate(detections, 1):
        x1, y1, x2, y2 = (round(v) for v in det.xyxy)
        bounds = (
            max(0, min(width-1, x1)), max(0, min(height-1, y1)),
            max(0, min(width-1, x2)), max(0, min(height-1, y2)),
        )
        if bounds[0] >= bounds[2] or bounds[1] >= bounds[3]:
            continue
        draw.rectangle(bounds, outline=COLORS[det.class_id], width=stroke)
        boxes.append((idx, det, bounds))

    if not show_labels:
        return output

    occupied = []
    # Prioritize helmet-related labels. Crowded labels may be omitted,
    # but every detection remains in the object table.
    boxes.sort(key=lambda item: (item[1].class_id not in (2, 3), -item[1].confidence))
    for idx, det, bounds in boxes:
        label = f"#{idx} {LABELS[det.class_id]} {det.confidence:.0%}"
        left, top, right, bottom = draw.textbbox((0, 0), label, font=font)
        label_w, label_h = right-left+12, bottom-top+10
        position = place_label(bounds, label_w, label_h, width, height, occupied)
        if position is None:
            continue
        occupied.append(position)
        color = COLORS[det.class_id]
        text_color = "#172436" if det.class_id == 0 else "#FFFFFF"
        draw.rounded_rectangle(position, radius=3, fill=color)
        draw.text((position[0]+6-left, position[1]+5-top),
                  label, font=font, fill=text_color)
    return output


def png_bytes(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def main():
    import pandas as pd
    import streamlit as st

    st.set_page_config(page_title="RoadGuard | Helmet Detection", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)

    # Cache model resources across reruns, serialize inference on the shared model.
    load_model = st.cache_resource(show_spinner=False, max_entries=2)(load_model_uncached)

    def clear():
        st.session_state.upload_key += 1
        st.session_state.confidence = DEFAULT_CONFIDENCE
        st.session_state.view = DEFAULT_VIEW
        st.session_state.show_labels = True
        st.session_state.output = None

    st.session_state.setdefault("upload_key", 0)
    st.session_state.setdefault("confidence", DEFAULT_CONFIDENCE)
    st.session_state.setdefault("view", DEFAULT_VIEW)
    st.session_state.setdefault("show_labels", True)
    st.session_state.setdefault("output", None)

    checkpoint_found = MODEL_PATH.is_file()
    checkpoint_identity = (
        (str(MODEL_PATH.resolve()), MODEL_PATH.stat().st_mtime_ns)
        if checkpoint_found else None
    )

    with st.sidebar:
        st.header("Analysis settings")
        uploaded = st.file_uploader(
            "Traffic image", type=["jpg", "jpeg", "png", "webp"],
            key=f"upload_{st.session_state.upload_key}",
            help="Use a clear road or traffic image. Maximum 15 MB.",
        )
        confidence = st.slider(
            "Confidence threshold", 0.10, 0.90, step=0.05, key="confidence",
            help="Raise the threshold to hide uncertain predictions.",
        )
        view = st.radio(
            "Detection view", ["Helmet focus", "All classes"],
            key="view",
            help="Helmet focus filters the display, not the trained model.",
        )
        show_labels = st.toggle("Show confidence labels", key="show_labels")
        detect = st.button("Analyze image", type="primary", width="stretch",
                           disabled=uploaded is None or not checkpoint_found)
        st.button("Clear analysis", on_click=clear, width="stretch")
        st.divider()
        st.caption("MODEL")
        st.markdown("**YOLO11n · 4 classes**")
        st.caption("Input: 640 px · IoU: 0.45")
        if checkpoint_found:
            st.success("Checkpoint found")
        else:
            st.warning("Checkpoint missing")
        st.caption("Uses a CUDA GPU when available; otherwise CPU.")

    st.markdown(
        '<div class="rg-hero"><div class="rg-brand">ROADGUARD</div>'
        '<div class="rg-title">Motorcycle helmet detection</div>'
        '<div class="rg-subtitle">Analyze traffic images, inspect helmet and rider detections, '
        'and export annotated results with YOLO11n.</div></div>',
        unsafe_allow_html=True,
    )

    if not checkpoint_found:
        st.error("Add your trained best.pt next to this script or in weights/best.pt, then restart.")
        st.stop()

    if uploaded is None:
        st.info("Upload a traffic image in the sidebar to begin an analysis.")
        st.stop()

    try:
        source_bytes = uploaded.getvalue()
        image = read_image(source_bytes)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()

    image_key = hashlib.sha256(source_bytes).hexdigest()
    analysis_key = (image_key, float(confidence), checkpoint_identity)
    output = st.session_state.output

    if detect:
        st.session_state.output = None
        try:
            with st.spinner("Analyzing traffic image..."):
                model, device, lock = load_model(*checkpoint_identity)
                detections, elapsed = detect_helmet(model, device, lock, image, float(confidence))
            output = {"key": analysis_key, "detections": detections, "elapsed": elapsed,
                      "device": "CUDA GPU" if device != "cpu" else "CPU"}
            st.session_state.output = output
        except ValueError as exc:
            st.error(str(exc))
            output = None
        except Exception:
            logger.exception("Helmet detection failed")
            st.error("Detection could not finish. Review your checkpoint and terminal logs.")
            output = None

    # Never display stale results for a different image, confidence or checkpoint.
    if output is not None and output["key"] != analysis_key:
        output = None
        st.info("Image or confidence changed. Select Analyze image for fresh predictions.")

    st.subheader("Image analysis")
    legend = "".join(
        f'<span><i class="rg-dot" style="background:{color}"></i>{label}</span>'
        for label, color in zip(LABELS, COLORS)
    )
    st.markdown(f'<div class="rg-legend">{legend}</div>', unsafe_allow_html=True)

    if output is not None:
        all_detections = output["detections"]
        shown = filter_detections(all_detections, view)
        annotated = annotate(image, shown, show_labels)
    else:
        all_detections, shown, annotated = [], [], None

    left, right = st.columns(2)
    with left.container(border=True):
        st.markdown("**Original image**")
        st.image(image, width="stretch")
        st.caption(f"{image.width} × {image.height} px")
    with right.container(border=True):
        st.markdown("**Detection result**")
        if annotated is None:
            st.info("Select Analyze image to view predictions.")
        else:
            st.image(annotated, width="stretch")
            st.caption(f"{len(shown)} displayed · threshold {confidence:.0%} · {output['device']}")

    if output is None:
        st.stop()

    if not all_detections:
        st.warning("No objects detected. Try a lower confidence threshold or a clearer image.")
    elif not shown:
        st.info("No helmet-related detections at this threshold. Select All classes to inspect other objects.")

    counter = Counter(d.class_id for d in all_detections)
    scores = [d.confidence for d in all_detections]
    st.subheader("Detection overview")
    columns = st.columns(4)
    columns[0].metric("Objects detected", len(all_detections))
    columns[1].metric("Helmets", counter[2])
    columns[2].metric("No-helmet objects", counter[3])
    columns[3].metric("Inference time", f"{output['elapsed'] / 1000:.2f} s")

    mean_confidence = f"{sum(scores)/len(scores):.1%}" if scores else "—"
    st.caption(f"Classes found: {len(counter)}/4 · Mean confidence: {mean_confidence} · "
               "Counts reflect all four classes, regardless of display mode.")

    overview, details = st.tabs(["Class statistics", "Individual detections"])
    with overview:
        st.dataframe(
            pd.DataFrame(class_table(all_detections)),
            hide_index=True,
            width="stretch",
            column_config={"Average confidence (%)": st.column_config.ProgressColumn(
                format="%.1f%%", min_value=0, max_value=100)},
        )
    with details:
        detail_df = pd.DataFrame(detail_table(shown), columns=["Object", "Class", "Confidence (%)"])
        st.dataframe(
            detail_df, hide_index=True, width="stretch",
            column_config={"Confidence (%)": st.column_config.ProgressColumn(
                format="%.1f%%", min_value=0, max_value=100)},
        )
        st.caption("Object numbers match visible labels. In crowded images some label tags may be omitted.")

    st.subheader("Export results")
    download1, download2 = st.columns(2)
    with download1:
        st.download_button("Download annotated image", data=png_bytes(annotated),
                           file_name="roadguard_detection.png", mime="image/png",
                           width="stretch", on_click="ignore")
    with download2:
        export_df = pd.DataFrame(detail_table(shown), columns=["Object", "Class", "Confidence (%)"])
        st.download_button("Download detection report (CSV)",
                           data=export_df.to_csv(index=False).encode("utf-8"),
                           file_name="roadguard_detections.csv", mime="text/csv",
                           width="stretch", on_click="ignore")

    st.caption("Academic prototype. Predictions may be inaccurate, especially on small, blurred or "
               "unfamiliar objects. Separate helmet and rider detections do not establish individual "
               "rider compliance.")


if __name__ == "__main__":
    main()
