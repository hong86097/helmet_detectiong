"""Streamlit web app for motorcycle helmet detection with YOLO11n."""

import io
import time
from pathlib import Path

import streamlit as st
import torch
from PIL import Image, ImageOps
from ultralytics import YOLO

MODEL_PATH = Path(__file__).parent / "best.pt"
IMAGE_SIZE = 640
IOU_THRESHOLD = 0.45
DEFAULT_CONFIDENCE = 0.40
DEVICE = 0 if torch.cuda.is_available() else "cpu"

st.set_page_config(page_title="Motorcycle Helmet Detection", layout="wide")

# Page tints are semi-transparent, so they work in light and dark mode
st.markdown(
    """
    <style>
    .stApp {
        background-image:
            radial-gradient(circle at 0% 0%, rgba(37, 99, 235, 0.22), transparent 45%),
            radial-gradient(circle at 100% 0%, rgba(168, 85, 247, 0.20), transparent 45%),
            radial-gradient(circle at 50% 100%, rgba(20, 184, 166, 0.20), transparent 55%);
        background-attachment: fixed;
    }
    header[data-testid="stHeader"] { background: transparent; }
    section[data-testid="stSidebar"] {
        background-image: linear-gradient(
            180deg, rgba(37, 99, 235, 0.16), rgba(168, 85, 247, 0.12));
    }
    .block-container { max-width: 1150px; padding-top: 3.5rem; }
    .hero {
        background: linear-gradient(120deg, #1d4ed8, #7c3aed, #db2777);
        border-radius: 18px;
        padding: 1.8rem 2rem;
        margin-bottom: 1.2rem;
        box-shadow: 0 10px 30px rgba(76, 29, 149, 0.30);
    }
    .hero h1 { color: white; font-size: 2.1rem; margin: 0; padding: 0; }
    .hero p { color: rgba(255, 255, 255, 0.9); margin: 0.4rem 0 0; }
    .st-key-card_original, .st-key-card_result {
        border-top: 4px solid #2563eb;
        border-radius: 14px;
        box-shadow: 0 6px 20px rgba(30, 41, 59, 0.12);
    }
    .st-key-card_result { border-top-color: #db2777; }
    div[data-testid="stMetric"] {
        border-radius: 14px;
        padding: 0.9rem 1.1rem;
        box-shadow: 0 6px 16px rgba(30, 41, 59, 0.18);
    }
    div[data-testid="stMetric"] * { color: white !important; }
    .st-key-metric_blue div[data-testid="stMetric"] { background: #2563eb; }
    .st-key-metric_purple div[data-testid="stMetric"] { background: #7c3aed; }
    .st-key-metric_pink div[data-testid="stMetric"] { background: #be185d; }
    .st-key-metric_teal div[data-testid="stMetric"] { background: #0f766e; }
    button[data-testid="stBaseButton-primary"] {
        background: linear-gradient(90deg, #2563eb, #7c3aed);
        border: none;
        color: white;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    return YOLO(str(MODEL_PATH))


def detect_helmet(image, confidence):
    """Return the annotated image, per-class statistics and totals."""
    start = time.perf_counter()
    result = model.predict(
        source=image,
        conf=confidence,
        iou=IOU_THRESHOLD,
        imgsz=IMAGE_SIZE,
        device=DEVICE,
        verbose=False,
    )[0]
    elapsed_ms = (time.perf_counter() - start) * 1000

    class_ids = result.boxes.cls.int().cpu().tolist()
    scores = result.boxes.conf.cpu().tolist()

    table = []
    for class_id, name in model.names.items():
        class_scores = [s for c, s in zip(class_ids, scores) if c == class_id]
        count = len(class_scores)
        average = 100 * sum(class_scores) / count if count else 0
        table.append({"Class": name, "Count": count, "Average Confidence": average})

    return {
        "image": result.plot()[..., ::-1],  # BGR to RGB
        "table": table,
        "total": len(class_ids),
        "classes": len(set(class_ids)),
        "confidence": f"{sum(scores) / len(scores):.1%}" if scores else "-",
        "time": f"{elapsed_ms:.0f} ms",
    }


def to_png(array):
    """Convert an RGB array to PNG bytes for downloading."""
    buffer = io.BytesIO()
    Image.fromarray(array.copy()).save(buffer, format="PNG")
    return buffer.getvalue()


def clear():
    """Reset the uploader, the slider and the results."""
    st.session_state.upload_key += 1
    st.session_state.confidence = DEFAULT_CONFIDENCE
    st.session_state.output = None


st.session_state.setdefault("upload_key", 0)
st.session_state.setdefault("confidence", DEFAULT_CONFIDENCE)
st.session_state.setdefault("output", None)

model = load_model()

with st.sidebar:
    st.header("Settings")
    uploaded = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png", "webp"],
        key=f"upload_{st.session_state.upload_key}",
    )
    confidence = st.slider(
        "Confidence threshold",
        0.1,
        0.9,
        step=0.05,
        key="confidence",
        help="Higher values show fewer, more certain detections.",
    )
    detect = st.button("Detect Objects", type="primary", width="stretch")
    st.button("Clear", on_click=clear, width="stretch")

    st.divider()
    st.caption(
        f"Model: YOLO11n  \n"
        f"Classes: {', '.join(model.names.values())}  \n"
        f"Input size: {IMAGE_SIZE} px, IoU: {IOU_THRESHOLD}"
    )

st.markdown(
    """
    <div class="hero">
        <h1>🏍️ Motorcycle Helmet Detection</h1>
        <p>Object detection for road and traffic images, powered by YOLO11n</p>
    </div>
    """,
    unsafe_allow_html=True,
)

image = None
if uploaded is not None:
    image = ImageOps.exif_transpose(Image.open(uploaded)).convert("RGB")

if detect:
    if image is None:
        st.warning("Please upload an image first.")
    else:
        with st.spinner("Detecting..."):
            output = detect_helmet(image, confidence)
            output["file_id"] = uploaded.file_id
            st.session_state.output = output

if image is None:
    st.info("Upload an image in the sidebar, then click Detect Objects.")
    st.stop()

# Show results only if they belong to the current image
output = st.session_state.output
if output and output["file_id"] != uploaded.file_id:
    output = None

left, right = st.columns(2)
with left.container(border=True, key="card_original"):
    st.markdown("**Original**")
    st.image(image, width="stretch")
with right.container(border=True, key="card_result"):
    st.markdown("**Detection result**")
    if output:
        st.image(output["image"], width="stretch")
    else:
        st.info("Click Detect Objects to see the result.")

if output is None:
    st.stop()

if output["total"] == 0:
    st.warning("No objects detected. Try lowering the confidence threshold.")

cards = [
    ("blue", "Objects detected", output["total"]),
    ("purple", "Classes found", output["classes"]),
    ("pink", "Average confidence", output["confidence"]),
    ("teal", "Processing time", output["time"]),
]
for column, (colour, label, value) in zip(st.columns(4), cards):
    with column.container(key=f"metric_{colour}"):
        st.metric(label, value)

st.subheader("Detection statistics")
st.dataframe(
    output["table"],
    hide_index=True,
    width="stretch",
    column_config={
        "Average Confidence": st.column_config.ProgressColumn(
            format="%.1f%%", min_value=0, max_value=100
        )
    },
)

st.download_button(
    "Download result",
    data=to_png(output["image"]),
    file_name="detection_result.png",
    mime="image/png",
)
st.caption(
    "Predictions may be wrong, especially for small, blurred, or partly hidden objects."
)