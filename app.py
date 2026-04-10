import io
from functools import lru_cache
from typing import Tuple

import cv2
import numpy as np
import streamlit as st
from PIL import Image
from scipy.ndimage import gaussian_filter


st.set_page_config(page_title="Stereo Pair Generator", layout="wide")


@lru_cache(maxsize=1)
def _load_depth_pipeline():
    """
    Lazy-load monocular depth model.
    Falls back gracefully if transformers/torch/model download is unavailable.
    """
    from transformers import pipeline

    return pipeline("depth-estimation", model="Intel/dpt-large")


def infer_depth_map(rgb: np.ndarray, use_ai_depth: bool) -> Tuple[np.ndarray, str]:
    """
    Returns normalized depth map in [0, 1], where larger means "closer".
    """
    if use_ai_depth:
        try:
            pipe = _load_depth_pipeline()
            pil_img = Image.fromarray(rgb)
            out = pipe(pil_img)
            depth_img = out["depth"]
            depth = np.array(depth_img).astype(np.float32)
            depth = cv2.resize(depth, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_CUBIC)
            depth = depth - depth.min()
            depth = depth / (depth.max() + 1e-6)
            depth = gaussian_filter(depth, sigma=1.0)
            return depth, "AI depth model (Intel/dpt-large)"
        except Exception:
            pass

    # Heuristic fallback: image saliency + gradients + brightness prior.
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(grad_x**2 + grad_y**2)
    grad_mag = grad_mag / (grad_mag.max() + 1e-6)
    saliency = cv2.GaussianBlur(grad_mag, (0, 0), 2.0)

    center_weight = np.linspace(-1.0, 1.0, gray.shape[1])[None, :]
    center_weight = 1.0 - np.abs(center_weight)
    center_weight = np.repeat(center_weight, gray.shape[0], axis=0)

    depth = 0.45 * saliency + 0.35 * gray + 0.20 * center_weight
    depth = gaussian_filter(depth, sigma=2.0)
    depth = depth - depth.min()
    depth = depth / (depth.max() + 1e-6)
    return depth.astype(np.float32), "Heuristic depth fallback"


def _render_shifted(rgb: np.ndarray, disparity_px: np.ndarray) -> np.ndarray:
    """
    Warp by per-pixel horizontal disparity.
    Positive disparity shifts pixels to the right.
    """
    h, w, _ = rgb.shape
    x = np.arange(w, dtype=np.float32)[None, :].repeat(h, axis=0)
    y = np.arange(h, dtype=np.float32)[:, None].repeat(w, axis=1)

    src_x = np.clip(x - disparity_px, 0, w - 1).astype(np.float32)
    src_y = y.astype(np.float32)
    warped = cv2.remap(
        rgb,
        src_x,
        src_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return warped


def create_sbs_pair(
    rgb: np.ndarray,
    depth: np.ndarray,
    max_disparity_px: float,
    divergence: float,
    mode: str = "parallel",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create left/right images from RGB + depth.
    depth in [0,1], higher = closer.
    divergence controls zero-parallax plane.
    """
    depth_centered = depth - divergence
    disp = depth_centered * max_disparity_px

    if mode == "cross-eye":
        left = _render_shifted(rgb, +disp / 2.0)
        right = _render_shifted(rgb, -disp / 2.0)
    else:
        left = _render_shifted(rgb, -disp / 2.0)
        right = _render_shifted(rgb, +disp / 2.0)
    return left, right


def to_pil(arr: np.ndarray) -> Image.Image:
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def load_mpo_pair(raw_bytes: bytes) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load first two frames from an MPO file as (left, right).
    """
    mpo = Image.open(io.BytesIO(raw_bytes))
    frames = []
    for idx in range(2):
        mpo.seek(idx)
        frames.append(np.array(mpo.convert("RGB")))
    if len(frames) < 2:
        raise ValueError("MPO file does not contain at least two frames.")
    return frames[0], frames[1]


st.title("Single-Image to Stereo Pair (SBS)")
st.caption(
    "Upload one image, infer depth, and generate a side-by-side stereo pair for Google Cardboard or print workflows."
)

with st.sidebar:
    st.header("Stereo Settings")
    if "max_disp" not in st.session_state:
        st.session_state.max_disp = 24
    if "divergence" not in st.session_state:
        st.session_state.divergence = 0.5
    if "view_mode" not in st.session_state:
        st.session_state.view_mode = "parallel"
    if "target_width" not in st.session_state:
        st.session_state.target_width = 1080
    if "maximize_preview" not in st.session_state:
        st.session_state.maximize_preview = False

    if st.button("Apply Google Cardboard preset"):
        st.session_state.max_disp = 22
        st.session_state.divergence = 0.5
        st.session_state.view_mode = "parallel"
        st.session_state.target_width = 1080
        st.session_state.maximize_preview = True

    if st.button("Apply Loreo preset"):
        st.session_state.max_disp = 18
        st.session_state.divergence = 0.52
        st.session_state.view_mode = "parallel"

    use_ai_depth = st.checkbox("Use AI depth model (better quality, slower)", value=True)
    max_disp = st.slider("Max disparity (pixels)", 2, 80, key="max_disp")
    divergence = st.slider("Convergence / zero-parallax", 0.0, 1.0, 0.5, 0.01, key="divergence")
    view_mode = st.selectbox("View mode", ["parallel", "cross-eye"], key="view_mode")
    target_width = st.number_input("Output eye width (px)", min_value=200, max_value=4096, step=10, key="target_width")
    maximize_preview = st.checkbox(
        "Maximize SBS preview for smartphone landscape",
        key="maximize_preview",
        help="Expands the SBS image area and hides extra previews for easier full-screen phone viewing.",
    )

uploaded = st.file_uploader("Input image", type=["png", "jpg", "jpeg", "webp", "bmp", "tiff", "mpo"])

if uploaded is not None:
    raw = uploaded.read()
    filename = (uploaded.name or "").lower()
    is_mpo = filename.endswith(".mpo")

    depth = None
    depth_source = "Embedded stereo pair (MPO)"

    if is_mpo:
        with st.spinner("Reading embedded stereo pair from MPO..."):
            try:
                left, right = load_mpo_pair(raw)
            except Exception as exc:
                st.error(f"Could not read MPO stereo pair: {exc}")
                st.stop()

            # Resize both eyes to target width while preserving aspect ratio.
            left_scale = float(target_width) / float(left.shape[1])
            left_h = max(1, int(round(left.shape[0] * left_scale)))
            left = cv2.resize(left, (int(target_width), left_h), interpolation=cv2.INTER_AREA)

            right_scale = float(target_width) / float(right.shape[1])
            right_h = max(1, int(round(right.shape[0] * right_scale)))
            right = cv2.resize(right, (int(target_width), right_h), interpolation=cv2.INTER_AREA)

            # Match heights if input frames differ slightly.
            out_h = min(left.shape[0], right.shape[0])
            if left.shape[0] != out_h:
                left = cv2.resize(left, (left.shape[1], out_h), interpolation=cv2.INTER_AREA)
            if right.shape[0] != out_h:
                right = cv2.resize(right, (right.shape[1], out_h), interpolation=cv2.INTER_AREA)
    else:
        pil = Image.open(io.BytesIO(raw)).convert("RGB")
        rgb = np.array(pil)

        # Resize to target width per eye while preserving aspect ratio.
        scale = float(target_width) / float(rgb.shape[1])
        out_h = max(1, int(round(rgb.shape[0] * scale)))
        rgb = cv2.resize(rgb, (int(target_width), out_h), interpolation=cv2.INTER_AREA)

        with st.spinner("Inferring depth and generating stereo pair..."):
            depth, depth_source = infer_depth_map(rgb, use_ai_depth=use_ai_depth)
            left, right = create_sbs_pair(
                rgb=rgb,
                depth=depth,
                max_disparity_px=float(max_disp),
                divergence=float(divergence),
                mode=view_mode,
            )

    sbs = np.concatenate([left, right], axis=1)
    anaglyph = np.zeros_like(left)
    anaglyph[..., 0] = left[..., 0]
    anaglyph[..., 1] = right[..., 1]
    anaglyph[..., 2] = right[..., 2]

    st.success(f"Done. Depth source: {depth_source}")

    if maximize_preview:
        st.markdown(
            """
            <style>
            .main .block-container {
                padding-top: 0.5rem;
                padding-bottom: 0.5rem;
                max-width: 100%;
            }
            </style>
            """,
            unsafe_allow_html=True,
        )
        st.subheader("SBS output (landscape maximize mode)")
        st.image(sbs, channels="RGB", use_container_width=True)
        st.caption("Tip: rotate phone to landscape and use browser full-screen mode.")
    else:
        col1, col2 = st.columns(2)
        with col1:
            if depth is not None:
                st.subheader("Depth map")
                st.image(depth, clamp=True)
            else:
                st.subheader("Input mode")
                st.write("MPO detected: using embedded left/right pair directly.")
        with col2:
            st.subheader("SBS output")
            st.image(sbs, channels="RGB")

        st.subheader("Quick anaglyph preview")
        st.image(anaglyph, channels="RGB")

    left_pil = to_pil(left)
    right_pil = to_pil(right)
    sbs_pil = to_pil(sbs)

    lbuf = io.BytesIO()
    rbuf = io.BytesIO()
    sbuf = io.BytesIO()
    left_pil.save(lbuf, format="PNG")
    right_pil.save(rbuf, format="PNG")
    sbs_pil.save(sbuf, format="PNG")

    st.download_button("Download LEFT eye PNG", lbuf.getvalue(), file_name="left_eye.png", mime="image/png")
    st.download_button("Download RIGHT eye PNG", rbuf.getvalue(), file_name="right_eye.png", mime="image/png")
    st.download_button("Download SBS PNG", sbuf.getvalue(), file_name="stereo_sbs.png", mime="image/png")

    st.info(
        "For Google Cardboard, click 'Apply Google Cardboard preset' and rotate phone to landscape.\n"
        "SBS order is fixed to L|R (left then right), matching Google Cardboard and 3D TV SBS.\n"
        "For MPO files, the app uses embedded left/right views directly (no depth inference).\n"
        "For View-Master disk prep, export left/right images and place into your disk layout template."
    )
else:
    st.write("Upload an image to begin.")
