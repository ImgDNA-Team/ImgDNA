from __future__ import annotations

import base64
import io
import json
import os
import tempfile
from datetime import datetime
from pathlib import Path

import streamlit as st
from PIL import Image

from app.services.pipeline import VerificationPipeline

ROOT = Path(__file__).resolve().parent
META_PATH = ROOT / "AI_Detector" / "model_meta.json"

st.set_page_config(
    page_title="ImgDNA | Image verification",
    page_icon="I",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Soft laboratory palette: quiet neutrals, one blue accent, restrained semantic colors.
LIGHT_CSS = """
<style>
:root { color-scheme: light; }
.stApp { background: #F5F7FA; color: #172235; }
[data-testid="stHeader"] { background: rgba(245,247,250,.92); }
[data-testid="stSidebar"] { background: #EEF2F7; border-right: 1px solid #DCE3EC; }
[data-testid="stSidebar"] * { color: #26364B; }
.block-container { max-width: 1440px; padding-top: 2rem; padding-bottom: 3rem; }
h1,h2,h3 { color: #172235; letter-spacing: -0.025em; font-weight: 600; }
p, label, [data-testid="stMarkdownContainer"] { color: #526176; }
div[data-testid="stMetric"] { background: #FFFFFF; border: 1px solid #E1E7EF; padding: 18px 20px; border-radius: 14px; box-shadow: 0 2px 8px rgba(25,45,75,.035); }
div[data-testid="stMetricLabel"] { color: #65758A; }
div[data-testid="stMetricValue"] { color: #172235; font-variant-numeric: tabular-nums; }
.stButton > button, .stDownloadButton > button { border-radius: 10px; border: 1px solid #CBD6E4; min-height: 42px; font-weight: 500; }
.stButton > button[kind="primary"] { background: #2459A6; border-color: #2459A6; color: white; }
.stButton > button[kind="primary"]:hover { background: #1D4C91; border-color: #1D4C91; }
[data-testid="stFileUploader"] section { background: #FFFFFF; border: 1px dashed #B8C7DA; border-radius: 14px; }
[data-testid="stAlert"] { border-radius: 12px; }
.imgdna-kicker { color:#2459A6; font-size: .78rem; font-weight:600; letter-spacing:.08em; text-transform:uppercase; margin-bottom:.35rem; }
.imgdna-subtitle { color:#65758A; font-size:1rem; margin-top:-.45rem; }
.imgdna-panel { background:#FFFFFF; border:1px solid #E1E7EF; border-radius:16px; padding:20px 22px; }
.imgdna-muted { color:#738197; font-size:.88rem; }
.imgdna-verdict { font-size:1.45rem; font-weight:600; letter-spacing:-.02em; color:#172235; }
hr { border-color:#E1E7EF; }
</style>
"""

DARK_CSS = """
<style>
:root { color-scheme: dark; }
.stApp { background: #111923; color: #E6ECF4; }
[data-testid="stHeader"] { background: rgba(17,25,35,.92); }
[data-testid="stSidebar"] { background: #172230; border-right: 1px solid #29384A; }
[data-testid="stSidebar"] * { color: #D7E0EC; }
.block-container { max-width: 1440px; padding-top: 2rem; padding-bottom: 3rem; }
h1,h2,h3 { color: #EAF0F7; letter-spacing: -0.025em; font-weight: 600; }
p, label, [data-testid="stMarkdownContainer"] { color: #A9B7C9; }
div[data-testid="stMetric"] { background: #1A2736; border: 1px solid #2A3A4D; padding: 18px 20px; border-radius: 14px; }
div[data-testid="stMetricLabel"] { color: #A9B7C9; }
div[data-testid="stMetricValue"] { color: #EAF0F7; font-variant-numeric: tabular-nums; }
.stButton > button, .stDownloadButton > button { border-radius: 10px; border: 1px solid #3B4D63; min-height: 42px; font-weight: 500; background:#202F40; color:#E6ECF4; }
.stButton > button[kind="primary"] { background: #356DBB; border-color: #356DBB; color: white; }
.stButton > button[kind="primary"]:hover { background: #2B5FA8; border-color: #2B5FA8; }
[data-testid="stFileUploader"] section { background: #1A2736; border: 1px dashed #455B74; border-radius: 14px; }
[data-testid="stAlert"] { border-radius: 12px; }
.imgdna-kicker { color:#8FB8F2; font-size: .78rem; font-weight:600; letter-spacing:.08em; text-transform:uppercase; margin-bottom:.35rem; }
.imgdna-subtitle { color:#A9B7C9; font-size:1rem; margin-top:-.45rem; }
.imgdna-panel { background:#1A2736; border:1px solid #2A3A4D; border-radius:16px; padding:20px 22px; }
.imgdna-muted { color:#94A5BA; font-size:.88rem; }
.imgdna-verdict { font-size:1.45rem; font-weight:600; letter-spacing:-.02em; color:#EAF0F7; }
hr { border-color:#2A3A4D; }
</style>
"""

def apply_theme(theme: str):
    st.markdown(DARK_CSS if theme == "Dark" else LIGHT_CSS, unsafe_allow_html=True)

def read_model_meta():
    try:
        return json.loads(META_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}

def verdict_style(verdict: str):
    return {
        "AUTHENTIC": ("#16794B", "Authentic"),
        "AI_GENERATED": ("#A35B16", "AI-generated signal"),
        "TAMPERED": ("#B33A43", "Tampering detected"),
        "INCONCLUSIVE": ("#64748B", "Inconclusive"),
    }.get(verdict, ("#64748B", verdict.replace("_", " ").title()))

def save_upload(uploaded, folder: str, suffix: str):
    path = Path(folder) / f"{suffix}_{uploaded.name}"
    path.write_bytes(uploaded.getvalue())
    return str(path)

def render_result(result: dict, original_image: Image.Image, outputs: dict, heatmap_bytes: bytes | None):
    verdict = result.get("verdict", "INCONCLUSIVE")
    color, label = verdict_style(verdict)
    st.markdown(
        f'<div class="imgdna-panel"><div class="imgdna-kicker">Combined assessment</div>'
        f'<div class="imgdna-verdict" style="color:{color}">{label}</div>'
        f'<div class="imgdna-muted">Based on the available watermark, AI-detection and pixel-analysis evidence</div></div>',
        unsafe_allow_html=True,
    )
    st.write("")
    confidence = result.get("confidence_score")
    c1, c2, c3 = st.columns(3)
    c1.metric("Confidence score", f"{confidence:.0%}" if isinstance(confidence, (int, float)) else "Not assigned")
    c2.metric("Flagged regions", result.get("tampering_analysis", {}).get("region_count", 0))
    c3.metric("Image dimensions", f"{original_image.width:,} × {original_image.height:,}")

    if confidence is not None:
        st.caption("The confidence score is rule-based, not a calibrated probability.")

    left, right = st.columns([1.05, 1], gap="large")
    with left:
        st.subheader("Submitted image")
        st.image(original_image, use_container_width=True)
    with right:
        st.subheader("Assessment summary")
        for reason in result.get("reasons", []):
            st.markdown(f"- {reason}")
        if result.get("conflicts"):
            st.warning("The verification barriers reported conflicting evidence.")
            for conflict in result["conflicts"]:
                st.caption(conflict)

    st.divider()
    st.subheader("Forensic evidence")
    tabs = st.tabs(["Tampering analysis", "AI detector", "Watermark"])
    with tabs[0]:
        tamper = result.get("results", {}).get("tampering_result", {}) or {}
        evidence = tamper.get("evidence", {}) or {}
        a, b, c = st.columns(3)
        a.metric("Pixel analysis", str(tamper.get("status", "unavailable")).replace("_", " ").title())
        b.metric("ELA score", f'{tamper.get("ela_score", 0):.3f}' if isinstance(tamper.get("ela_score"), (int, float)) else "—")
        c.metric("Changed image area", f'{tamper.get("flagged_area_fraction", 0):.1%}' if isinstance(tamper.get("flagged_area_fraction"), (int, float)) else "—")
        if evidence.get("note"):
            st.info(evidence["note"])
        if evidence.get("comparison"):
            comp = evidence["comparison"]
            x, y, z = st.columns(3)
            x.metric("Reference similarity (SSIM)", f'{comp.get("ssim", 0):.3f}')
            y.metric("Hash similarity", f'{comp.get("hash_similarity", 0):.1%}')
            z.metric("Changed fraction", f'{comp.get("changed_fraction", 0):.1%}')
        if outputs:
            image_cols = st.columns(len(outputs))
            names = {"overlay": "Region overlay", "ela_map": "ELA map", "heatmap": "Difference heat map"}
            for col, (key, data) in zip(image_cols, outputs.items()):
                with col:
                    st.caption(names.get(key, key.replace("_", " ").title()))
                    st.image(data, use_container_width=True)
        regions = evidence.get("tampered_regions", []) or []
        if regions:
            st.markdown("**Flagged regions**")
            st.dataframe(
                [{"Region": r.get("id"), "Score": r.get("score"), "Severity": r.get("severity"),
                  "Position": f'{r.get("nx", 0):.0%}, {r.get("ny", 0):.0%}'} for r in regions],
                use_container_width=True, hide_index=True
            )
        elif tamper.get("status") == "clean":
            st.success("No differences from the supplied reference were identified." if evidence.get("comparison") else "No strong ELA outliers were identified.")
    with tabs[1]:
        ai = result.get("results", {}).get("deepfake_result", {}) or {}
        x, y, z = st.columns(3)
        x.metric("Model label", str(ai.get("label") or "Unavailable").title())
        score = ai.get("score")
        y.metric("Manipulation score", f"{score:.3f}" if isinstance(score, (int, float)) else "—")
        z.metric("Model", "EfficientNet-B4")
        if ai.get("error"):
            st.error(ai["error"])
        if heatmap_bytes:
            st.caption("Grad-CAM visualization for a non-real model label")
            st.image(heatmap_bytes, use_container_width=True)
        st.info("The model metadata identifies Celeb-DF v2 as its training dataset. Its score is uncalibrated and is not a probability; a “real” label does not prove authenticity.")
    with tabs[2]:
        wm = result.get("results", {}).get("watermark_result", {}) or {}
        x, y = st.columns(2)
        x.metric("Watermark status", str(wm.get("status", "unavailable")).replace("_", " ").title())
        y.metric("Payload match", "Matched" if wm.get("payload_matched") is True else "Not matched" if wm.get("payload_matched") is False else "Not checked")
        if wm.get("payload"):
            st.code(wm["payload"])
        st.caption("A watermark that is not found may never have been embedded, or may have been lost through compression or editing.")

def main():
    with st.sidebar:
        st.markdown("## ImgDNA")
        st.caption("Image authenticity workspace")
        theme = st.radio("Appearance", ["Light", "Dark"], horizontal=True, index=0)
        page = st.radio("Workspace", ["Verify image", "Model information"], label_visibility="collapsed")
        st.divider()
        st.caption("Image verification · v1.1")

    apply_theme(theme)

    if page == "Model information":
        st.markdown('<div class="imgdna-kicker">System reference</div>', unsafe_allow_html=True)
        st.title("Model information")
        st.markdown('<p class="imgdna-subtitle">What each verification barrier checks, and how to interpret its output</p>', unsafe_allow_html=True)
        meta = read_model_meta()
        st.subheader("AI / deepfake detector")
        st.write("EfficientNet-B4 · full-frame image analysis")
        st.write(f"Training dataset: **{meta.get('dataset', 'Not specified')}**")
        st.write(f"Input size: **{meta.get('input_size', '—')} px**")
        st.info(meta.get("score_note", "The model score should not be interpreted as a probability."))
        st.subheader("Verification barriers")
        st.markdown("""
        - **Invisible watermark** — looks for the ImgDNA payload embedded in the image
        - **AI / deepfake detector** — classifies manipulation patterns using the trained image model
        - **Pixel-level tampering analysis** — uses Error Level Analysis (ELA), and compares against a supplied reference when available
        """)
        st.subheader("Interpretation")
        st.write("The combined verdict is produced by rule-based evidence fusion. An inconclusive result means the available signals do not support a reliable final classification.")
        st.caption("Unslop design adaptation by Damir Sokolovsky (@heydamir), CC BY 4.0.")
        return

    st.markdown('<div class="imgdna-kicker">Image verification workspace</div>', unsafe_allow_html=True)
    st.title("Check an image’s integrity")
    st.markdown('<p class="imgdna-subtitle">Review watermark, AI-manipulation and pixel-level evidence in one forensic report</p>', unsafe_allow_html=True)

    with st.container(border=True):
        col1, col2 = st.columns([1, 1], gap="large")
        with col1:
            uploaded = st.file_uploader("Image to verify", type=["png", "jpg", "jpeg"], help="Upload a JPEG or PNG image.")
        with col2:
            reference = st.file_uploader("Reference image (optional)", type=["png", "jpg", "jpeg"], help="Add the original image to compare for localized changes.")
        st.caption("A reference image enables direct comparison. Without one, pixel analysis relies on ELA where the input format supports it.")

    if uploaded:
        try:
            preview = Image.open(io.BytesIO(uploaded.getvalue())).convert("RGB")
            st.image(preview, caption=f"{uploaded.name} · {preview.width} × {preview.height}", width=420)
        except Exception:
            st.error("This image could not be opened. Try another JPEG or PNG file.")
            return

        run = st.button("Run verification", type="primary", use_container_width=False)
        if run:
            status = st.status("Preparing image analysis…", expanded=True)
            try:
                with tempfile.TemporaryDirectory(prefix="imgdna_") as tmp:
                    image_path = save_upload(uploaded, tmp, "submitted")
                    reference_path = save_upload(reference, tmp, "reference") if reference else None
                    output_dir = Path(tmp) / "outputs"
                    status.update(label="Running verification barriers…", state="running")
                    pipeline = VerificationPipeline()
                    result = pipeline.run_with_verdict(
                        image_path=image_path,
                        reference_path=reference_path,
                        output_dir=str(output_dir),
                    )
                    output_files = (result.get("tampering_analysis", {}).get("output_images") or {})
                    output_bytes = {}
                    for key, rel in (result.get("results", {}).get("tampering_result", {}).get("evidence", {}).get("outputs") or {}).items():
                        path = output_dir / rel
                        if path.exists():
                            output_bytes[key] = path.read_bytes()
                    ai = result.get("results", {}).get("deepfake_result", {}) or {}
                    heatmap = ai.get("heatmap_png_base64")
                    heatmap_bytes = base64.b64decode(heatmap) if heatmap else None
                status.update(label="Verification complete", state="complete", expanded=False)
                st.session_state["last_result"] = {
                    "result": result,
                    "image": preview,
                    "outputs": output_bytes,
                    "heatmap": heatmap_bytes,
                    "filename": uploaded.name,
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
                }
                st.session_state.setdefault("history", []).insert(0, {
                    "time": st.session_state["last_result"]["timestamp"],
                    "file": uploaded.name,
                    "verdict": result.get("verdict", "INCONCLUSIVE"),
                })
            except Exception as exc:
                status.update(label="Verification could not be completed", state="error")
                st.exception(exc)

    saved = st.session_state.get("last_result")
    if saved:
        st.divider()
        st.markdown(f"**Latest report** · {saved['filename']} · {saved['timestamp']}")
        render_result(saved["result"], saved["image"], saved["outputs"], saved["heatmap"])
    else:
        st.markdown('<div class="imgdna-panel"><div class="imgdna-kicker">Ready for analysis</div><div class="imgdna-verdict">Upload an image to begin</div><div class="imgdna-muted">Your report will appear here with the combined verdict and supporting forensic evidence</div></div>', unsafe_allow_html=True)

    history = st.session_state.get("history", [])
    if history:
        st.divider()
        st.subheader("Recent checks")
        st.dataframe(history[:8], use_container_width=True, hide_index=True)

if __name__ == "__main__":
    main()
