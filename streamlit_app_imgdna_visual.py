from __future__ import annotations

import base64
import io
import json
import tempfile
import textwrap
from pathlib import Path

from PIL import Image
import streamlit as st

from app.services.pipeline import VerificationPipeline
from app.watermark_utils import InvisibleWatermark

ROOT = Path(__file__).resolve().parent
META_PATH = ROOT / "AI_Detector" / "model_meta.json"

st.set_page_config(
    page_title="ImgDNA | Forensic Media Intelligence",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)


def html_block(markup: str) -> None:
    """Render clean HTML without leading indentation."""
    lines = [
        line.strip()
        for line in textwrap.dedent(markup).strip().splitlines()
        if line.strip()
    ]
    st.markdown("\n".join(lines), unsafe_allow_html=True)


# ============================== THEME STYLES ==============================
DARK_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
  color-scheme: dark;
  --bg-main: #060d18;
  --card-bg: rgba(14, 28, 48, 0.90);
  --card-bg-soft: rgba(19, 37, 62, 0.72);
  --card-border: rgba(94, 163, 232, 0.20);
  --card-hover: rgba(56, 189, 248, 0.45);
  --text-main: #f1f6fc;
  --text-body: #b8c7da;
  --text-muted: #869bb3;
  --accent: #38bdf8;
  --accent-secondary: #818cf8;
  --banner-bg: linear-gradient(120deg, rgba(14, 33, 58, 0.96), rgba(26, 26, 66, 0.92));
  --banner-border: rgba(56, 189, 248, 0.25);
  --pill-bg: rgba(16, 185, 129, 0.14);
  --pill-border: rgba(16, 185, 129, 0.35);
  --pill-text: #6ee7b7;
  --tag-bg: rgba(56, 189, 248, 0.12);
  --tag-border: rgba(56, 189, 248, 0.30);
  --tag-text: #7dd3fc;
  --empty-bg: rgba(12, 25, 44, 0.55);
  --shadow-card: 0 12px 32px rgba(0, 0, 0, 0.28);
}

html, body, [class*="css"] {
  font-family: 'Inter', sans-serif;
}

.stApp {
  background:
    radial-gradient(circle at 12% 8%, rgba(56, 189, 248, 0.13), transparent 36%),
    radial-gradient(circle at 88% 14%, rgba(129, 140, 248, 0.13), transparent 36%),
    linear-gradient(180deg, #060d18 0%, #091323 100%);
  color: var(--text-main);
}

[data-testid="stHeader"] {
  background: rgba(6, 13, 24, 0.78);
  backdrop-filter: blur(12px);
}

[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #081221 0%, #060e1a 100%);
  border-right: 1px solid var(--card-border);
}

[data-testid="stSidebar"] * {
  color: #dbeafe;
}

.block-container {
  max-width: 1480px;
  padding-top: 1.5rem;
  padding-bottom: 3.5rem;
}

h1, h2, h3, h4 {
  font-family: 'Space Grotesk', sans-serif !important;
  color: var(--text-main) !important;
}

p, label, [data-testid="stMarkdownContainer"] {
  color: var(--text-body);
  overflow-wrap: anywhere;
  word-break: break-word;
}

[data-testid="stCodeBlock"] pre {
  font-family: 'JetBrains Mono', monospace !important;
  white-space: pre-wrap !important;
  overflow-wrap: anywhere !important;
  word-break: break-word !important;
  max-height: 220px;
  overflow-y: auto;
}

.stButton > button[kind="primary"] {
  background: linear-gradient(135deg, #0284c7 0%, #4f46e5 100%);
  border: 1px solid rgba(125, 211, 252, 0.45);
  color: #ffffff !important;
  font-weight: 700;
  font-size: 0.98rem;
  min-height: 48px;
  border-radius: 13px;
  box-shadow: 0 8px 24px rgba(14, 165, 233, 0.25);
  transition: all 0.2s ease;
}

.stButton > button[kind="primary"]:hover {
  transform: translateY(-2px);
  box-shadow: 0 12px 28px rgba(56, 189, 248, 0.38);
  border-color: #7dd3fc;
}

.stButton > button, .stDownloadButton > button {
  background: var(--card-bg);
  border: 1px solid var(--card-border);
  color: var(--text-main);
  border-radius: 12px;
  min-height: 44px;
  font-weight: 600;
  transition: all 0.2s ease;
}

.stButton > button:hover, .stDownloadButton > button:hover {
  border-color: var(--accent);
  color: #ffffff;
  transform: translateY(-1px);
}

[data-testid="stFileUploader"] section {
  background: var(--card-bg-soft);
  border: 1.5px dashed rgba(56, 189, 248, 0.45);
  border-radius: 16px;
  padding: 1rem;
}

[data-testid="stMetric"] {
  background: var(--card-bg);
  border: 1px solid var(--card-border);
  border-radius: 14px;
  padding: 14px 16px;
  box-shadow: 0 6px 20px rgba(0, 0, 0, 0.16);
}

[data-testid="stMetricLabel"] {
  color: var(--text-muted) !important;
  font-size: 0.8rem !important;
}

[data-testid="stMetricValue"] {
  color: var(--text-main) !important;
  font-family: 'Space Grotesk', sans-serif;
  font-size: 1.45rem !important;
}

[data-testid="stExpander"] {
  background: var(--card-bg-soft);
  border: 1px solid var(--card-border);
  border-radius: 14px;
}

hr {
  border-color: var(--card-border) !important;
}
</style>
"""

LIGHT_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
  color-scheme: light;
  --bg-main: #f3f7fc;
  --card-bg: #ffffff;
  --card-bg-soft: #f8fbff;
  --card-border: #d8e3f0;
  --card-hover: #38bdf8;
  --text-main: #0f172a;
  --text-body: #334155;
  --text-muted: #64748b;
  --accent: #0284c7;
  --accent-secondary: #4f46e5;
  --banner-bg: linear-gradient(120deg, #e6f3ff 0%, #eef2ff 55%, #f5f3ff 100%);
  --banner-border: #bae6fd;
  --pill-bg: #ecfdf5;
  --pill-border: #6ee7b7;
  --pill-text: #047857;
  --tag-bg: #e0f2fe;
  --tag-border: #bae6fd;
  --tag-text: #0369a1;
  --empty-bg: #ffffff;
  --shadow-card: 0 8px 24px rgba(15, 23, 42, 0.05);
}

html, body, [class*="css"] {
  font-family: 'Inter', sans-serif;
}

.stApp {
  background:
    radial-gradient(circle at 10% 6%, rgba(186, 230, 253, 0.45), transparent 36%),
    radial-gradient(circle at 90% 10%, rgba(221, 214, 254, 0.40), transparent 36%),
    #f3f7fc;
  color: var(--text-main);
}

[data-testid="stHeader"] {
  background: rgba(243, 247, 252, 0.86);
  backdrop-filter: blur(12px);
}

[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #eaf1fa 0%, #f4f8fd 100%);
  border-right: 1px solid var(--card-border);
}

[data-testid="stSidebar"] * {
  color: #1e293b;
}

.block-container {
  max-width: 1480px;
  padding-top: 1.5rem;
  padding-bottom: 3.5rem;
}

h1, h2, h3, h4 {
  font-family: 'Space Grotesk', sans-serif !important;
  color: var(--text-main) !important;
}

p, label, [data-testid="stMarkdownContainer"] {
  color: var(--text-body);
  overflow-wrap: anywhere;
  word-break: break-word;
}

[data-testid="stCodeBlock"] pre {
  font-family: 'JetBrains Mono', monospace !important;
  white-space: pre-wrap !important;
  overflow-wrap: anywhere !important;
  word-break: break-word !important;
  background: #f8fafc !important;
  color: #0f172a !important;
  border: 1px solid #e2e8f0;
  max-height: 220px;
  overflow-y: auto;
}

.stButton > button[kind="primary"] {
  background: linear-gradient(135deg, #0284c7 0%, #4f46e5 100%);
  border: none;
  color: #ffffff !important;
  font-weight: 700;
  font-size: 0.98rem;
  min-height: 48px;
  border-radius: 13px;
  box-shadow: 0 8px 20px rgba(2, 132, 199, 0.22);
  transition: all 0.2s ease;
}

.stButton > button[kind="primary"]:hover {
  transform: translateY(-2px);
  box-shadow: 0 12px 26px rgba(79, 70, 229, 0.28);
}

.stButton > button, .stDownloadButton > button {
  background: #ffffff;
  border: 1px solid #cbd5e1;
  color: #1e293b;
  border-radius: 12px;
  min-height: 44px;
  font-weight: 600;
  transition: all 0.2s ease;
}

.stButton > button:hover, .stDownloadButton > button:hover {
  border-color: #0284c7;
  color: #0284c7;
  background: #f8fafc;
}

[data-testid="stFileUploader"] section {
  background: #ffffff;
  border: 1.5px dashed #7dd3fc;
  border-radius: 16px;
  padding: 1rem;
}

[data-testid="stFileUploader"] section * {
  color: #334155;
}

[data-testid="stMetric"] {
  background: #ffffff;
  border: 1px solid var(--card-border);
  border-radius: 14px;
  padding: 14px 16px;
  box-shadow: 0 4px 14px rgba(15, 23, 42, 0.04);
}

[data-testid="stMetricLabel"] {
  color: var(--text-muted) !important;
  font-size: 0.8rem !important;
}

[data-testid="stMetricValue"] {
  color: #0f172a !important;
  font-family: 'Space Grotesk', sans-serif;
  font-size: 1.45rem !important;
}

[data-testid="stExpander"] {
  background: #ffffff;
  border: 1px solid var(--card-border);
  border-radius: 14px;
}

[data-testid="stAlert"] {
  border-radius: 14px;
}

hr {
  border-color: var(--card-border) !important;
}
</style>
"""

SHARED_COMPONENTS_CSS = """
<style>
.top-banner {
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 14px;
  padding: 22px 28px;
  border-radius: 20px;
  background: var(--banner-bg);
  border: 1px solid var(--banner-border);
  margin-bottom: 22px;
  box-shadow: var(--shadow-card);
}

.banner-title {
  font: 700 1.8rem 'Space Grotesk', sans-serif;
  color: var(--text-main);
  letter-spacing: -0.03em;
  margin: 0;
}

.banner-title span {
  background: linear-gradient(90deg, var(--accent), var(--accent-secondary));
  -webkit-background-clip: text;
  background-clip: text;
  color: transparent;
}

.banner-sub {
  color: var(--text-muted);
  font-size: 0.92rem;
  margin-top: 4px;
}

.status-pill {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  padding: 7px 14px;
  border-radius: 999px;
  background: var(--pill-bg);
  border: 1px solid var(--pill-border);
  color: var(--pill-text);
  font-size: 0.78rem;
  font-weight: 600;
}

.pulse-dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: currentColor;
  box-shadow: 0 0 8px currentColor;
}

.verdict-box {
  background: var(--card-bg);
  border: 1px solid var(--card-border);
  border-radius: 18px;
  padding: 22px 24px;
  margin-bottom: 16px;
  box-shadow: var(--shadow-card);
}

.verdict-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 10px;
}

.verdict-badge {
  padding: 5px 12px;
  border-radius: 999px;
  font-size: 0.74rem;
  font-weight: 700;
  letter-spacing: 0.06em;
  text-transform: uppercase;
}

.verdict-main {
  font: 700 1.85rem 'Space Grotesk', sans-serif;
  margin: 8px 0 4px;
}

.verdict-sub {
  color: var(--text-muted);
  font-size: 0.86rem;
}

.conf-bar-bg {
  width: 100%;
  height: 8px;
  background: rgba(148, 163, 184, 0.22);
  border-radius: 999px;
  overflow: hidden;
  margin-top: 14px;
}

.conf-bar-fill {
  height: 100%;
  border-radius: 999px;
  transition: width 0.5s ease;
}

.meta-strip {
  display: flex;
  gap: 10px;
  flex-wrap: wrap;
  margin: 12px 0 14px;
}

.meta-chip {
  background: var(--card-bg);
  border: 1px solid var(--card-border);
  border-radius: 10px;
  padding: 6px 12px;
  font-size: 0.78rem;
  color: var(--text-body);
}

.meta-chip b {
  color: var(--accent);
}

.section-card {
  background: var(--card-bg);
  border: 1px solid var(--card-border);
  border-radius: 16px;
  padding: 18px 20px;
  margin-bottom: 14px;
  box-shadow: var(--shadow-card);
  transition: border-color 0.2s ease, transform 0.2s ease;
}

.section-card:hover {
  border-color: var(--card-hover);
}

.info-card-tall {
  height: 100%;
  min-height: 210px;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
}

.card-kicker {
  color: var(--accent);
  font-size: 0.72rem;
  font-weight: 700;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  margin-bottom: 6px;
}

.report-tag {
  display: inline-block;
  width: fit-content;
  background: var(--tag-bg);
  border: 1px solid var(--tag-border);
  color: var(--tag-text);
  padding: 4px 11px;
  border-radius: 999px;
  font-size: 0.72rem;
  font-weight: 700;
  letter-spacing: 0.06em;
  margin-top: 10px;
}

.empty-state {
  text-align: center;
  padding: 64px 28px;
  border-radius: 20px;
  border: 1.5px dashed var(--card-border);
  background: var(--empty-bg);
  box-shadow: var(--shadow-card);
}

.empty-state h3, .empty-state h4 {
  color: var(--text-main) !important;
  margin-bottom: 8px;
}

.empty-state p {
  color: var(--text-muted);
  max-width: 520px;
  margin: 0 auto;
  font-size: 0.92rem;
  line-height: 1.6;
}
</style>
"""


def apply_theme(theme: str) -> None:
    html_block(DARK_CSS if theme == "Dark" else LIGHT_CSS)
    html_block(SHARED_COMPONENTS_CSS)


# ============================== HELPERS ==============================
def read_model_meta() -> dict:
    try:
        return json.loads(META_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def verdict_style(verdict: str, theme: str = "Dark") -> tuple[str, str, str]:
    is_dark = theme == "Dark"
    palette = {
        "AUTHENTIC": (
            "#10b981" if is_dark else "#059669",
            "rgba(16,185,129,0.16)" if is_dark else "#d1fae5",
            "Authentic Media",
        ),
        "AI_GENERATED": (
            "#f59e0b" if is_dark else "#d97706",
            "rgba(245,158,11,0.16)" if is_dark else "#fef3c7",
            "AI-Generated Signal",
        ),
        "TAMPERED": (
            "#ef4444" if is_dark else "#dc2626",
            "rgba(239,68,68,0.16)" if is_dark else "#fee2e2",
            "Manipulation / Tampering Detected",
        ),
        "INCONCLUSIVE": (
            "#94a3b8" if is_dark else "#475569",
            "rgba(148,163,184,0.16)" if is_dark else "#e2e8f0",
            "Inconclusive Evidence",
        ),
    }
    return palette.get(
        verdict,
        (
            "#94a3b8" if is_dark else "#475569",
            "rgba(148,163,184,0.16)" if is_dark else "#e2e8f0",
            verdict.replace("_", " ").title(),
        ),
    )


def save_upload(uploaded, folder: str, suffix: str) -> str:
    path = Path(folder) / f"{suffix}_{Path(uploaded.name).name}"
    path.write_bytes(uploaded.getvalue())
    return str(path)


@st.cache_resource
def get_pipeline() -> VerificationPipeline:
    return VerificationPipeline()


# ============================== RIGHT-SIDE RESULTS ==============================
def render_analysis_panel(
    result: dict,
    outputs: dict,
    heatmap_bytes: bytes | None,
    theme: str,
) -> None:
    raw_verdict = result.get("verdict", "INCONCLUSIVE")
    verdict = (
        str(raw_verdict.get("verdict") or "INCONCLUSIVE")
        if isinstance(raw_verdict, dict)
        else str(raw_verdict or "INCONCLUSIVE")
    )
    color, bg_badge, label = verdict_style(verdict, theme)

    confidence = result.get("confidence_score")
    conf_pct = (
        max(0, min(100, int(round(confidence * 100))))
        if isinstance(confidence, (int, float))
        else 0
    )
    conf_display = f"{confidence:.0%}" if isinstance(confidence, (int, float)) else "Not assigned"

    tamper = result.get("results", {}).get("tampering_result", {}) or {}
    ai = result.get("results", {}).get("deepfake_result", {}) or {}
    wm = result.get("results", {}).get("watermark_result", {}) or {}

    flagged_regions_count = (
        tamper.get("region_count")
        if tamper.get("region_count") is not None
        else result.get("tampering_analysis", {}).get("region_count", 0)
    )

    # 1. Verdict Banner
    html_block(
        f"""
        <div class="verdict-box" style="border-left: 5px solid {color};">
            <div class="verdict-header">
                <span class="card-kicker" style="margin:0;">COMBINED ASSESSMENT · FORENSIC VERDICT</span>
                <span class="verdict-badge" style="color:{color}; background:{bg_badge}; border:1px solid {color}55;">
                    {verdict}
                </span>
            </div>
            <div class="verdict-main" style="color:{color};">{label}</div>
            <div class="verdict-sub">
                Confidence Index: <b>{conf_display}</b> · Combined evidence from watermark, AI detection and pixel-level analysis.
            </div>
            <div class="conf-bar-bg">
                <div class="conf-bar-fill" style="width:{conf_pct}%; background:{color};"></div>
            </div>
        </div>
        """
    )

    if confidence is not None:
        st.caption("The confidence score is rule-based, not a calibrated probability.")

    # 2. Barrier Summary Metrics
    m1, m2, m3 = st.columns(3)
    m1.metric("Watermark", str(wm.get("status", "N/A")).replace("_", " ").title())
    m2.metric("AI Detector", str(ai.get("label") or "N/A").title())
    m3.metric("Flagged Regions", flagged_regions_count)

    # 3. Assessment Summary & Conflicts (Right below verdict)
    html_block(
        """
        <div class="section-card" style="padding-bottom: 10px;">
            <div class="card-kicker">ASSESSMENT SUMMARY & EXPLANATION</div>
        </div>
        """
    )
    reasons = result.get("reasons", [])
    if reasons:
        for reason in reasons:
            st.markdown(f"- {reason}")
    else:
        st.caption("No additional summary reasons were returned.")

    if result.get("conflicts"):
        st.warning("The verification barriers reported conflicting evidence:")
        for conflict in result["conflicts"]:
            st.caption(f"• {conflict}")

    st.divider()

    # 4. Detailed Evidence Tabs
    tabs = st.tabs([
        "🔬 Tampering & ELA",
        "🧠 AI Detector",
        "💧 Watermark",
    ])

    # Tab 1: Tampering
    with tabs[0]:
        evidence = tamper.get("evidence", {}) or {}
        c1, c2, c3 = st.columns(3)
        c1.metric("Pixel Analysis", str(tamper.get("status", "unavailable")).replace("_", " ").title())
        ela_score = tamper.get("ela_score")
        c2.metric("ELA Score", f"{ela_score:.3f}" if isinstance(ela_score, (int, float)) else "—")
        area = tamper.get("flagged_area_fraction")
        c3.metric("Changed Image Area", f"{area:.1%}" if isinstance(area, (int, float)) else "—")

        if evidence.get("note"):
            st.info(evidence["note"])

        if evidence.get("comparison"):
            comp = evidence["comparison"]
            x, y, z = st.columns(3)
            x.metric("Reference Similarity (SSIM)", f'{comp.get("ssim", 0):.3f}')
            y.metric("Hash Similarity", f'{comp.get("hash_similarity", 0):.1%}')
            z.metric("Changed Fraction", f'{comp.get("changed_fraction", 0):.1%}')

        if outputs:
            st.markdown("**Forensic Visual Maps**")
            img_cols = st.columns(len(outputs))
            names = {
                "overlay": "Region overlay",
                "ela_map": "ELA map",
                "heatmap": "Difference heat map",
            }
            for col, (key, data) in zip(img_cols, outputs.items()):
                with col:
                    st.caption(names.get(key, key.replace("_", " ").title()))
                    st.image(data, use_container_width=True)

        regions = evidence.get("tampered_regions", []) or []
        if regions:
            st.markdown("**Flagged regions**")
            st.dataframe(
                [
                    {
                        "Region": f"#{r.get('id')}",
                        "Score": r.get("score"),
                        "Severity": str(r.get("severity", "")).upper(),
                        "Position": f'{r.get("nx", 0):.0%}, {r.get("ny", 0):.0%}',
                    }
                    for r in regions
                ],
                use_container_width=True,
                hide_index=True,
            )
        elif tamper.get("status") == "clean":
            st.success(
                "No differences from the supplied reference were identified."
                if evidence.get("comparison")
                else "No strong ELA outliers were identified."
            )

    # Tab 2: AI Detector
    with tabs[1]:
        x, y, z = st.columns(3)
        x.metric("Model Label", str(ai.get("label") or "Unavailable").title())
        score = ai.get("score")
        y.metric("Manipulation Score", f"{score:.3f}" if isinstance(score, (int, float)) else "—")
        z.metric("Model", "EfficientNet-B4")

        if ai.get("error"):
            st.error(ai["error"])

        if heatmap_bytes:
            st.caption("Grad-CAM visualization for a non-real model label")
            st.image(heatmap_bytes, use_container_width=True)

        st.info(
            "The model metadata identifies Celeb-DF v2 as its training dataset. "
            "Its score is uncalibrated and is not a probability; "
            'a "real" label does not prove authenticity.'
        )

    # Tab 3: Watermark
    with tabs[2]:
        x, y = st.columns(2)
        x.metric("Watermark Status", str(wm.get("status", "unavailable")).replace("_", " ").title())
        y.metric(
            "Payload Match",
            "Matched"
            if wm.get("payload_matched") is True
            else "Not matched"
            if wm.get("payload_matched") is False
            else "Not checked",
        )

        if wm.get("payload"):
            st.markdown("**Extracted Verified Payload**")
            st.code(wm["payload"], language="text")

        st.caption(
            "A watermark that is not found may never have been embedded, "
            "or may have been lost through compression or editing."
        )


# ============================== PAGE 1: VERIFY IMAGE ==============================
def render_verify_page(theme: str) -> None:
    left_col, right_col = st.columns([0.92, 1.18], gap="large")

    with left_col:
        html_block('<div class="card-kicker">STEP 1 · UPLOAD & CONFIGURE</div>')
        uploaded_file = st.file_uploader(
            "Suspect image (PNG, JPG, JPEG, WEBP)",
            type=["png", "jpg", "jpeg", "webp"],
            key="suspect_image",
        )

        if uploaded_file is not None:
            file_bytes = uploaded_file.getvalue()
            pil_raw = Image.open(io.BytesIO(file_bytes))
            img_format = pil_raw.format or "IMG"
            original_image = pil_raw.convert("RGB")
            size_kb = len(file_bytes) / 1024

            # Primary Button appears immediately right below the uploader
            run_clicked = st.button(
                "🔍 Run Forensic Verification",
                type="primary",
                use_container_width=True,
                key="run_verify_btn",
            )

            html_block(
                f"""
                <div class="meta-strip">
                    <div class="meta-chip">Format: <b>{img_format}</b></div>
                    <div class="meta-chip">Dimensions: <b>{original_image.width:,} × {original_image.height:,}</b></div>
                    <div class="meta-chip">Size: <b>{size_kb:.1f} KB</b></div>
                </div>
                """
            )

            with st.expander("⚙️ Optional verification inputs (reference image & watermark payload)", expanded=False):
                reference_file = st.file_uploader(
                    "Original reference image (optional)",
                    type=["png", "jpg", "jpeg", "webp"],
                    key="reference_image",
                )
                expected_payload = st.text_input(
                    "Expected watermark payload (optional)",
                    placeholder="e.g. ImgDNA-user123-2026",
                    key="expected_payload_input",
                )

            st.image(original_image, caption="Submitted image", use_container_width=True)

            if run_clicked:
                with st.spinner("Running multi-layer forensic verification..."):
                    try:
                        pipeline = get_pipeline()
                        with tempfile.TemporaryDirectory() as tmpdir:
                            suspect_path = save_upload(uploaded_file, tmpdir, "suspect")
                            ref_path = (
                                save_upload(reference_file, tmpdir, "reference")
                                if reference_file is not None
                                else None
                            )

                            visual_output_dir = Path(tmpdir) / "visual_outputs"
                            visual_output_dir.mkdir(parents=True, exist_ok=True)

                            result = pipeline.run_with_verdict(
                                image_path=suspect_path,
                                reference_path=ref_path,
                                output_dir=str(visual_output_dir),
                                expected_payload=expected_payload.strip() or None,
                            )

                            tamper_result = (
                                result.get("results", {}).get("tampering_result", {}) or {}
                            )
                            evidence = tamper_result.get("evidence", {}) or {}
                            generated_files = evidence.get("outputs", {}) or {}

                            outputs = {}
                            for key, filename in generated_files.items():
                                img_p = visual_output_dir / filename
                                if img_p.is_file():
                                    outputs[key] = img_p.read_bytes()

                            ai_result = (
                                result.get("results", {}).get("deepfake_result", {}) or {}
                            )
                            heatmap_b64 = ai_result.get("heatmap_png_base64")
                            heatmap_bytes = (
                                base64.b64decode(heatmap_b64) if heatmap_b64 else None
                            )

                            st.session_state["last_verification"] = {
                                "file_id": f"{uploaded_file.name}_{len(file_bytes)}",
                                "result": result,
                                "outputs": outputs,
                                "heatmap_bytes": heatmap_bytes,
                            }
                    except Exception as exc:
                        st.error(f"Verification failed: {exc}")
        else:
            st.info("Upload an image on the left to start multi-layer forensic verification.")

    with right_col:
        html_block('<div class="card-kicker">STEP 2 · FORENSIC REPORT & EVIDENCE</div>')
        saved = st.session_state.get("last_verification")
        current_id = (
            f"{uploaded_file.name}_{len(uploaded_file.getvalue())}"
            if uploaded_file is not None
            else None
        )

        if saved and saved.get("file_id") == current_id:
            render_analysis_panel(
                result=saved["result"],
                outputs=saved["outputs"],
                heatmap_bytes=saved["heatmap_bytes"],
                theme=theme,
            )
        else:
            html_block(
                """
                <div class="empty-state">
                    <div style="font-size:2.6rem; margin-bottom:10px;">🛡️</div>
                    <h3>Ready for Forensic Inspection</h3>
                    <p>
                        Upload an image and click <b>Run Forensic Verification</b>.
                        The combined verdict, confidence score, explanation, and visual
                        forensic maps will appear directly in this workspace.
                    </p>
                </div>
                """
            )


# ============================== PAGE 2: WATERMARK STUDIO (LSB) ==============================
def render_watermark_studio() -> None:
    st.subheader("💧 Invisible Watermark Studio (LSB + CRC32)")
    st.caption(
        "Embed tamper-evident payloads into images using Least Significant Bit steganography with CRC32 integrity checks, or extract payloads from existing PNGs."
    )

    embed_col, extract_col = st.columns(2, gap="large")

    # Left: Embed Watermark
    with embed_col:
        html_block(
            """
            <div class="section-card">
                <div class="card-kicker">EMBED WATERMARK</div>
                <h4 style="margin:0;">Sign an Image with ImgDNA</h4>
            </div>
            """
        )
        wm_source = st.file_uploader(
            "Select image to watermark",
            type=["png", "jpg", "jpeg", "webp"],
            key="studio_wm_source",
        )

        raw_payload = st.text_input(
            "Watermark payload",
            value="ImgDNA-user123-2026",
            help="Automatically prefixed with 'ImgDNA-' so the verification pipeline recognizes it.",
            key="studio_wm_payload",
        )

        if wm_source is not None:
            src_img = Image.open(wm_source).convert("RGB")
            st.image(src_img, caption=f"Source Image ({src_img.width:,} × {src_img.height:,})", use_container_width=True)

            if st.button("✨ Embed Watermark & Generate PNG", type="primary", use_container_width=True, key="studio_embed_btn"):
                clean_payload = raw_payload.strip()
                if not clean_payload:
                    st.warning("Please enter a watermark payload first.")
                else:
                    if not clean_payload.startswith("ImgDNA-"):
                        clean_payload = f"ImgDNA-{clean_payload}"
                        st.info(f"Prefix added automatically: `{clean_payload}`")

                    try:
                        embedder = InvisibleWatermark()
                        with tempfile.TemporaryDirectory() as tmpdir:
                            src_path = save_upload(wm_source, tmpdir, "wm_in")
                            out_path = str(Path(tmpdir) / "signed_output.png")
                            embedder.embed_watermark(
                                image_path=src_path,
                                watermark_text=clean_payload,
                                output_path=out_path,
                            )
                            st.session_state["studio_signed_bytes"] = Path(out_path).read_bytes()
                            st.session_state["studio_signed_name"] = f"{Path(wm_source.name).stem}_imgdna.png"
                            st.session_state["studio_signed_payload"] = clean_payload
                        st.success("Watermark embedded successfully with CRC32 checksum! Download the lossless PNG below.")
                    except Exception as exc:
                        st.error(f"Embedding failed: {exc}")

        if "studio_signed_bytes" in st.session_state:
            st.download_button(
                label=f"⬇️ Download Watermarked PNG ({st.session_state.get('studio_signed_name', 'watermarked.png')})",
                data=st.session_state["studio_signed_bytes"],
                file_name=st.session_state.get("studio_signed_name", "watermarked.png"),
                mime="image/png",
                use_container_width=True,
                key="studio_download_btn",
            )
            st.caption(
                f"Embedded Payload: `{st.session_state.get('studio_signed_payload')}` · Keep file as PNG (JPEG compression alters LSB bits)."
            )

    # Right: Extract & Verify Watermark
    with extract_col:
        html_block(
            """
            <div class="section-card">
                <div class="card-kicker">EXTRACT & VERIFY</div>
                <h4 style="margin:0;">Inspect Watermark Payload</h4>
            </div>
            """
        )
        inspect_file = st.file_uploader(
            "Upload PNG image to inspect watermark",
            type=["png", "jpg", "jpeg", "webp"],
            key="studio_inspect_file",
        )

        if inspect_file is not None:
            ins_img = Image.open(inspect_file).convert("RGB")
            st.image(ins_img, caption="Image Under Inspection", use_container_width=True)

            if st.button("🔎 Extract Watermark", type="primary", use_container_width=True, key="studio_extract_btn"):
                try:
                    extractor = InvisibleWatermark()
                    with tempfile.TemporaryDirectory() as tmpdir:
                        ins_path = save_upload(inspect_file, tmpdir, "wm_check")
                        extracted = extractor.extract_watermark(ins_path)

                    if extracted:
                        st.success("Valid ImgDNA Watermark Found (CRC32 Verified)")
                        st.code(extracted, language="text")
                    else:
                        st.warning("No valid watermark found (image is unsigned, corrupted, or was re-compressed as JPEG).")
                except Exception as exc:
                    st.error(f"Extraction failed: {exc}")
        else:
            html_block(
                """
                <div class="empty-state" style="padding:45px 20px; margin-top:12px;">
                    <div style="font-size:2rem; margin-bottom:8px;">🧬</div>
                    <h4>Instant LSB Decoder</h4>
                    <p>Upload any signed PNG image here to verify that its hidden payload and CRC32 checksum are intact.</p>
                </div>
                """
            )


# ============================== PAGE 3: MODEL INFORMATION (FULL DETAILS) ==============================
def render_model_information() -> None:
    meta = read_model_meta()

    html_block('<div class="card-kicker">SYSTEM REFERENCE · UNDER THE HOOD</div>')
    st.title("Model information")
    st.caption("A closer look at the technologies that help ImgDNA inspect image authenticity.")

    html_block(
        """
        <div class="top-banner" style="margin-top:12px;">
            <div>
                <div style="font-size:1.6rem; margin-bottom:6px;">🧬 &nbsp; 🔍</div>
                <h2 style="margin:0 0 6px; font-size:1.45rem;">One image. Multiple verification layers.</h2>
                <div class="banner-sub" style="max-width:850px;">
                    ImgDNA combines independent forensic signals instead of relying
                    on a single model. Each layer examines a different aspect of
                    the submitted image, then the system combines the available evidence.
                </div>
            </div>
        </div>
        """
    )

    st.subheader("AI / deepfake detector")
    html_block(
        """
        <div class="section-card">
            <div class="card-kicker">IMAGE CLASSIFICATION MODEL</div>
            <div style="font-size:2rem; margin:6px 0;">🧠</div>
            <h3 style="margin:0 0 6px;">EfficientNet-B4</h3>
            <p style="margin:0;">
                A convolutional neural network architecture used here to
                analyze visual patterns across the input image and generate Grad-CAM attribution maps.
            </p>
        </div>
        """
    )

    a, b, c = st.columns(3)
    a.metric("Training dataset", meta.get("dataset", "Celeb-DF v2"))
    b.metric("Input size", f'{meta.get("input_size", 380)} px')
    c.metric("Architecture", "EfficientNet-B4")

    st.info(
        meta.get(
            "score_note",
            "The model score is uncalibrated and should not be interpreted as a probability.",
        )
    )

    st.subheader("The three verification barriers")
    cards = [
        (
            "🛡️",
            "01 · WATERMARK",
            "Invisible watermark",
            "Checks whether an ImgDNA watermark payload (LSB + CRC32 checksum) can be detected and whether its payload matches.",
            "Identity signal",
        ),
        (
            "🧠",
            "02 · AI DETECTION",
            "Deepfake detector",
            "Uses EfficientNet-B4 to classify visual patterns associated with the model's learned classes.",
            "Learned visual patterns",
        ),
        (
            "🔬",
            "03 · PIXEL FORENSICS",
            "Tampering analysis",
            "Uses Error Level Analysis (ELA) and, when a reference is supplied, RANSAC-aligned SSIM image comparison.",
            "Pixel-level evidence",
        ),
    ]

    cols = st.columns(3)
    for col, (icon, tag, title, desc, footer) in zip(cols, cards):
        with col:
            html_block(
                f"""
                <div class="section-card info-card-tall">
                    <div>
                        <div style="font-size:1.9rem; margin-bottom:6px;">{icon}</div>
                        <div class="card-kicker">{tag}</div>
                        <h4 style="margin:4px 0 8px;">{title}</h4>
                        <p style="font-size:0.88rem; margin:0;">{desc}</p>
                    </div>
                    <div class="report-tag">{footer}</div>
                </div>
                """
            )

    st.subheader("How the evidence is combined")
    html_block(
        """
        <div class="section-card">
            <div style="font-size:1.5rem; margin-bottom:4px;">⚙️</div>
            <h4 style="margin:0 0 6px;">Rule-based evidence fusion</h4>
            <p style="margin:0;">
                The final verdict is produced by combining the outputs of
                the available verification layers. A disagreement between
                layers may lead to an inconclusive result rather than
                forcing a confident decision.
            </p>
            <div class="report-tag">WATERMARK + AI MODEL + PIXEL ANALYSIS</div>
        </div>
        """
    )

    st.subheader("How to interpret the verdict")
    verdicts = st.columns(4)
    verdict_info = [
        (
            "🟢",
            "AUTHENTIC",
            "Evidence supports the image being authentic; this is not an absolute guarantee.",
        ),
        (
            "🟠",
            "AI GENERATED",
            "The AI detector returned a signal associated with its learned generated/manipulated class.",
        ),
        (
            "🔴",
            "TAMPERED",
            "Pixel-level analysis found evidence that may indicate image changes.",
        ),
        (
            "⚪",
            "INCONCLUSIVE",
            "Available signals are missing, weak, or conflicting.",
        ),
    ]

    for col, (icon, title, desc) in zip(verdicts, verdict_info):
        with col:
            html_block(
                f"""
                <div class="section-card info-card-tall" style="min-height:175px;">
                    <div>
                        <div style="font-size:1.5rem; margin-bottom:6px;">{icon}</div>
                        <div class="card-kicker">{title}</div>
                        <p style="font-size:0.88rem; margin:6px 0 0;">{desc}</p>
                    </div>
                </div>
                """
            )

    st.warning(
        "Important limitations: a model score is not a calibrated probability. "
        "A 'real' model label does not prove authenticity, and a missing watermark "
        "does not prove that an image was edited. Results should be interpreted "
        "as supporting forensic signals."
    )


# ============================== MAIN ENTRY ==============================
def main() -> None:
    with st.sidebar:
        html_block(
            """
            <div style="display:flex; align-items:center; gap:10px; padding:6px 0 14px;">
                <span style="font-size:1.85rem;">🧬</span>
                <div>
                    <div style="font:700 1.4rem 'Space Grotesk',sans-serif; letter-spacing:-0.04em;">
                        Img<span style="color:#0284c7;">DNA</span>
                    </div>
                    <div style="font-size:0.72rem; opacity:0.75; letter-spacing:0.06em;">FORENSIC MEDIA SUITE</div>
                </div>
            </div>
            """
        )

        page = st.radio(
            "WORKSPACE",
            [
                "🔍 Verify Image",
                "💧 Watermark Studio (LSB)",
                "⚙️ Model Information",
            ],
        )

        st.markdown("---")
        theme = st.radio("Appearance", ["Dark", "Light"], horizontal=True, index=0)
        st.markdown("---")
        html_block('<div class="status-pill"><span class="pulse-dot"></span> Engine Ready · v2.1</div>')

    apply_theme(theme)

    html_block(
        """
        <div class="top-banner">
            <div>
                <h1 class="banner-title">Img<span>DNA</span> Forensic Verification</h1>
                <div class="banner-sub">Detect manipulation · Verify authenticity · Watermark Provenance, AI Detection & Pixel Forensics</div>
            </div>
            <div class="status-pill"><span class="pulse-dot"></span> Multi-Layer Pipeline Active</div>
        </div>
        """
    )

    if page == "🔍 Verify Image":
        render_verify_page(theme)
    elif page == "💧 Watermark Studio (LSB)":
        render_watermark_studio()
    else:
        render_model_information()


if __name__ == "__main__":
    main()
