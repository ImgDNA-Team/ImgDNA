from __future__ import annotations

import base64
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
    page_title="ImgDNA | Image Intelligence",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)


def html_block(markup: str) -> None:
    """Render HTML without leading indentation so Markdown does not treat it as code."""
    lines = [
        line.strip()
        for line in textwrap.dedent(markup).strip().splitlines()
        if line.strip()
    ]
    st.markdown("\n".join(lines), unsafe_allow_html=True)


# ============================== DARK THEME ==============================
DARK_CSS = """
<style>
@import url('https://fonts.googleapis.com/css?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@400;500;600;700&display=swap');

:root {
  color-scheme: dark;
  --line: rgba(111,165,220,.2);
  --text: #edf6ff;
  --muted: #91a9c3;
  --cyan: #48d9f5;
}

html, body, [class*="css"] {
  font-family: 'DM Sans', sans-serif;
}

.stApp {
  background:
    radial-gradient(ellipse at 12% 8%, rgba(39,112,190,.2), transparent 34%),
    radial-gradient(ellipse at 88% 18%, rgba(111,71,208,.15), transparent 30%),
    linear-gradient(135deg, #07111f, #091827 52%, #07111f);
  color: var(--text);
}

.stApp:before {
  content: "";
  position: fixed;
  inset: 0;
  pointer-events: none;
  z-index: 0;
  opacity: .15;
  background-image:
    linear-gradient(rgba(91,160,220,.055) 1px, transparent 1px),
    linear-gradient(90deg, rgba(91,160,220,.055) 1px, transparent 1px);
  background-size: 46px 46px;
}

[data-testid="stHeader"] {
  background: rgba(7,17,31,.72);
}

[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #0d1d30,#0a1727);
  border-right: 1px solid var(--line);
}

[data-testid="stSidebar"] * {
  color: #d9eaff;
}

.block-container {
  max-width: 1480px;
  padding-top: 2rem;
  padding-bottom: 4rem;
  position: relative;
  z-index: 1;
}

h1,h2,h3,h4 {
  color: var(--text) !important;
  font-family: 'Space Grotesk', sans-serif !important;
}

p, label, [data-testid="stMarkdownContainer"] {
  color: #b2c4d9;
}

[data-testid="stMetric"] {
  background: linear-gradient(145deg, rgba(19,42,67,.96), rgba(12,28,47,.96));
  border: 1px solid var(--line);
  border-radius: 17px;
  padding: 17px 19px;
  box-shadow: 0 8px 28px #0002;
  transition: .2s;
}

[data-testid="stMetric"]:hover {
  transform: translateY(-3px);
  border-color: rgba(72,217,245,.55);
}

[data-testid="stMetricLabel"] {
  color: #91a9c3 !important;
}

[data-testid="stMetricValue"] {
  color: #f1f8ff !important;
  font-family: 'Space Grotesk', sans-serif;
}

.stButton>button,
.stDownloadButton>button {
  border-radius: 12px;
  border: 1px solid rgba(105,166,225,.32);
  min-height: 44px;
  font-weight: 700;
  color: #eaf7ff;
  background: rgba(23,48,75,.9);
  transition: .2s;
}

.stButton>button:hover,
.stDownloadButton>button:hover {
  transform: translateY(-2px);
  border-color: var(--cyan);
  box-shadow: 0 0 22px #48d9f52e;
  color: white;
}

.stButton>button[kind="primary"] {
  background: linear-gradient(100deg, #2469d8, #397fe9 55%, #5b72ef);
  border: 1px solid #6fb1ff;
  color: white;
}

[data-testid="stFileUploader"] section {
  background: rgba(15,35,57,.85);
  border: 1px dashed rgba(72,217,245,.5);
  border-radius: 17px;
}

[data-testid="stAlert"],
[data-testid="stExpander"] {
  border-radius: 14px;
}

[data-testid="stExpander"] {
  border: 1px solid var(--line);
  background: #0e1d31a6;
}

hr {
  border-color: var(--line) !important;
}

.imgdna-kicker {
  color: #48d9f5;
  font-size: .74rem;
  font-weight: 700;
  letter-spacing: .16em;
  text-transform: uppercase;
  margin-bottom: .55rem;
}

.imgdna-subtitle {
  color: #9bb1ca;
  font-size: 1.02rem;
  line-height: 1.6;
}

.brand-lockup {
  display: flex;
  align-items: center;
  gap: 12px;
  padding: 8px 4px 16px;
}

.brand-mark {
  width: 54px;
  height: 54px;
  filter: drop-shadow(0 0 13px #9a68ff8c);
}

.brand-word {
  font: 800 1.55rem 'Space Grotesk', sans-serif;
  letter-spacing: -.07em;
  color: #f5f7ff;
}

.brand-word span {
  color: #a879ff;
}

.hero {
  position: relative;
  overflow: hidden;
  padding: 30px 32px;
  border-radius: 23px;
  border: 1px solid #5ca4e640;
  background: linear-gradient(115deg, #11304eee, #101e39e8 62%, #272353c7);
  box-shadow: 0 18px 55px #0003;
  animation: riseIn .6s ease both;
}

.hero-layout {
  display: grid;
  grid-template-columns: 1.12fr .88fr;
  align-items: center;
  gap: 10px;
}

.hero-title {
  color: #f3f9ff;
  font: 700 clamp(2.8rem,5.8vw, 5.3rem) 'Space Grotesk', sans-serif;
  line-height: 1.08;
  letter-spacing: -.075em;
  margin: 0 0 12px;
}

.hero-title span {
  background: linear-gradient(90deg, #f4fbff, #62e4f7 52%, #a99aff);
  -webkit-background-clip: text;
  background-clip: text;
  color: transparent;
}

.hero-copy {
  color: #a9bfd7;
  font-size: 1rem;
  max-width: 720px;
  line-height: 1.65;
}

.hero-chip {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  margin-top: 18px;
  border: 1px solid #48d9f540;
  border-radius: 100px;
  padding: 7px 12px;
  background: #0513225c;
  color: #b9f4ff;
  font-size: .78rem;
}

.pulse-dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: #55e7b1;
  box-shadow: 0 0 12px #55e7b1;
  display: inline-block;
  animation: blink 1.7s infinite;
}

.hero-art {
  min-height: 240px;
  display: flex;
  align-items: center;
  justify-content: center;
}

.hero-art svg {
  width: 100%;
  max-width: 460px;
  height: auto;
  filter: drop-shadow(0 12px 28px #5b53ff40);
}

.feature-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0,1fr));
  gap: 13px;
  margin: 22px 0 28px;
}

.feature-tile {
  min-height: 128px;
  padding: 17px 16px;
  border: 1px solid #8975ff45;
  border-radius: 17px;
  background: linear-gradient(145deg, #1d1e4fdc, #0b1b35e8);
  box-shadow: 0 10px 28px #0002;
  transition: .25s;
}

.feature-tile:hover {
  transform: translateY(-5px);
  border-color: #8d73ff;
}

.feature-icon {
  width: 38px;
  height: 38px;
  margin-bottom: 10px;
  color: #8c75ff;
  font-size: 1.8rem;
}

.feature-name {
  color: #f2f4ff;
  font: 700 1rem 'Space Grotesk', sans-serif;
  margin-bottom: 4px;
}

.feature-desc {
  color: #9baed0;
  font-size: .78rem;
  line-height: 1.45;
}

.upload-heading {
  display: flex;
  align-items: center;
  gap: 12px;
  margin: 8px 0 10px;
}

.upload-cloud {
  width: 46px;
  height: 46px;
  color: #9b70ff;
  font-size: 2.5rem;
}

.glass-card {
  background: linear-gradient(145deg, rgba(17,39,63,.9), rgba(11,27,46,.9));
  border: 1px solid var(--line);
  border-radius: 18px;
  padding: 21px 22px;
  box-shadow: 0 12px 35px #0002;
  transition: .2s;
}

.glass-card:hover {
  transform: translateY(-2px);
  border-color: #48d9f566;
}

.card-label {
  color: #86a5c5;
  font-size: .74rem;
  font-weight: 700;
  letter-spacing: .13em;
  text-transform: uppercase;
}

.verdict-title {
  color: #f2f8ff;
  font: 700 1.65rem 'Space Grotesk', sans-serif;
  margin: 5px 0;
}

.muted {
  color: #8fa8c2;
  font-size: .88rem;
  line-height: 1.55;
}

.section-heading {
  color: #edf6ff;
  font: 700 1.25rem 'Space Grotesk', sans-serif;
  margin: 1rem 0 .5rem;
}

.scan-line {
  height: 3px;
  width: 100%;
  border-radius: 10px;
  background: linear-gradient(90deg, transparent, #4bdcf5, #6d8dff, transparent);
  background-size: 200% 100%;
  animation: scan 2.1s linear infinite;
  margin: 10px 0 16px;
}

.report-tag {
  display: inline-block;
  border: 1px solid #48d9f53d;
  background: #48d9f512;
  color: #9defff;
  padding: 5px 10px;
  border-radius: 100px;
  font-size: .73rem;
  font-weight: 700;
  letter-spacing: .08em;
}

.info-hero {
  padding: 25px;
  border: 1px solid #8c7aff55;
  border-radius: 20px;
  background: linear-gradient(115deg, #172e50, #24204d);
  margin: 14px 0 20px;
}

.info-icon {
  font-size: 2rem;
  margin-bottom: 8px;
}

.info-card {
  height: 100%;
  min-height: 180px;
}

.info-card h3 {
  font-size: 1.08rem !important;
  margin: .4rem 0;
}

.info-card p {
  font-size: .88rem;
  line-height: 1.55;
}

@keyframes riseIn {
  from {opacity:0;transform: translateY(13px)}
  to {opacity:1; transform: translateY(0)}
}

@keyframes blink {
  50% {opacity:.35}
}

@keyframes scan {
  from {background-position: 100% 0}
  to {background-position:-100% 0}
}

@media (max-width:850px) {
  .hero-layout {grid-template-columns:1fr}
  .hero-art {min-height:180px}
  .feature-grid {grid-template-columns: repeat(2,minmax(0,1fr))}
}

@media (max-width: 520px) {
  .feature-grid {grid-template-columns:1fr}
}

@media(prefers-reduced-motion: reduce) {
  *,*:before,*:after {
    animation-duration:.01ms!important;
    transition-duration:.01ms!important;
  }
}
</style>
"""

# ============================== LIGHT THEME ==============================
LIGHT_CSS = """
<style>
@import url('https://fonts.googleapis.com/css?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@400;500;600;700&display=swap');

:root {
  color-scheme: light;
}

html, body, [class*="css"] {
  font-family: 'DM Sans', sans-serif;
}

.stApp {
  background:
    radial-gradient(ellipse at 10% 5%, #dceeff 0, transparent 36%),
    radial-gradient(ellipse at 90% 10%, #eee7ff 0, transparent 30%),
    #f3f7fc;
  color: #172b43;
}

.stApp:before {
  content: "";
  position: fixed;
  inset: 0;
  pointer-events: none;
  z-index: 0;
  opacity: .35;
  background-image:
    linear-gradient(#6d91b012 1px, transparent 1px),
    linear-gradient(90deg, #6d91b012 1px, transparent 1px);
  background-size: 46px 46px;
}

[data-testid="stHeader"] {
  background: #f3f7fcef;
}

[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #e8f0fa, #f5f8fc);
  border-right: 1px solid #d4e0ed;
}

[data-testid="stSidebar"] * {
  color: #203852;
}

.block-container {
  max-width: 1480px;
  padding-top: 2rem;
  padding-bottom: 4rem;
  position: relative;
  z-index: 1;
}

h1,h2,h3,h4 {
  color: #172b43 !important;
  font-family: 'Space Grotesk', sans-serif !important;
}

p, label, [data-testid="stMarkdownContainer"] {
  color: #52677f;
}

[data-testid="stMetric"] {
  background: #fff;
  border: 1px solid #dce6f1;
  border-radius: 16px;
  padding: 17px 19px;
  box-shadow: 0 7px 22px #1f416410;
}

[data-testid="stMetricLabel"] {
  color: #647b94 !important;
}

[data-testid="stMetricValue"] {
  color: #14243a !important;
  font-family: 'Space Grotesk', sans-serif;
}

[data-testid="stMetricDelta"] {
  color: #52677f !important;
}

.stButton>button,
.stDownloadButton>button {
  background: #fff;
  color: #203852;
  border: 1px solid #cbd9e8;
  border-radius: 11px;
  min-height: 43px;
  font-weight: 700;
}

.stButton>button:hover,
.stDownloadButton>button:hover {
  color: #125b91;
  border-color: #55b9d4;
  box-shadow: 0 7px 20px #2878be24;
}

.stButton>button[kind="primary"] {
  background: linear-gradient(100deg, #236bd2, #438ce9);
  color: white;
  border: 0;
}

[data-testid="stFileUploader"] section {
  background: #fff;
  border: 1px dashed #8caeca;
  border-radius: 16px;
}

[data-testid="stFileUploader"] section * {
  color: #344d68;
}

[data-testid="stAlert"] {
  background: #fff;
  border-radius: 14px;
}

[data-testid="stExpander"] {
  background: #fff;
  border: 1px solid #dce6f1;
  border-radius: 14px;
}

hr {
  border-color: #dce6f1 !important;
}

.imgdna-kicker {
  color: #187fa5;
  font-size: .75rem;
  font-weight: 700;
  letter-spacing: .14em;
  text-transform: uppercase;
  margin-bottom: .55rem;
}

.imgdna-subtitle {
  color: #647694;
  font-size: 1.02rem;
  line-height: 1.6;
}

.brand-lockup {
  display: flex;
  align-items: center;
  gap: 12px;
  padding: 8px 4px 16px;
}

.brand-mark {
  width: 54px;
  height: 54px;
}

.brand-word {
  font: 800 1.55rem 'Space Grotesk', sans-serif;
  letter-spacing: -.07em;
  color: #172b49;
}

.brand-word span {
  color: #7356c9;
}

.hero {
  position: relative;
  overflow: hidden;
  padding: 30px 32px;
  border-radius: 23px;
  background: linear-gradient(115deg, #e0f1ff, #edf1ff);
  border: 1px solid #c9e0f1;
  box-shadow: 0 14px 35px #1e508214;
}

.hero-layout {
  display: grid;
  grid-template-columns: 1.12fr .88fr;
  align-items: center;
  gap: 10px;
}

.hero-title {
  color: #10243c;
  font: 700 clamp(2.8rem,5.8vw, 5.3rem) 'Space Grotesk', sans-serif;
  line-height: 1.08;
  letter-spacing: -.075em;
  margin: 0 0 12px;
}

.hero-title span {
  background: none;
  color: #167da8;
  -webkit-text-fill-color: #167da8;
}

.hero-copy {
  color: #536b85;
  font-size: 1rem;
  max-width: 720px;
  line-height: 1.65;
}

.hero-chip {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  margin-top: 18px;
  border-radius: 100px;
  padding: 7px 12px;
  background: #f7fcff;
  color: #167da8;
  border: 1px solid #b9dce9;
  font-size: .78rem;
}

.pulse-dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: #1ea97c;
  box-shadow: 0 0 10px #1ea97c;
  display: inline-block;
  animation: blink 1.7s infinite;
}

.hero-art {
  min-height: 240px;
  display: flex;
  align-items: center;
  justify-content: center;
}

.hero-art svg {
  width: 100%;
  max-width: 460px;
  height: auto;
}

.glass-card {
  background: #fff;
  border: 1px solid #dce6f1;
  border-radius: 18px;
  padding: 21px 22px;
  box-shadow: 0 8px 25px #1f41640d;
}

.card-label {
  color: #68819b;
  font-size: .74rem;
  font-weight: 700;
  letter-spacing: .13em;
  text-transform: uppercase;
}

.verdict-title {
  color: #172b43;
  font: 700 1.65rem 'Space Grotesk', sans-serif;
  margin: 5px 0;
}

.muted {
  color: #5c7189;
  font-size: .88rem;
  line-height: 1.55;
}

.section-heading {
  color: #172b43;
  font: 700 1.25rem 'Space Grotesk', sans-serif;
  margin: 1rem 0 .5rem;
}

.feature-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0,1fr));
  gap: 13px;
  margin: 22px 0 28px;
}

.feature-tile {
  min-height: 128px;
  padding: 17px 16px;
  border-radius: 17px;
  background: linear-gradient(145deg, #fff, #edf2ff);
  border: 1px solid #d9d8f8;
  box-shadow: 0 8px 24px #2d426e12;
}

.feature-icon {
  width: 38px;
  height: 38px;
  margin-bottom: 10px;
  font-size: 1.8rem;
}

.feature-name {
  color: #172b49;
  font: 700 1rem 'Space Grotesk', sans-serif;
  margin-bottom: 4px;
}

.feature-desc {
  color: #60738d;
  font-size: .78rem;
  line-height: 1.45;
}

.upload-heading {
  display: flex;
  align-items: center;
  gap: 12px;
  margin: 8px 0 10px;
}

.upload-cloud {
  color: #7356c9;
  font-size: 2.3rem;
}

.scan-line {
  height: 3px;
  width: 100%;
  border-radius: 10px;
  background: linear-gradient(90deg, transparent, #36b9d7, #647cf0, transparent);
  background-size: 200% 100%;
  animation: scan 2.1s linear infinite;
  margin: 10px 0 16px;
}

.report-tag {
  display: inline-block;
  background: #eafaff;
  color: #167da8;
  border: 1px solid #b9dce9;
  padding: 5px 10px;
  border-radius: 100px;
  font-size: .73rem;
  font-weight: 700;
  letter-spacing: .08em;
}

.info-hero {
  padding: 25px;
  border-radius: 20px;
  background: linear-gradient(115deg, #e4f3ff, #eeeaff);
  border: 1px solid #cbd9f4;
  margin: 14px 0 20px;
}

.info-icon {
  font-size: 2rem;
  margin-bottom: 8px;
}

.info-card {
  height: 100%;
  min-height: 180px;
}

.info-card h3 {
  font-size: 1.08rem !important;
  margin: .4rem 0;
}

.info-card p {
  font-size: .88rem;
  line-height: 1.55;
}

.info-hero h2,
.info-hero h3 {
  color: #172b49 !important;
}

.info-hero p {
  color: #536b85;
}

[data-testid="stDataFrame"] {
  border: 1px solid #dce6f1;
}

@keyframes blink {
  50% {opacity:.35}
}

@keyframes scan {
  from {background-position: 100% 0}
  to {background-position:-100% 0}
}

@media (max-width:850px) {
  .hero-layout {grid-template-columns:1fr}
  .hero-art {min-height:180px}
  .feature-grid {grid-template-columns: repeat(2,minmax(0,1fr))}
}

@media (max-width: 520px) {
  .feature-grid {grid-template-columns:1fr}
}
</style>
"""


def apply_theme(theme: str) -> None:
    html_block(DARK_CSS if theme == "Dark" else LIGHT_CSS)


# ============================== HELPERS ==============================
def read_model_meta() -> dict:
    try:
        return json.loads(META_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def verdict_style(verdict: str) -> tuple[str, str]:
    return {
        "AUTHENTIC": ("#36d9a0", "Authentic"),
        "AI_GENERATED": ("#ffb45e", "AI-generated signal"),
        "TAMPERED": ("#ff667c", "Tampering detected"),
        "INCONCLUSIVE": ("#9bb5d0", "Inconclusive"),
    }.get(
        verdict,
        ("#9bb5d0", verdict.replace("_", " ").title()),
    )


def save_upload(uploaded, folder: str, suffix: str) -> str:
    path = Path(folder) / f"{suffix}_{Path(uploaded.name).name}"
    path.write_bytes(uploaded.getvalue())
    return str(path)


@st.cache_resource
def get_pipeline() -> VerificationPipeline:
    return VerificationPipeline()


# ============================== RESULT DISPLAY ==============================
def render_result(
    result: dict,
    original_image: Image.Image,
    outputs: dict,
    heatmap_bytes: bytes | None,
) -> None:
    verdict = result.get("verdict", "INCONCLUSIVE")
    color, label = verdict_style(verdict)
    html_block(
        f"""
        <div class="glass-card">
          <div class="card-label">Combined forensic assessment verdict</div>
          <div class="verdict-title" style="color: {color}">{label}</div>
          <div class="muted">
            Combined evidence from watermark, AI detection and pixel-level analysis.
          </div>
          <div class="scan-line"></div>
          <span class="report-tag">IMGDNA VERIFIED REPORT</span>
        </div>
        """
    )
    st.write("")

    confidence = result.get("confidence_score")
    c1, c2, c3 = st.columns(3)
    c1.metric(
        "Confidence score",
        f"{confidence:.0%}" if isinstance(confidence, (int, float)) else "Not assigned",
    )
    c2.metric(
        "Flagged regions",
        result.get("tampering_analysis", {}).get("region_count", 0),
    )
    c3.metric(
        "Image dimensions",
        f"{original_image.width:,} × {original_image.height:,}",
    )
    if confidence is not None:
        st.caption("The confidence score is rule-based, not a calibrated probability.")

    left, right = st.columns([1.05, 1], gap="large")
    with left:
        html_block('<div class="section-heading">Submitted image</div>')
        st.image(original_image, use_container_width=True)
    with right:
        html_block('<div class="section-heading">Assessment summary</div>')
        reasons = result.get("reasons", [])
        if reasons:
            for reason in reasons:
                st.markdown(f"- {reason}")
        else:
            st.caption("No additional summary reasons were returned.")

    if result.get("conflicts"):
        st.warning("The verification barriers reported conflicting evidence.")
        for conflict in result["conflicts"]:
            st.caption(conflict)

    st.divider()
    html_block('<div class="section-heading">Forensic evidence</div>')
    tabs = st.tabs([
        "🔍 Tampering analysis",
        "🤖 AI detector",
        "◇ Watermark",
    ])

    # Tampering analysis
    with tabs[0]:
        tamper = result.get("results", {}).get("tampering_result", {}) or {}
        evidence = tamper.get("evidence", {}) or {}
        a, b, c = st.columns(3)
        a.metric(
            "Pixel analysis",
            str(tamper.get("status", "unavailable")).replace("_", " ").title(),
        )
        ela_score = tamper.get("ela_score")
        b.metric(
            "ELA score",
            f"{ela_score:.3f}" if isinstance(ela_score, (int, float)) else "-",
        )
        area = tamper.get("flagged_area_fraction")
        c.metric(
            "Changed image area",
            f"{area:.1%}" if isinstance(area, (int, float)) else "-",
        )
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
            names = {
                "overlay": "Region overlay",
                "ela_map": "ELA map",
                "heatmap": "Difference heat map",
            }
            for col, (key, data) in zip(image_cols, outputs.items()):
                with col:
                    st.caption(names.get(key, key.replace("_", " ").title()))
                    st.image(data, use_container_width=True)
        regions = evidence.get("tampered_regions", []) or []
        if regions:
            st.markdown("**Flagged regions**")
            st.dataframe(
                [
                    {
                        "Region": r.get("id"),
                        "Score": r.get("score"),
                        "Severity": r.get("severity"),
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

    # AI detector
    with tabs[1]:
        ai = result.get("results", {}).get("deepfake_result", {}) or {}
        x, y, z = st.columns(3)
        x.metric("Model label", str(ai.get("label") or "Unavailable").title())
        score = ai.get("score")
        y.metric(
            "Manipulation score",
            f"{score:.3f}" if isinstance(score, (int, float)) else "-",
        )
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

    # Watermark
    with tabs[2]:
        wm = result.get("results", {}).get("watermark_result", {}) or {}
        x, y = st.columns(2)
        x.metric(
            "Watermark status",
            str(wm.get("status", "unavailable")).replace("_", " ").title(),
        )
        y.metric(
            "Payload match",
            "Matched"
            if wm.get("payload_matched") is True
            else "Not matched"
            if wm.get("payload_matched") is False
            else "Not checked",
        )
        if wm.get("payload"):
            st.code(wm["payload"])
        st.caption(
            "A watermark that is not found may never have been embedded, "
            "or may have been lost through compression or editing."
        )


# ============================== MODEL INFORMATION ==============================
def render_model_information() -> None:
    meta = read_model_meta()
    html_block('<div class="imgdna-kicker">SYSTEM REFERENCE UNDER THE HOOD</div>')
    st.title("Model information")
    html_block(
        '<p class="imgdna-subtitle">'
        "A closer look at the technologies that help ImgDNA inspect image authenticity."
        "</p>"
    )
    html_block(
        """
        <div class="info-hero">
          <div class="info-icon">🧬</div>
          <h2 style="margin:0 0 8px">One image. Multiple verification layers.</h2>
          <p style="margin:0; max-width:780px">
            ImgDNA combines independent forensic signals instead of relying on a single model.
            Each layer examines a different aspect of the submitted image, then the system
            combines the available evidence.
          </p>
        </div>
        """
    )

    html_block('<div class="section-heading">AI / deepfake detector</div>')
    html_block(
        """
        <div class="glass-card">
          <div class="card-label">IMAGE CLASSIFICATION MODEL</div>
          <div style="font-size:2.1rem; margin:8px 0">🧠</div>
          <div class="verdict-title">EfficientNet-B4</div>
          <div class="muted">
            A convolutional neural network architecture used here to analyze visual patterns
            across the input image.
          </div>
        </div>
        """
    )
    a, b, c = st.columns(3)
    a.metric("Training dataset", meta.get("dataset", "Celeb-DF v2"))
    b.metric("Input size", f'{meta.get("input_size", "-")} px')
    c.metric("Architecture", "EfficientNet-B4")
    st.info(
        meta.get(
            "score_note",
            "The model score is uncalibrated and should not be interpreted as a probability.",
        )
    )

    html_block('<div class="section-heading">The three verification barriers</div>')
    cards = [
        (
            "💧",
            "01. WATERMARK",
            "Invisible watermark",
            "Checks whether an ImgDNA watermark payload can be detected and whether its payload matches.",
            "Identity signal",
        ),
        (
            "🤖",
            "02. AI DETECTION",
            "Deepfake detector",
            "Uses EfficientNet-B4 to classify visual patterns associated with the model's learned classes.",
            "Learned visual patterns",
        ),
        (
            "🔬",
            "03. PIXEL FORENSICS",
            "Tampering analysis",
            "Uses Error Level Analysis (ELA) and, when a reference is supplied, direct image comparison.",
            "Pixel-level evidence",
        ),
    ]
    cols = st.columns(3)
    for col, (icon, tag, title, desc, footer) in zip(cols, cards):
        with col:
            html_block(
                f"""
                <div class="glass-card info-card">
                  <div style="font-size:2rem">{icon}</div>
                  <div class="card-label">{tag}</div>
                  <h3>{title}</h3>
                  <p>{desc}</p>
                  <div class="report-tag">{footer}</div>
                </div>
                """
            )

    html_block('<div class="section-heading">How the evidence is combined</div>')
    html_block(
        """
        <div class="glass-card">
          <div style="font-size:1.5rem">⚖️</div>
          <h3 style="margin:.3rem 0">Rule-based evidence fusion</h3>
          <p>
            The final verdict is produced by combining the outputs of the available verification layers.
            A disagreement between layers may lead to an inconclusive result rather than forcing a confident decision.
          </p>
          <div class="report-tag">WATERMARK + AI MODEL + PIXEL ANALYSIS</div>
        </div>
        """
    )

    html_block('<div class="section-heading">How to interpret the verdict</div>')
    verdicts = st.columns(4)
    verdict_info = [
        (
            "✅",
            "AUTHENTIC",
            "Evidence supports the image being authentic; this is not an absolute guarantee.",
        ),
        (
            "⚠️",
            "AI GENERATED",
            "The AI detector returned a signal associated with its learned generated/manipulated class.",
        ),
        (
            "🛠️",
            "TAMPERED",
            "Pixel-level analysis found evidence that may indicate image changes.",
        ),
        (
            "❓",
            "INCONCLUSIVE",
            "Available signals are missing, weak, or conflicting.",
        ),
    ]
    for col, (icon, title, desc) in zip(verdicts, verdict_info):
        with col:
            html_block(
                f"""
                <div class="glass-card info-card">
                  <div style="font-size:1.5rem">{icon}</div>
                  <div class="card-label">{title}</div>
                  <p>{desc}</p>
                </div>
                """
            )

    st.warning(
        "Important limitations: a model score is not a calibrated probability. "
        "A 'real' model label does not prove authenticity, and a missing watermark "
        "does not prove that an image was edited. Results should be interpreted "
        "as supporting forensic signals."
    )


# ============================== MAIN APP ==============================
def main() -> None:
    with st.sidebar:
        html_block(
            """
            <div class="brand-lockup">
              <svg class="brand-mark" viewBox="0 0 64 64" fill="none">
                <path d="M17 5C49 18 15 46 47 59M47 5C15 18 49 46 17 59" stroke="#9d75ff" stroke-width="4" stroke-linecap="round"/>
                <path d="M22 12L42 12M18 22L46 22M18 32L46 32M18 42L46 42M22 52L42 52" stroke="#35d9ff" stroke-width="2.7" stroke-linecap="round"/>
                <circle cx="17" cy="5" r="3" fill="#35d9ff"/>
                <circle cx="47" cy="59" r="3" fill="#35d9ff"/>
              </svg>
              <div class="brand-word">Img<span>DNA</span></div>
            </div>
            """
        )
        st.caption("IMAGE INTELLIGENCE WORKSPACE")
        st.markdown("---")
        theme = st.radio(
            "Appearance",
            ["Dark", "Light"],
            horizontal=True,
            index=0,
        )
        page = st.radio(
            "WORKSPACE",
            ["Verify image", "Model information"],
            label_visibility="visible",
        )
        st.markdown("---")
        html_block('<div class="muted"><span class="pulse-dot"></span> Verification engine ready</div>')
        st.caption("Image verification v1.2")

    apply_theme(theme)
    if page == "Model information":
        render_model_information()
        return

    # ============================== HOME PAGE ==============================
    hero_title_color = "#edf5ff" if theme == "Dark" else "#10243c"
    hero_accent_color = "#45dafa" if theme == "Dark" else "#167da8"
    html_block(
        f"""
        <div class="hero">
          <div class="hero-layout">
            <div>
              <div class="imgdna-kicker">AI-POWERED IMAGE FORENSICS</div>
              <div class="hero-title">Img<span>DNA</span></div>
              <div style="font:700 clamp(1.1rem, 2vw, 1.55rem) 'Space Grotesk', sans-serif;color:{hero_title_color}; margin:5px 0 13px;">
                Detect manipulation. <span style="color: {hero_accent_color}">Verify authenticity.</span>
              </div>
              <div class="hero-copy">
                Reveal what lies behind every pixel. Analyze image authenticity
                with AI detection, tampering analysis and invisible watermark verification.
              </div>
              <div class="hero-chip">
                <span class="pulse-dot"></span>
                MULTI-LAYER VERIFICATION ENGINE
              </div>
            </div>
            <div class="hero-art">
              <svg viewBox="0 0 470 310" fill="none">
                <defs>
                  <linearGradient id="dnaGrad" x1="80" y1="20" x2="300" y2="270">
                    <stop stop-color="#bd79ff"/>
                    <stop offset=".55" stop-color="#637bff"/>
                    <stop offset="1" stop-color="#32ddff"/>
                  </linearGradient>
                </defs>
                <circle cx="220" cy="150" r="119" stroke="#5c64ff" stroke-opacity=".25"/>
                <circle cx="220" cy="150" r="91" stroke="#42d9ff" stroke-opacity=".25" stroke-dasharray="4 8"/>
                <g stroke="url(#dnaGrad)" stroke-width="7" stroke-linecap="round">
                  <path d="M83 34C215 75 87 226 220 270"/>
                  <path d="M220 34C88 75 216 226 83 270"/>
                </g>
                <g stroke="#4edfff" stroke-width="4" stroke-linecap="round">
                  <path d="M105 49L198 49M91 82L183 82M91 116L169 116M100 151L158 151M113 186L145 186M131 220L126 220M153 250L107 250"/>
                </g>
                <rect x="245" y="55" width="167" height="119" rx="15" fill="#172b65" stroke="#8c7aff" stroke-width="2" transform="rotate(8 245 55)"/>
                <circle cx="292" cy="96" r="13" fill="#48d9f5" fill-opacity=".85"/>
                <path d="M261 153L305 117L336 142L362 122L395 156Z" fill="#6d8dff" fill-opacity=".75"/>
                <circle cx="385" cy="195" r="34" fill="#0d1e3b" stroke="#48d9f5" stroke-width="3"/>
                <path d="M372 195L381 204L400 185" stroke="#55e7b1" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>
              </svg>
            </div>
          </div>
        </div>
        """
    )

    html_block(
        """
        <div class="feature-grid">
          <div class="feature-tile">
            <div class="feature-icon">💧</div>
            <div class="feature-name">Watermark Verification</div>
            <div class="feature-desc">Extract and validate embedded ImgDNA cryptographic payloads.</div>
          </div>
          <div class="feature-tile">
            <div class="feature-icon">🤖</div>
            <div class="feature-name">AI / Deepfake Detection</div>
            <div class="feature-desc">Inspect visual artifacts with EfficientNet-B4 and Grad-CAM heatmaps.</div>
          </div>
          <div class="feature-tile">
            <div class="feature-icon">🔬</div>
            <div class="feature-name">Pixel-Level Forensics</div>
            <div class="feature-desc">Locate edited regions via Error Level Analysis and reference diffs.</div>
          </div>
          <div class="feature-tile">
            <div class="feature-icon">⚖️</div>
            <div class="feature-name">Multi-Layer Fusion</div>
            <div class="feature-desc">Combine independent signals into an explainable forensic verdict.</div>
          </div>
        </div>
        """
    )

    html_block(
        """
        <div class="upload-heading">
          <div class="upload-cloud">☁️</div>
          <div>
            <div class="section-heading" style="margin:0">Upload image for verification</div>
            <div class="muted">Supports PNG, JPG, JPEG, and WEBP. Optionally supply an original reference image or expected watermark payload.</div>
          </div>
        </div>
        """
    )

    uploaded_file = st.file_uploader(
        "Suspect image",
        type=["png", "jpg", "jpeg", "webp"],
        key="suspect_image",
    )

    with st.expander("Optional verification inputs (reference image & watermark payload)"):
        opt_col1, opt_col2 = st.columns(2)
        with opt_col1:
            reference_file = st.file_uploader(
                "Original reference image (optional)",
                type=["png", "jpg", "jpeg", "webp"],
                key="reference_image",
            )
        with opt_col2:
            expected_payload = st.text_input(
                "Expected watermark payload (optional)",
                placeholder="e.g. imgdna:user123:2026",
            )

    if uploaded_file is not None:
        original_image = Image.open(uploaded_file).convert("RGB")
        if st.button("Run forensic verification", type="primary", use_container_width=True):
            with st.spinner("Running multi-layer forensic verification..."):
                try:
                    pipeline = get_pipeline()
                    # Keep all temporary files available until the pipeline
                    # finishes and generated visual evidence has been loaded.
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

                        # Direct watermark extraction fallback so UI reflects found payload accurately
                        try:
                            _wm_direct = InvisibleWatermark()
                            _extracted_direct = _wm_direct.extract_watermark(str(suspect_path))
                            if _extracted_direct and str(_extracted_direct).strip():
                                _clean_ext = str(_extracted_direct).strip()
                                _exp_clean = (expected_payload or "").strip()
                                result["watermark_status"] = "found"
                                result["watermark_payload"] = _clean_ext
                                _wm_res = result.setdefault("results", {}).setdefault("watermark_result", {})
                                _wm_res["status"] = "found"
                                _wm_res["payload"] = _clean_ext
                                _wm_res["extracted_payload"] = _clean_ext
                                if _exp_clean:
                                    _wm_res["payload_matched"] = (_clean_ext == _exp_clean)
                                _new_reasons = [
                                    r for r in (result.get("reasons") or [])
                                    if "no watermark found" not in str(r).lower()
                                ]
                                _new_reasons.append(f"Watermark found: {_clean_ext}")
                                result["reasons"] = _new_reasons
                        except Exception:
                            pass

                        # Load Tampering images before Temporary Directory closes.
                        tamper_result = (
                            result.get("results", {}).get("tampering_result", {}) or {}
                        )
                        evidence = tamper_result.get("evidence", {}) or {}
                        generated_files = evidence.get("outputs", {}) or {}
                        outputs = {}
                        for key, filename in generated_files.items():
                            image_path = visual_output_dir / filename
                            if image_path.is_file():
                                outputs[key] = image_path.read_bytes()

                        # Decode the AI detector's Grad-CAM image, if available.
                        ai_result = (
                            result.get("results", {}).get("deepfake_result", {}) or {}
                        )
                        heatmap_base64 = ai_result.get("heatmap_png_base64")
                        heatmap_bytes = (
                            base64.b64decode(heatmap_base64)
                            if heatmap_base64
                            else None
                        )

                        # Store the result and image bytes in Streamlit session state.
                        st.session_state["last_verification"] = {
                            "result": result,
                            "outputs": outputs,
                            "heatmap_bytes": heatmap_bytes,
                        }
                except Exception as exc:
                    st.error(f"Verification failed: {exc}")

        if "last_verification" in st.session_state:
            saved = st.session_state["last_verification"]
            st.divider()
            render_result(
                result=saved["result"],
                original_image=original_image,
                outputs=saved["outputs"],
                heatmap_bytes=saved["heatmap_bytes"],
            )

    st.divider()
    with st.expander("💧 Embed invisible watermark (LSB)", expanded=False):
        st.caption("Embed a watermark payload into an image and download it as PNG.")
        wm_upload = st.file_uploader(
            "Select image to watermark",
            type=["png", "jpg", "jpeg", "webp"],
            key="main_wm_upload",
        )
        wm_payload = st.text_input(
            "Watermark payload",
            placeholder="e.g. imgdna:user123:2026",
            key="main_wm_payload",
        )
        if st.button("Embed watermark", type="primary", key="main_wm_btn"):
            if wm_upload is None:
                st.warning("Please upload an image first.")
            elif not wm_payload.strip():
                st.warning("Please enter a watermark payload.")
            else:
                try:
                    with tempfile.TemporaryDirectory() as tmpdir:
                        in_path = Path(tmpdir) / f"in_{wm_upload.name}"
                        out_path = Path(tmpdir) / "watermarked_output.png"
                        in_path.write_bytes(wm_upload.getvalue())
                        wm = InvisibleWatermark()
                        wm.embed_watermark(str(in_path), wm_payload.strip(), str(out_path))
                        out_bytes = out_path.read_bytes()
                    st.success("Watermark embedded successfully.")
                    st.image(out_bytes, caption="Watermarked PNG")
                    st.download_button(
                        label="Download watermarked PNG",
                        data=out_bytes,
                        file_name="watermarked_output.png",
                        mime="image/png",
                        key="main_wm_download",
                    )
                except Exception as exc:
                    st.error(f"Error: {exc}")


if __name__ == "__main__":
    main()
