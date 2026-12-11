from __future__ import annotations

import base64
import io
import json
import math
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
# One palette per mode; every component below is styled from these variables.
PALETTES = {
    "Dark": {
        "scheme": "dark", "bg": "#0b0618", "side": "#10092299", "card": "#170f2e", "soft": "#1e1440",
        "line": "#3a2a6b", "text": "#f7f3ff", "body": "#d3c8f0", "muted": "#a495cc",
        "cyan": "#22e4ff", "pink": "#ff4fd8", "lime": "#b6ff3c", "violet": "#9d7bff",
        "glow": "0 14px 40px rgba(124, 58, 237, 0.22)",
    },
    "Light": {
        "scheme": "light", "bg": "#fbf8ff", "side": "#f1eaffcc", "card": "#ffffff", "soft": "#f6f0ff",
        "line": "#ddceff", "text": "#1c0f3d", "body": "#3d3162", "muted": "#6b5e91",
        "cyan": "#007c99", "pink": "#c7128f", "lime": "#4d7c00", "violet": "#6d3df0",
        "glow": "0 10px 30px rgba(109, 61, 240, 0.10)",
    },
}


def helix_uri() -> str:
    """Build the DNA double-helix artwork used in the hero banner."""
    a, b, rungs = [], [], []
    for i in range(0, 421, 6):
        offset = 38 * math.sin(i * 4 * math.pi / 420)
        a.append(f"{i},{60 + offset:.1f}")
        b.append(f"{i},{60 - offset:.1f}")
        if i % 18 == 0:
            rungs.append(
                f"<line x1='{i}' y1='{60 + offset:.1f}' x2='{i}' y2='{60 - offset:.1f}' "
                "stroke='#b6ff3c' stroke-width='3' opacity='.55'/>"
            )
    svg = (
        "<svg xmlns='http://www.w3.org/2000/svg' width='420' height='120'>"
        + "".join(rungs)
        + f"<polyline points='{' '.join(a)}' fill='none' stroke='#22e4ff' stroke-width='5'/>"
        + f"<polyline points='{' '.join(b)}' fill='none' stroke='#ff4fd8' stroke-width='5'/>"
        + "</svg>"
    )
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


BASE_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap');

html, body, .stApp, button, input { font-family: 'Outfit', sans-serif; }

.stApp {
  background:
    radial-gradient(ellipse at 8% 0%, color-mix(in srgb, var(--cyan) 17%, transparent), transparent 42%),
    radial-gradient(ellipse at 95% 12%, color-mix(in srgb, var(--pink) 17%, transparent), transparent 45%),
    radial-gradient(ellipse at 55% 105%, color-mix(in srgb, var(--violet) 20%, transparent), transparent 50%),
    var(--bg);
  background-attachment: fixed;
  color: var(--text);
}
[data-testid="stHeader"] { background: transparent; }
[data-testid="stHeader"] * { color: var(--text); }
.block-container { max-width: 1480px; padding-top: 3.8rem; padding-bottom: 3.5rem; }

h1, h2, h3, h4 { font-family: 'Outfit', sans-serif !important; color: var(--text) !important; }
p, li, label, [data-testid="stMarkdownContainer"] { color: var(--body); overflow-wrap: anywhere; }
[data-testid="stCaptionContainer"] * { color: var(--muted); }
hr { border-color: var(--line) !important; }

/* Sidebar */
[data-testid="stSidebar"] { background: var(--side); border-right: 1px solid var(--line); }
[data-testid="stSidebar"] p, [data-testid="stSidebar"] label, [data-testid="stSidebar"] button { color: var(--text); }
[data-testid="stSidebar"] [role="radiogroup"] { gap: 8px; }
[data-testid="stSidebar"] [role="radiogroup"] > label,
[data-testid="stSidebar"] [data-testid="stRadioOption"] {
  background: var(--card); border: 1px solid var(--line); border-radius: 12px;
  padding: 9px 12px; margin: 0; width: 100%; transition: all .18s ease;
}
[data-testid="stSidebar"] [role="radiogroup"] > label:hover,
[data-testid="stSidebar"] [data-testid="stRadioOption"]:hover { border-color: var(--cyan); transform: translateX(3px); }
[data-testid="stSidebar"] label:has(input:checked) {
  border-color: var(--pink);
  background: linear-gradient(100deg, color-mix(in srgb, var(--pink) 28%, var(--card)), color-mix(in srgb, var(--violet) 22%, var(--card)));
}

/* Buttons */
.stButton button, .stDownloadButton button {
  background: var(--card); border: 1px solid var(--line); color: var(--text);
  border-radius: 999px; min-height: 46px; font-weight: 600; transition: all .2s ease;
}
.stButton button p, .stDownloadButton button p { color: inherit; font-weight: inherit; }
.stButton button:hover, .stDownloadButton button:hover { border-color: var(--cyan); color: var(--text); transform: translateY(-2px); }
.stButton button[kind="primary"], .stButton button[data-testid="stBaseButton-primary"] {
  background: linear-gradient(95deg, #d9159f, #7c3aed, #0b7fb8, #d9159f);
  background-size: 300% 100%; animation: flow 7s linear infinite;
  border: none; color: #fff; font-weight: 700; min-height: 52px;
  box-shadow: 0 10px 28px rgba(217, 21, 159, .35);
}
.stButton button[kind="primary"]:hover { color: #fff; }

.stButton button[kind="primary"] *, .stButton button[data-testid="stBaseButton-primary"] * { color: #fff !important; }
[data-testid="stSidebar"] [data-testid="stRadio"], [data-testid="stSidebar"] [role="radiogroup"]:not([aria-orientation="horizontal"]) > * { width: 100%; }
[data-testid="stFileChip"], [data-testid="stFileUploaderFile"], [data-testid="stFileChips"] > div > div { background: var(--card) !important; }
[data-testid="stFileChip"] * { color: var(--text) !important; }

/* Uploader */
[data-testid="stFileUploader"] section, [data-testid="stFileUploaderDropzone"] {
  background: var(--soft); border: 2px dashed var(--violet); border-radius: 20px; padding: 1.3rem;
}
[data-testid="stFileUploader"] section:hover { border-color: var(--cyan); }
[data-testid="stFileUploader"] section span, [data-testid="stFileUploader"] section small,
[data-testid="stFileUploader"] section div, [data-testid="stFileUploaderFile"] * { color: var(--body); }
[data-testid="stFileUploader"] section button { background: var(--card); border: 1px solid var(--cyan); border-radius: 999px; color: var(--text); }
[data-testid="stFileUploader"] section button * { color: var(--text); }

/* Inputs, alerts, metrics, tabs, expanders, code */
[data-baseweb="input"], [data-baseweb="base-input"], .stTextInput input {
  background: var(--soft) !important; color: var(--text) !important; border-color: var(--line) !important;
}
[data-testid="stAlert"] > div, [data-testid="stAlertContainer"] {
  background: var(--soft); border: 1px solid var(--line); border-left: 5px solid var(--cyan); border-radius: 14px;
}
[data-testid="stAlert"] * { color: var(--text); }
[data-testid="stMetric"] {
  background: var(--card); border: 1px solid var(--line); border-top: 4px solid var(--cyan);
  border-radius: 16px; padding: 14px 16px; box-shadow: var(--glow);
}
[data-testid="stColumn"] [data-testid="stColumn"]:nth-of-type(2) [data-testid="stMetric"] { border-top-color: var(--pink); }
[data-testid="stColumn"] [data-testid="stColumn"]:nth-of-type(3) [data-testid="stMetric"] { border-top-color: var(--lime); }
[data-testid="stMetricLabel"] * { color: var(--muted); font-size: .8rem; }
[data-testid="stMetricValue"], [data-testid="stMetricValue"] * { color: var(--text); font-size: 1.35rem; font-weight: 700; }
[data-testid="stTabs"] [role="tab"] p { font-weight: 600; }
[data-testid="stTabs"] [role="tab"][aria-selected="true"] p { color: var(--pink); }
[data-testid="stExpander"] details { background: var(--soft); border: 1px solid var(--line); border-radius: 16px; }
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary * { color: var(--text); }
[data-testid="stCode"] pre, [data-testid="stCodeBlock"] pre {
  background: var(--soft) !important; border: 1px solid var(--line); white-space: pre-wrap; max-height: 220px;
}
[data-testid="stCode"] code, [data-testid="stCodeBlock"] code {
  font-family: 'JetBrains Mono', monospace; color: var(--text) !important; background: transparent;
}

/* Hero */
.hero {
  position: relative; overflow: hidden; padding: 34px 36px; border-radius: 28px; margin-bottom: 26px;
  background: linear-gradient(115deg, #1b0b4b 0%, #4a1287 55%, #9b1175 100%);
  box-shadow: 0 18px 50px rgba(124, 58, 237, .35);
}
.hero::after {
  content: ""; position: absolute; right: 0; top: 0; bottom: 0; width: 46%;
  background: url('HELIX') repeat-x left center / 420px 120px;
  animation: spin 14s linear infinite; opacity: .85;
  -webkit-mask-image: linear-gradient(90deg, transparent, #000 40%); mask-image: linear-gradient(90deg, transparent, #000 40%);
}
.hero > div { position: relative; z-index: 1; max-width: 60%; }
.hero .hero-title { font-size: 2.7rem; font-weight: 800; line-height: 1.08; letter-spacing: -.03em; color: #fff; }
.hero .hero-title span { color: #22e4ff; }
.hero .hero-sub { color: #e9dcff; margin: 10px 0 16px; font-size: 1rem; }
.chip {
  display: inline-block; padding: 5px 13px; margin: 0 8px 6px 0; border-radius: 999px;
  font-size: .76rem; font-weight: 700; color: #12082b;
}
.chip.c1 { background: #22e4ff; } .chip.c2 { background: #ff8ae4; } .chip.c3 { background: #b6ff3c; }

/* Cards */
.status-pill {
  display: inline-flex; align-items: center; gap: 8px; padding: 7px 14px; border-radius: 999px;
  border: 1px solid var(--lime); color: var(--lime); font-size: .78rem; font-weight: 700;
}
.pulse-dot { width: 8px; height: 8px; border-radius: 50%; background: currentColor; animation: pulse 1.6s ease-in-out infinite; }
.verdict-box, .section-card, .meta-chip {
  background: var(--card); border: 1px solid var(--line); box-shadow: var(--glow);
}
.verdict-box { border-radius: 24px; padding: 24px; margin-bottom: 16px; display: flex; gap: 22px; align-items: center; flex-wrap: wrap; }
.verdict-text { flex: 1; min-width: 220px; }
.ring { width: 112px; height: 112px; border-radius: 50%; display: grid; place-items: center; }
.ring div {
  width: 88px; height: 88px; border-radius: 50%; background: var(--card); display: grid; place-items: center;
  font-size: 1.5rem; font-weight: 800; color: var(--text);
}
.verdict-badge { display: inline-block; padding: 4px 12px; border-radius: 999px; font-size: .72rem; font-weight: 700; letter-spacing: .08em; }
.verdict-main { font-size: 1.9rem; font-weight: 800; line-height: 1.15; margin: 8px 0 4px; }
.verdict-sub { color: var(--muted); font-size: .86rem; }
.meta-strip { display: flex; gap: 10px; flex-wrap: wrap; margin: 12px 0 14px; }
.meta-chip { border-radius: 999px; padding: 6px 14px; font-size: .78rem; }
.meta-chip b { color: var(--cyan); }
.section-card { border-radius: 20px; padding: 18px 20px; margin-bottom: 14px; transition: all .2s ease; }
.section-card:hover { border-color: var(--pink); transform: translateY(-3px); }
.info-card-tall { height: 100%; min-height: 230px; display: flex; flex-direction: column; justify-content: space-between; }
.card-kicker {
  font-family: 'JetBrains Mono', monospace; color: var(--cyan); font-size: .72rem; font-weight: 600;
  letter-spacing: .12em; text-transform: uppercase; margin-bottom: 8px;
}
.report-tag {
  display: inline-block; width: fit-content; margin-top: 10px; padding: 4px 11px; border-radius: 999px;
  border: 1px solid var(--violet); color: var(--violet); font-size: .72rem; font-weight: 700;
}
.empty-state {
  text-align: center; padding: 44px 24px; border-radius: 24px; border: 2px solid transparent;
  background: linear-gradient(var(--card), var(--card)) padding-box,
              linear-gradient(135deg, var(--cyan), var(--violet), var(--pink)) border-box;
  box-shadow: var(--glow);
}
.empty-state p { color: var(--muted); max-width: 520px; margin: 0 auto; line-height: 1.6; }
.scanner {
  position: relative; width: 120px; height: 120px; margin: 0 auto 12px; border-radius: 50%;
  display: grid; place-items: center; font-size: 2.8rem; border: 1px solid var(--line);
}
.scanner::before {
  content: ""; position: absolute; inset: -1px; border-radius: 50%;
  background: conic-gradient(transparent 65%, var(--cyan));
  -webkit-mask: radial-gradient(circle, transparent 56px, #000 57px); mask: radial-gradient(circle, transparent 56px, #000 57px);
  animation: turn 2.8s linear infinite;
}

@keyframes flow { to { background-position: 300% 0; } }
@keyframes spin { to { background-position: 420px center; } }
@keyframes turn { to { transform: rotate(360deg); } }
@keyframes pulse { 50% { opacity: .35; transform: scale(1.35); } }
@media (max-width: 800px) { .hero > div { max-width: 100%; } .hero::after { opacity: .18; width: 100%; } .hero .hero-title { font-size: 2rem; } }
@media (prefers-reduced-motion: reduce) { * { animation: none !important; transition: none !important; } }
"""


def apply_theme(theme: str) -> None:
    palette = PALETTES[theme]
    variables = "".join(f"--{k}:{v};" for k, v in palette.items() if k != "scheme")
    root = f":root {{ color-scheme: {palette['scheme']}; {variables} }}"
    html_block(f"<style>\n{BASE_CSS.replace('HELIX', helix_uri())}\n{root}\n</style>")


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
    ring_text = f"{conf_pct}%" if isinstance(confidence, (int, float)) else "n/a"
    html_block(
        f"""
        <div class="verdict-box" style="border: 2px solid {color};">
            <div class="ring" style="background: conic-gradient({color} {conf_pct}%, rgba(148,163,184,0.22) 0);">
                <div>{ring_text}</div>
            </div>
            <div class="verdict-text">
                <div class="card-kicker">Combined forensic verdict</div>
                <span class="verdict-badge" style="color:{color}; background:{bg_badge};">{verdict}</span>
                <div class="verdict-main" style="color:{color};">{label}</div>
                <div class="verdict-sub">
                    Confidence index: <b>{conf_display}</b> · Watermark, AI detection and pixel-level analysis.
                </div>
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
                    <div class="scanner">🧬</div>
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
        <div class="section-card" style="margin-top:12px;">
            <div>
                <div style="font-size:1.6rem; margin-bottom:6px;">🧬 &nbsp; 🔍</div>
                <h2 style="margin:0 0 6px; font-size:1.45rem;">One image. Multiple verification layers.</h2>
                <div style="max-width:850px;">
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
                        Img<span style="color:var(--pink);">DNA</span>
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
        <div class="hero">
            <div>
                <div class="hero-title">Every image has a <span>DNA.</span><br>Let's sequence it.</div>
                <div class="hero-sub">ImgDNA Forensic Verification · Detect manipulation and check provenance</div>
                <span class="chip c1">💧 Watermark</span>
                <span class="chip c2">🧠 AI detection</span>
                <span class="chip c3">🔬 Pixel forensics</span>
            </div>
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
