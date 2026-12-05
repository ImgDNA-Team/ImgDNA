# ImgDNA
An End-to-End Image Authenticity &amp; Deepfake Detection Framework for DEPI Graduation Project.

---

## Streamlit interface

ImgDNA now includes a Streamlit interface that calls the existing `VerificationPipeline` directly.

### Run locally

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
streamlit run streamlit_app.py
```

The first verification may take longer because the EfficientNet-B4 weights are loaded on first use. The interface supports JPEG and PNG uploads, an optional reference image, the combined verdict, barrier-level details, and generated tampering visualizations.

### Design attribution

The interface design applies the Unslop visual-design guidance by Damir Sokolovsky: quiet neutral surfaces, one restrained accent, consistent spacing, clear hierarchy, restrained semantic colors, and no decorative gradients or glow effects. Unslop is licensed under CC BY 4.0: https://github.com/heydamir/unslop
