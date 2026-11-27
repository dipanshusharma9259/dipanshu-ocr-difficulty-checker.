"""Streamlit interface for the OCR difficulty estimator."""

from __future__ import annotations

import hashlib
from io import BytesIO

import streamlit as st
import pytesseract
from PIL import Image

from ocr_difficulty import classify_image
from ocr_engine import perform_ocr


st.set_page_config(page_title="OCR Difficulty Checker", page_icon="🔎", layout="wide")
st.markdown(
    """
    <style>
    :root {
        --ink: #14213d;
        --muted: #65738b;
        --line: #e4e9f1;
        --accent: #5eead4;
        --blue: #315efb;
    }
    .stApp {
        background:
            radial-gradient(ellipse at 8% 0%, rgba(93, 144, 255, .10), transparent 30%),
            linear-gradient(180deg, #f7f9fd 0%, #f3f6fb 100%);
        color: var(--ink);
    }
    [data-testid="stHeader"] { background: transparent; }
    .block-container { max-width: 1120px; padding-top: 2.4rem; padding-bottom: 4rem; }
    h1, h2, h3, p, label { font-family: Inter, "Segoe UI", sans-serif; }
    .hero-card {
        position: relative;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 2rem;
        overflow: hidden;
        padding: 2.8rem 3rem;
        border: 1px solid rgba(255,255,255,.16);
        border-radius: 28px;
        background: linear-gradient(120deg, #111a31 0%, #172849 64%, #1c3b59 100%);
        box-shadow: 0 24px 60px rgba(20, 33, 61, .17);
        color: #f8fbff;
    }
    .hero-card::before {
        content: "";
        position: absolute;
        width: 380px;
        height: 380px;
        right: 110px;
        top: -240px;
        border: 1px solid rgba(94,234,212,.18);
        border-radius: 50%;
        box-shadow: 0 0 0 34px rgba(94,234,212,.035), 0 0 0 72px rgba(94,234,212,.025);
    }
    .hero-copy { position: relative; z-index: 1; max-width: 650px; }
    .hero-kicker, .section-kicker, .profile-kicker {
        font-size: .70rem;
        font-weight: 700;
        letter-spacing: .16em;
        text-transform: uppercase;
    }
    .hero-kicker { color: #a9bdd9; margin-bottom: 1rem; }
    .hero-kicker span { color: var(--accent); margin-right: .5rem; }
    .hero-title {
        margin: 0;
        color: #f8fbff;
        font-size: clamp(2.4rem, 5vw, 4rem);
        font-weight: 750;
        letter-spacing: -.055em;
        line-height: 1.02;
    }
    .hero-title em { color: var(--accent); font-style: normal; }
    .hero-description {
        max-width: 560px;
        margin: 1.1rem 0 0;
        color: #c1cee1;
        font-size: 1.05rem;
        line-height: 1.7;
    }
    .hero-steps { display: flex; flex-wrap: wrap; gap: .65rem; margin-top: 1.6rem; }
    .hero-steps span {
        padding: .48rem .75rem;
        border: 1px solid rgba(211,226,247,.16);
        border-radius: 999px;
        background: rgba(255,255,255,.055);
        color: #d9e4f4;
        font-size: .78rem;
    }
    .hero-art {
        position: relative;
        z-index: 1;
        display: grid;
        width: 176px;
        min-width: 176px;
        height: 190px;
        place-items: center;
    }
    .paper {
        width: 120px;
        height: 152px;
        padding: 1.15rem .9rem;
        transform: rotate(5deg);
        border: 1px solid rgba(255,255,255,.72);
        border-radius: 13px;
        background: linear-gradient(145deg, #ffffff, #e6eef9);
        box-shadow: 0 18px 36px rgba(4, 12, 29, .30);
    }
    .paper-top { width: 38px; height: 6px; margin-bottom: 1.05rem; border-radius: 6px; background: #80a3d8; }
    .paper-line { height: 5px; margin: .52rem 0; border-radius: 5px; background: #c4d0e2; }
    .paper-line.short { width: 62%; }
    .paper-scan {
        position: absolute;
        width: 154px;
        height: 2px;
        top: 47%;
        background: var(--accent);
        box-shadow: 0 0 16px rgba(94,234,212,.85);
    }
    .profile-card {
        display: flex;
        align-items: center;
        gap: 1.15rem;
        margin: 1rem 0 2.7rem;
        padding: 1.25rem 1.5rem;
        border: 1px solid var(--line);
        border-radius: 20px;
        background: rgba(255,255,255,.88);
        box-shadow: 0 10px 28px rgba(30, 48, 78, .055);
    }
    .profile-avatar {
        display: grid;
        width: 54px;
        min-width: 54px;
        height: 54px;
        place-items: center;
        border: 1px solid #dce6ff;
        border-radius: 17px;
        background: linear-gradient(145deg, #edf2ff, #e3fbf7);
        color: #243e7c;
        font-size: 1.1rem;
        font-weight: 750;
        letter-spacing: -.04em;
    }
    .profile-copy { flex: 1; min-width: 0; }
    .profile-kicker { margin-bottom: .25rem; color: #8190a7; font-size: .62rem; }
    .profile-name { color: var(--ink); font-size: 1.02rem; font-weight: 700; }
    .profile-detail { margin-top: .2rem; color: var(--muted); font-size: .83rem; }
    .profile-divider { width: 1px; height: 42px; background: var(--line); }
    .focus-block { min-width: 235px; }
    .focus-label { margin-bottom: .45rem; color: #8190a7; font-size: .62rem; font-weight: 700; letter-spacing: .13em; }
    .skill-chip {
        display: inline-block;
        margin-right: .35rem;
        padding: .38rem .65rem;
        border: 1px solid #dce4f1;
        border-radius: 999px;
        background: #f7f9fc;
        color: #354662;
        font-size: .74rem;
        font-weight: 650;
    }
    .section-heading { margin: 0 0 .15rem; color: var(--ink); font-size: 1.45rem; font-weight: 700; letter-spacing: -.03em; }
    .section-subtitle { margin: 0 0 1rem; color: var(--muted); font-size: .94rem; }
    .upload-note {
        margin-top: .8rem;
        padding: .85rem 1rem;
        border: 1px solid #e3eaf4;
        border-radius: 13px;
        background: rgba(255,255,255,.58);
        color: #71809a;
        font-size: .84rem;
    }
    [data-testid="stFileUploader"] section {
        border: 1px dashed #b9c7dc;
        border-radius: 18px;
        background: rgba(255,255,255,.78);
        transition: border-color .2s ease, background .2s ease;
    }
    [data-testid="stFileUploader"] section:hover { border-color: #6486fb; background: #fff; }
    [data-testid="stFileUploader"] button, .stDownloadButton button {
        border-radius: 10px;
        font-weight: 650;
    }
    [data-testid="stTextArea"] textarea {
        color: var(--text-color, #111827) !important;
        -webkit-text-fill-color: var(--text-color, #111827) !important;
        caret-color: var(--text-color, #111827);
    }
    [data-testid="stAlert"] { border-radius: 14px; }
    [data-testid="stProgressBar"] > div > div { background: linear-gradient(90deg, #315efb, #39c9b5); }
    @media (max-width: 700px) {
        .block-container { padding-top: 1.2rem; }
        .hero-card { padding: 2rem 1.4rem; }
        .hero-art { display: none; }
        .profile-card { align-items: flex-start; flex-wrap: wrap; padding: 1rem; }
        .profile-divider { display: none; }
        .focus-block { width: 100%; min-width: 0; padding-left: 70px; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <section class="hero-card">
      <div class="hero-copy">
        <div class="hero-kicker"><span>●</span> IMAGE INTELLIGENCE · OCR WORKFLOW</div>
        <h1 class="hero-title">Make every image<br><em>OCR-ready.</em></h1>
        <p class="hero-description">Assess image quality, understand what may affect recognition, then extract the text in one simple workflow.</p>
        <div class="hero-steps"><span>01 &nbsp; Assess quality</span><span>02 &nbsp; Improve if needed</span><span>03 &nbsp; Extract text</span></div>
      </div>
      <div class="hero-art" aria-hidden="true">
        <div class="paper"><div class="paper-top"></div><div class="paper-line"></div><div class="paper-line short"></div><div class="paper-line"></div><div class="paper-line short"></div><div class="paper-line"></div></div>
        <div class="paper-scan"></div>
      </div>
    </section>
    <section class="profile-card">
      <div class="profile-avatar">DS</div>
      <div class="profile-copy">
        <div class="profile-kicker">BUILT BY</div>
        <div class="profile-name">Dipanshu Sharma</div>
        <div class="profile-detail">B.Tech student · IIMT University, Greater Noida (off-campus)</div>
      </div>
      <div class="profile-divider"></div>
      <div class="focus-block">
        <div class="focus-label">CURRENTLY FOCUSED ON</div>
        <span class="skill-chip">Data Structures &amp; Algorithms</span>
        <span class="skill-chip">JavaScript</span>
      </div>
    </section>
    <div class="section-kicker" style="color:#71809a; margin-bottom:.25rem;">GET STARTED</div>
    <div class="section-heading">Check an image</div>
    <p class="section-subtitle">Upload a scan, screenshot, or photo of text to begin.</p>
    """,
    unsafe_allow_html=True,
)

uploaded = st.file_uploader(
    "Choose an image",
    type=["png", "jpg", "jpeg", "tif", "tiff", "webp", "bmp"],
    help="Scans, screenshots, and photos of text are supported.",
)

if uploaded is not None:
    image_bytes = uploaded.getvalue()
    image_digest = hashlib.sha256(image_bytes).hexdigest()
    if st.session_state.get("ocr_image_digest") != image_digest:
        st.session_state["ocr_image_digest"] = image_digest
        st.session_state["ocr_result"] = None
        st.session_state["ocr_error"] = None

    try:
        result = classify_image(image_bytes)
        preview = Image.open(BytesIO(image_bytes))
    except Exception as exc:
        st.error(f"Could not analyze this image: {exc}")
    else:
        left, right = st.columns([1, 1.15], gap="large")
        with left:
            st.image(preview, caption=uploaded.name, use_container_width=True)
            dimensions = result["dimensions"]
            st.caption(f"{dimensions['width']} × {dimensions['height']} pixels")

        with right:
            if result["classification"] == "Easy":
                st.success("Likely easy for OCR", icon="✅")
            else:
                st.warning("Likely difficult for OCR", icon="⚠️")
            st.progress(result["ease_score"] / 100, text=f"OCR ease score: {result['ease_score']}/100")
            st.caption("Higher scores mean the image has more OCR-friendly characteristics.")
            st.caption(
                f"Estimated OCR effort: {result['processing_tier']} · "
                f"{result['estimated_ocr_passes']} recognition pass"
                f"{'es' if result['estimated_ocr_passes'] != 1 else ''}"
            )

        st.subheader("Image quality signals")
        signal_columns = st.columns(2)
        for index, signal in enumerate(result["signals"]):
            with signal_columns[index % 2]:
                st.markdown(f"**{signal['name']}** · {signal['score']:.0f}/100")
                st.progress(signal["score"] / 100)
                st.caption(signal["observed"])

        if result["recommendations"]:
            st.subheader("What may help")
            for recommendation in result["recommendations"]:
                st.markdown(f"- **{recommendation['signal']}:** {recommendation['action']}")
        elif result["has_text_evidence"]:
            st.info("No major image-quality problems were detected.")

        with st.expander("How this estimate works"):
            st.write(result["classifier_note"])
            st.write(
                "The estimate checks resolution, sharpness, contrast, lighting "
                "uniformity, page alignment, and simple evidence of text. It does "
                "not measure the accuracy of a particular OCR engine."
            )

        st.divider()
        st.subheader("Would you like me to perform OCR on this image?")
        st.write("Click below and I’ll extract the text and show it here.")
        if st.button("Perform OCR", type="primary", key="perform_ocr"):
            try:
                with st.spinner("Reading text from the image…"):
                    st.session_state["ocr_result"] = perform_ocr(
                        image_bytes,
                        classification=result["classification"],
                        language="eng",
                    )
                st.session_state["ocr_error"] = None
            except pytesseract.pytesseract.TesseractNotFoundError:
                st.session_state["ocr_error"] = (
                    "The Tesseract OCR engine was not found. Install Tesseract and "
                    "make sure it is available on PATH, then restart the app."
                )
                st.session_state["ocr_result"] = None
            except pytesseract.pytesseract.TesseractError as exc:
                st.session_state["ocr_error"] = f"Tesseract could not read this image: {exc}"
                st.session_state["ocr_result"] = None
            except Exception as exc:
                st.session_state["ocr_error"] = f"OCR could not be completed: {exc}"
                st.session_state["ocr_result"] = None

        if st.session_state.get("ocr_error"):
            st.error(st.session_state["ocr_error"])

        ocr_result = st.session_state.get("ocr_result")
        if ocr_result:
            st.subheader("Extracted text")
            st.caption(
                f"Language: English · Average word confidence: "
                f"{ocr_result['confidence']:.1f}% · Method: {ocr_result['method']} · "
                f"Effort: {ocr_result['processing_tier']} "
                f"({ocr_result['attempted_passes']} pass"
                f"{'es' if ocr_result['attempted_passes'] != 1 else ''})"
            )
            if ocr_result["text"]:
                st.text_area("OCR result", ocr_result["text"], height=240)
                st.download_button(
                    "Download text",
                    data=ocr_result["text"],
                    file_name="ocr_result.txt",
                    mime="text/plain",
                    key=f"download_ocr_{image_digest}",
                )
            else:
                st.warning("No text was recognized. Try cropping closer to the text or improving the image quality.")
else:
    st.markdown(
        '<div class="upload-note">Your analysis will appear here after you upload an image.</div>',
        unsafe_allow_html=True,
    )
