# OCR Difficulty Checker
Live app: https://dipanshu-ocr-difficulty-checker-qumbqdaztckyaytb5avqus.streamlit.app/
A small image-upload app that estimates whether an image is likely to be easy or difficult for OCR. It reports an OCR ease score, explains the image-quality signals behind the result, and suggests preprocessing steps for weak signals.

## Run it

From this folder, install the dependencies and start the app:

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Then open the local URL printed by Streamlit and upload a PNG, JPEG, TIFF, WebP, or BMP image. After the difficulty result, click **Perform OCR** to extract and display the text. You can also download the extracted text as a `.txt` file.

OCR uses Tesseract with the English (`eng`) language model. The Python package is included in `requirements.txt`; the separate Tesseract engine must also be installed and available on PATH. See the [official Tesseract installation guide](https://github.com/tesseract-ocr/tessdoc/blob/main/Installation.md). Easy images use one OCR pass on the original. Difficult images use four passes total: the original, a contrast-enhanced version, an adaptive-threshold version, and an Otsu-threshold version. The app returns the result with the highest average word confidence.

The low/high effort label is a compute-workload estimate based on OCR pass count (one versus four). It is not a measurement of electrical energy; actual power use depends on the device and runtime.

## What it checks

- Image resolution
- Text sharpness / blur
- Foreground-to-background contrast
- Uneven lighting or shadows
- Approximate page skew
- Simple evidence of character-like regions

Before there is enough feedback, the class is **Easy** at an ease score of 60 or higher when text-like regions are found; otherwise it is **Difficult**. Low-scoring signals are accompanied by suggested actions such as rescanning, deskewing, or applying adaptive thresholding.

## Classifier behavior

The site uses image-quality signals to estimate OCR difficulty. It does not currently collect user feedback. If a previously trained model is supplied in `data/ocr_model.json`, the classifier can use it; otherwise it uses the heuristic. The score is not OCR-engine confidence or a guarantee of recognition accuracy.

The reusable classifier function is `classify_image(image_bytes)` in `ocr_difficulty.py`. The optional model-training utilities are in `ocr_learning.py`. The OCR function is `perform_ocr(image_bytes, classification="Easy", language="eng")` in `ocr_engine.py`.

## Deploy for free

Streamlit Community Cloud can host this app at a public `streamlit.app` URL. Put the project files in a GitHub repository, then sign in at [share.streamlit.io](https://share.streamlit.io), choose **Create app**, and select the repository, `main` branch, and `app.py` entrypoint. Keep `requirements.txt` and `packages.txt` at the repository root; the latter installs the Tesseract engine. Do not upload your `.venv` or local `data/` folder.

Community Cloud does not guarantee that files created while an app is running will persist. If you later add feedback collection, store shared labels in a hosted database or storage service so they survive cloud restarts.
