# Old Photograph Restoration System

> **Course:PCC-IT-502 Mini Project** — Classical Image Processing Pipeline
> Old Image Restoration System 
> Denoising · Morphological Scratch Inpainting · CLAHE Contrast Enhancement · Unsharp Masking
Institution: Haldia Institute of Technology, Department of Information Technology
Faculty guide: Arpita Shome
Academic session: 2026–2027

## Project Overview

This project implements a **multi-stage classical image processing pipeline** to digitally restore old, damaged photographs. It removes dust, film grain, and scratches, then enhances contrast and sharpness — all without any deep learning, using only well-established computer vision algorithms.

The system ships with two interfaces:
- **Streamlit Web App** (`app.py`) — interactive browser UI with live parameter sliders
- **Batch Script** (`run_batch.py`) — processes a folder of images and exports a CSV metrics report

---

## Pipeline Stages

```
Input Image
    │
    ▼
1. Grayscale Conversion       ← preprocess.py
    │
    ▼
2. Denoising                  ← denoise.py
   ├─ Median Filter           (removes salt-and-pepper dust specks)
   └─ Bilateral Filter        (smooths film grain, preserves edges)
    │
    ▼
3. Scratch Detection          ← restore.py
   └─ Morphological Top-Hat + Binary Threshold → Scratch Mask
    │
    ▼
4. Inpainting                 ← restore.py
   └─ Telea Fast Marching Algorithm (fills scratch regions)
    │
    ▼
5. Contrast Enhancement       ← enhance.py
   └─ CLAHE on L-channel (LAB color space)
    │
    ▼
6. Sharpening                 ← sharpen.py
   └─ Unsharp Masking + Laplacian Edge Map
    │
    ▼
Restored Output Image
```

---

## Project Structure

```
Image_Project/
├── app.py                  # Streamlit web application
├── run_batch.py            # Batch processing script with CSV metrics export
├── requirements.txt        # Python dependencies
├── dataset/
│   ├── original/           # Place input damaged photos here
│   ├── ground_truth/       # Optional: clean reference images for PSNR/MSE
│   └── results/            # Output: restored images + 6-panel grids + CSV
└── src/
    ├── pipeline.py         # Orchestrates the full restoration pipeline
    ├── preprocess.py       # Image loading, resizing, color space conversions
    ├── denoise.py          # Median filter + Bilateral filter
    ├── restore.py          # Scratch detection (Top-Hat) + Telea inpainting
    ├── enhance.py          # CLAHE contrast enhancement
    ├── sharpen.py          # Unsharp masking + Laplacian edge detection
    └── metrics.py          # MSE and PSNR calculation
```

---

## Installation

**1. Clone the repository and open the project folder:**
```bash
cd Image_Project
```

**2. Create and activate the virtual environment:**
```bash
python -m venv venv
# Windows
venv\Scripts\activate
```

**3. Install dependencies:**
```bash
pip install -r requirements.txt
```

---

## Usage

### Web App (Interactive)

```bash
streamlit run app.py
```

Open your browser at `http://localhost:8501`. Use the sidebar sliders to tune every pipeline parameter in real time and download the restored image.

**Sidebar Controls:**

| # | Parameter | Effect |
|---|-----------|--------|
| 1 | Median Filter Kernel | Controls dust/speck removal strength |
| 2 | Bilateral Filter Strength | Controls film grain smoothing |
| 3 | Scratch Detection Kernel | Size of morphological structuring element |
| 4 | Scratch Sensitivity Threshold | How aggressively scratches are detected |
| 5 | Inpainting Radius | Neighborhood used to fill scratch regions |
| 6 | CLAHE Contrast Limit | Clip limit for adaptive histogram equalization |
| 7 | Unsharp Mask Strength | Edge sharpening intensity |

### Batch Processing

Place your damaged images in `dataset/original/`, then run:

```bash
python run_batch.py
```

Outputs saved to `dataset/results/`:
- `<name>_restored.png` — final restored image
- `<name>_grid.png` — 6-panel comparison figure (for report/PPT)
- `evaluation_metrics.csv` — MSE, PSNR, and processing time per image

> If `dataset/original/` is empty, the script automatically generates a synthetic damaged test image so you can verify the pipeline works immediately.

---

## Evaluation Metrics

| Metric | Description |
|--------|-------------|
| **MSE** | Mean Squared Error — lower is better |
| **PSNR (dB)** | Peak Signal-to-Noise Ratio — higher is better |
| **Processing Time (s)** | Wall-clock time for each method |

The proposed pipeline is compared against **Method 1** (basic Gaussian blur + Histogram Equalization) on both metrics.

---

## Dependencies

```
opencv-python==4.9.0.80
numpy==1.26.4
matplotlib==3.8.4
scikit-image==0.22.0
streamlit==1.32.2
pandas==2.2.1
```

---

## Techniques Used

| Technique | Purpose |
|-----------|---------|
| Median Filter | Salt-and-pepper noise (dust) removal |
| Bilateral Filter | Film grain smoothing with edge preservation |
| Morphological Top-Hat Transform | Scratch and crease detection |
| Telea Inpainting | Structural scratch repair |
| LAB Color Space + CLAHE | Perceptually uniform contrast enhancement |
| Unsharp Masking | Detail and edge sharpening |
| Laplacian Edge Detection | Edge visualization for intermediate report stages |

---

## Course Info

- **Subject:** PCC-IT-502 — Image Processing
- **Type:** Mini Project
- **Algorithm paradigm:** Classical Computer Vision (no deep learning)

- ---

## Technologies Used

- **Python:** Main programming language used for the project.
- **OpenCV:** Used for image processing and restoration.
- **Streamlit:** Used to create an interactive web interface.
- **Image Processing Techniques:**
  - Image Denoising
  - Morphological Scratch Inpainting
  - CLAHE Contrast Enhancement
  - Unsharp Masking

## Future Improvements

- Improve scratch detection and removal.
- Enhance restoration quality for severely damaged photographs.
- Improve the user interface and user experience.
