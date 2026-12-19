# ⚽ Offside Detection

**Image Processing Course · Fall 2026 · Project 94 · Team 55**

![Status](https://img.shields.io/badge/Status-Prototype-green)
![Methodology](https://img.shields.io/badge/Methodology-CRISP--DM-blue)
![Approach](https://img.shields.io/badge/Approach-Classical%20Image%20Processing-green)
![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)

## Overview

Offside Detection is an academic computer vision project that aims to identify potential offside positions in football using traditional digital image processing and classical machine learning.

The project is designed to apply relevant concepts from the Image Processing course while keeping the solution simple, explainable, and consistent with the course curriculum. It is an educational prototype, not a replacement for professional refereeing or VAR systems.

## Project Objectives

- Analyze football photographs assumed to show the moment a teammate plays the ball.
- Detect relevant players and distinguish between the attacking and defending teams.
- Locate the ball and estimate relevant player positions.
- Determine and visualize an approximate offside reference line.
- Identify potential offside positions and report uncertain cases.
- Evaluate the solution against annotated examples and document its limitations.

The prototype estimates potential offside positions. Judging active involvement and verifying the exact instant of the pass require additional evidence.

## Project Methodology

The project follows **CRISP-DM (Cross-Industry Standard Process for Data Mining)**, an iterative methodology that organizes development from problem definition to final delivery.

```mermaid
flowchart TD
    A[1. Business Understanding] --> B[2. Data Understanding]
    B --> C[3. Data Preparation]
    C --> D[4. Modeling]
    D --> E[5. Evaluation]
    E --> F[6. Deployment]
    E -. Refine .-> C
    E -. Reassess .-> A
```

| Phase | Main activities | Status |
| --- | --- | --- |
| 1. Business Understanding | Define the problem, objectives, requirements, scope, constraints and success criteria. | Completed |
| 2. Data Understanding | Research datasets, inspect images and annotations, assess suitability. | Completed |
| 3. Data Preparation | Select, deduplicate and split data. | Completed; manual offside labels pending |
| 4. Modeling | Implement classical image processing, clustering and offside position logic. | Implemented |
| 5. Evaluation | Test individual stages, evaluate predictions and analyze errors. | Development diagnostics completed; held-out evaluation pending |
| 6. Deployment | Deliver a runnable local prototype, documentation and presentation. | Streamlit demo implemented |

## Technical Approach

```mermaid
flowchart TD
    A[Football image or selected frame] --> B[Image acquisition]
    B --> C[Preprocessing if necessary]
    C --> D[Image segmentation]
    D --> E[Feature extraction]
    E --> F[Player and ball recognition / team classification]
    F --> G[Position estimation]
    G --> H[Rule-based offside position analysis]
    H --> I[Annotated result]
```

The implementation uses an adaptive HSV grass mask, morphological processing, connected components, HSV jersey histograms, K-means clustering, ball shape filtering, Hough lines and projective geometry. The offside rule returns an uncertain result when required evidence is unresolved.

## Curriculum Alignment

| Course topic | Role |
| --- | --- |
| Image acquisition | Load match photographs. |
| Image enhancement | Apply only if brightness or contrast problems justify it. |
| Image restoration | Apply only if identifiable degradation requires it. |
| Region-based segmentation | HSV thresholding and 8-connected components. |
| Boundary-based segmentation | Canny and probabilistic Hough line detection. |
| Image description | Extract useful descriptors such as area, perimeter and compactness. |
| Object recognition | Assign meaningful labels using permitted features and classical ML. |
| Color processing | Grass hue estimation and jersey histograms. |

### Academic constraints

- Use only necessary, curriculum-approved techniques.
- Use classical machine learning rather than deep learning.
- Do not use YOLO, CNNs or pretrained deep learning models.
- Do not add advanced algorithms or unnecessary dependencies without instructor approval.
- Keep all technical decisions understandable and reproducible.

## Dataset

The Panse and Mahabaleshwarkar football offside dataset contains 430 retained broadcast photographs after skipped images and exact duplicates are removed. The group-based split contains 301 development photos and 129 held-out test photos. Player keypoints are available for evaluation. Ball, attacking direction, and offside ground-truth labels require manual annotation. See [data/README.md](data/README.md).

## Repository Structure

```text
Offside-detection-Project/
├── Offside_Detection.ipynb   # Main notebook: full pipeline organised by CRISP-DM phase
├── offside_pipeline.py       # Shared classical image-processing algorithms
├── streamlit_app.py          # Interactive image upload and calibration demo
├── .streamlit/config.toml    # Local application theme
├── data/
│   ├── README.md             # Dataset description, source and split rules
│   ├── prepare_dataset.py    # Downloads the dataset and builds the train/test split
│   ├── annotations/
│   │   ├── split.csv         # Split and similarity group of every image
│   │   └── ground_truth.csv  # Manual offside ground truth (evaluation only)
│   ├── train/                # 301 development images (not in Git)
│   ├── test/                 # 129 held-out test images (not in Git)
│   ├── videos/               # Earlier video clips (not in Git)
│   └── video_sources.csv     # Sources and licences of the video clips
├── Documents/                # Course documents, report and presentation
├── requirements.txt
└── README.md
```

Images and videos are not committed to GitHub because their licences do not allow redistribution. Rebuild the image dataset with `python data/prepare_dataset.py`.

## Setup Instructions

From the project root:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Open `Offside_Detection.ipynb` in VS Code or Jupyter to follow the pipeline step by step.

### Streamlit demonstration

Run the local application from the project folder:

```bash
python -m streamlit run streamlit_app.py
```

Open the local URL shown in the terminal. Choose a development example or upload a football photograph. The Results, Processing stages, Calibration, and Technical details tabs display the estimated offside decision and supporting image processing outputs. In Manual calibration mode, select the attacking team and direction, then click the ball ground point, goalkeeper feet and two goal-parallel lines when those estimates are unresolved. The example calibration from notebook section 4.8 can be loaded for `191.jpg`.

The notebook and the application share the detector in `offside_pipeline.py`. On the 301 development photographs, the player detector achieved 80.9% F1 at IoU ≥ 0.30, and matched outfield team accuracy was 94.6%. The integrated automatic pipeline produced one non-uncertain result. The accuracy of that result is unverified, and the final test set is still reserved for held-out evaluation after manual annotation.

### Streamlit Community Cloud

The app can use the repository `mina297/Offside-detection-Project`, branch `main`, and entrypoint `streamlit_app.py`. Select Python 3.14 in Advanced settings to match the development environment. The requirements file installs headless OpenCV on Linux and desktop OpenCV on other systems. The hosted app accepts user-uploaded photographs without requiring the local dataset. The development examples remain local because the broadcast dataset licence restricts redistribution.

## Tools

| Tool | Purpose |
| --- | --- |
| Python | Implementation |
| NumPy | Image arrays and numerical operations |
| OpenCV | Approved image processing operations and visualization |
| Matplotlib | Visual inspection and result presentation |
| Jupyter Notebook | Experiments and documentation |
| Streamlit | Local interactive demonstration |

## Evaluation Plan

The project will evaluate player and ball detection, team classification, and final offside position predictions against reference annotations. Testing should include onside, offside, near-level and uncertain situations, as well as relevant variations in image quality.

Development measurements are documented in the notebook. The held-out test set remains reserved for final evaluation after manual annotation.

## Project Information

| Field | Details |
| --- | --- |
| University | Misr International University (MIU) |
| Course | Image Processing |
| Semester | Fall 2026 |
| Project | 94 — Offside Detection |
| Team | 55 |
| Student | Mina Samaan Zakaria |
| Submission deadline | December 19, 2026 |
| Assessment | Implementation, Testing, Documentation, Presentation (10 marks total) |

## References

- Course project specification, *Image Processing Projects*, Fall 2026 (pages 1 and 44).
- Course lectures on image acquisition, enhancement, restoration, segmentation, representation and description.
- Panse and Mahabaleshwarkar, *A Dataset & Methodology for Computer Vision based Offside Detection in Soccer*, ACM MMSports 2020. [Dataset repository](https://github.com/Neerajj9/Computer-Vision-based-Offside-Detection-in-Soccer).

---

*Academic project — Image Processing, Fall 2026.*
