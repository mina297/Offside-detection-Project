# ⚽ Offside Detection

**Image Processing Course · Fall 2026 · Project 94 · Team 55**

![Status](https://img.shields.io/badge/Status-In%20Planning-yellow)
![Methodology](https://img.shields.io/badge/Methodology-CRISP--DM-blue)
![Approach](https://img.shields.io/badge/Approach-Classical%20Image%20Processing-green)
![Python](https://img.shields.io/badge/Python-Planned-3776AB?logo=python&logoColor=white)

## Overview

Offside Detection is an academic computer vision project that aims to identify potential offside positions in football using traditional digital image processing and classical machine learning.

The project is designed to apply relevant concepts from the Image Processing course while keeping the solution simple, explainable, and consistent with the course curriculum. It is an educational prototype, not a replacement for professional refereeing or VAR systems.

## Project Objectives

- Analyze football images or selected video frames at the moment a teammate plays the ball.
- Detect relevant players and distinguish between the attacking and defending teams.
- Locate the ball and estimate relevant player positions.
- Determine and visualize an approximate offside reference line.
- Identify potential offside positions and report uncertain cases.
- Evaluate the solution against annotated examples and document its limitations.

An offside position is not necessarily an offside offence. The initial prototype will focus on positional analysis, rather than judging subsequent involvement in active play.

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
| 1. Business Understanding | Define the problem, objectives, requirements, scope, constraints and success criteria. | 🟡 In progress |
| 2. Data Understanding | Research datasets, inspect images and annotations, assess suitability. | 🟡 Preliminary research only |
| 3. Data Preparation | Select, label, preprocess and split data as needed. | ⚪ Pending |
| 4. Modeling | Implement approved image processing, classical ML and offside position logic. | ⚪ Pending |
| 5. Evaluation | Test individual stages, evaluate predictions and analyze errors. | ⚪ Pending |
| 6. Deployment | Deliver a runnable prototype, documentation and presentation. | ⚪ Pending |

## Proposed Technical Approach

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

This is a provisional pipeline. Its individual methods will be selected after inspecting the dataset and confirming that they are covered by the course or otherwise permitted by the instructor.

## Curriculum Alignment

| Course topic | Planned role |
| --- | --- |
| Image acquisition | Obtain input images or selected frames. |
| Image enhancement | Apply only if brightness or contrast problems justify it. |
| Image restoration | Apply only if identifiable degradation requires it. |
| Region-based segmentation | Investigate thresholding or region growing to isolate relevant regions. |
| Boundary-based segmentation | Investigate line or edge detection if needed. |
| Image description | Extract useful descriptors such as area, perimeter and compactness. |
| Object recognition | Assign meaningful labels using permitted features and classical ML. |
| Color processing | Consider for team identification; verify specific methods against course materials. |
| Image compression | Not planned; unrelated to the core detection objective. |

### Academic constraints

- Use only necessary, curriculum-approved techniques.
- Use classical machine learning rather than deep learning.
- Do not use YOLO, CNNs or pretrained deep learning models.
- Do not add advanced algorithms or unnecessary dependencies without instructor approval.
- Keep all technical decisions understandable and reproducible.

The exact classifier, color-processing methods and position-estimation approach are not finalized.

## Dataset

Dataset selection is currently pending. Candidate data should contain clear football scenes with distinguishable team uniforms, visible players and ball, relevant pitch markings, and reliable annotations or manually verified labels.

Initial experiments should use controlled camera angles and selected frames. Arbitrary broadcast views, occlusion and perspective distortion may require techniques beyond the approved curriculum; such cases should be treated as limitations rather than silently producing unreliable decisions.

No dataset has been finalized, and no training or evaluation results are available yet.

## Repository Structure

```text
Offside-detection-Project/
├── Offside_Detection.ipynb   # Main notebook: full pipeline organised by CRISP-DM phase
├── app.py                    # Flask web app (upload a video, get the results)
├── templates/
│   └── index.html            # Web page
├── static/
│   ├── styles.css
│   ├── script.js
│   └── images/               # Images used by the web page and README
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

Run the web app and open <http://localhost:3000>:

```bash
python app.py
```

Open `Offside_Detection.ipynb` in VS Code or Jupyter to follow the pipeline step by step.

## Planned Tools

| Tool | Purpose |
| --- | --- |
| Python | Implementation |
| NumPy | Image arrays and numerical operations |
| OpenCV | Approved image processing operations and visualization |
| Matplotlib | Visual inspection and result presentation |
| Jupyter Notebook | Experiments and documentation, if useful |

A classical ML library will be selected only after the permitted classifier is confirmed. Installation and execution instructions will be added once a runnable implementation exists.

## Evaluation Plan

The project will evaluate player and ball detection, team classification, and final offside position predictions against reference annotations. Testing should include onside, offside, near-level and uncertain situations, as well as relevant variations in image quality.

Metrics and acceptance thresholds will be finalized during Business Understanding and Data Understanding. Actual results will be reported after testing on held-out data; no performance claims are made at this stage.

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
- Dataset sources and technical references will be added once selected and verified.

---

*Academic project — Image Processing, Fall 2026.*
