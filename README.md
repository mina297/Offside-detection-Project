<div align="center">

# ⚽ Offside Detection

**Classical computer vision for football offside position analysis**

An Image Processing project at Misr International University, built with Python, OpenCV and Streamlit.

<a href="https://offside-detection-project.streamlit.app/">
  <img src="https://img.shields.io/badge/LAUNCH%20LIVE%20DEMO-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Launch live Streamlit demo">
</a>

![Python](https://img.shields.io/badge/Python-3.14-3776AB?style=flat-square&logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Classical%20CV-5C3EE8?style=flat-square&logo=opencv&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Numerical%20Processing-013243?style=flat-square&logo=numpy&logoColor=white)
![Methodology](https://img.shields.io/badge/Methodology-CRISP--DM-2D7D56?style=flat-square)
![Deployment](https://img.shields.io/badge/Deployment-Streamlit%20Cloud-2D7D56?style=flat-square)

**[Live Demo](https://offside-detection-project.streamlit.app/) · [Pipeline](#how-it-works) · [Results](#evaluation-results) · [Documentation](#project-deliverables) · [Installation](#run-locally)**

<img src="assets/offside-rule.png" alt="Schematic football pitch demonstrating the ball, second-last opponent, goalkeeper and offside reference line" width="100%">

<sub>Illustrative offside geometry, independent of the broadcast dataset.</sub>

</div>

## Project overview

Offside Detection estimates potential offside positions from a football photograph taken at the assumed moment a teammate plays the ball. It uses colour processing, region and boundary segmentation, shape descriptors, classical clustering and projective geometry. The system reports one of three outcomes.

| Outcome | Interpretation |
| :--- | :--- |
| **Potential Offside** | An estimated attacker is clearly beyond the computed offside reference, within the opponents' half. |
| **Onside** | The identified attackers are behind the reference or halfway line. |
| **Uncertain** | Required evidence is missing, ambiguous or too close to the tolerance boundary. |

The project is an educational prototype. A single photograph assumes pass timing, and estimated foot positions approximate the eligible body parts used by the positional rule. Assessing involvement in active play requires additional evidence.

## Live application

**[Open the deployed Streamlit application →](https://offside-detection-project.streamlit.app/)**

The application runs on Streamlit Community Cloud and accepts uploaded match photographs. Four tabs make the pipeline and its decisions inspectable.

| Interface | Function |
| :--- | :--- |
| Results | Visualize detected players, teams, the estimated offside reference and the decision. |
| Processing stages | Inspect pitch masks, morphological processing, jersey classification, ball candidates and Hough lines. |
| Calibration | Click the ball ground position, goalkeeper and goal-parallel lines when automatic estimates are unresolved. |
| Technical details | Review detected candidates and development and held-out evaluation measurements. |

The app also supports downloading the annotated result. Local development examples are available after rebuilding the dataset.

## How it works

```mermaid
flowchart TD
    A["Football photograph"] --> B["Pitch segmentation<br/>Adaptive HSV + morphology"]
    B --> C["Player detection<br/>8-connected components + shape filters"]
    C --> D["Team classification<br/>HSV jersey histograms + K-means"]
    B --> E["Ball detection<br/>Brightness + shape descriptors"]
    B --> F["Pitch geometry<br/>Canny + Hough lines + vanishing point"]
    D --> G["Attacking direction and goalkeeper"]
    E --> G
    F --> G
    G --> H["Offside rule<br/>Second-last opponent, ball and tolerance"]
    H --> I["Potential Offside / Onside / Uncertain"]
    classDef input fill:#DCEFE3,stroke:#1B654A,color:#133D2D,stroke-width:2px
    classDef process fill:#F0F6F1,stroke:#68A782,color:#133D2D
    classDef result fill:#1B654A,stroke:#164B38,color:#FFFFFF,stroke-width:2px
    class A input
    class B,C,D,E,F,G,H process
    class I result
```

### Image Processing course concepts

| Pipeline stage | Classical techniques |
| :--- | :--- |
| Pitch recognition | Adaptive HSV thresholding, opening, closing, largest connected component and convex hull |
| Player detection | Region-based segmentation, 8-connectivity, area, aspect ratio, perimeter, extent and compactness |
| Team classification | HSV colour histograms and K-means clustering with outlier rejection |
| Ball detection | Bright-region thresholding, connected components and shape filtering |
| Perspective estimation | Canny edge detection, probabilistic Hough transform and line intersections |
| Position assessment | Projective coordinates and a rule-based knowledge base |

All detection functions operate on image pixels and optional disclosed user calibration. Ground-truth annotations are used exclusively for evaluation. The project uses classical computer vision and classical unsupervised clustering, with no neural networks or pretrained detectors.

## Dataset

The project uses the football broadcast-photo dataset from Panse and Mahabaleshwarkar, *A Dataset & Methodology for Computer Vision based Offside Detection in Soccer*, ACM MMSports 2020.

| Retained photographs | Development set | Held-out test set | Similarity groups |
| :---: | :---: | :---: | :---: |
| **430** | **301 (70%)** | **129 (30%)** | **287** |

The original 482 photographs were reduced by excluding 30 skipped images and 22 exact duplicates. Near-duplicate frames were grouped before splitting so corresponding views would stay in the same split. Player annotations provide team, goalkeeper and body keypoints. Independent ball coordinates and offside reference labels require manual annotation.

[Dataset source](https://github.com/Neerajj9/Computer-Vision-based-Offside-Detection-in-Soccer) · [Data preparation and annotation details](data/README.md)

## Evaluation results

The algorithms and thresholds were selected on 301 development images and frozen before evaluation on all 129 held-out photographs.

| Metric | Development | Held-out test |
| :--- | ---: | ---: |
| Player detection precision (IoU ≥ 0.30) | 86.5% | 83.8% |
| Player detection recall (IoU ≥ 0.30) | 76.0% | 67.4% |
| Player detection F1 (IoU ≥ 0.30) | 80.9% | **74.7%** |
| Player detection F1 (IoU ≥ 0.50) | 68.9% | 63.6% |
| Team classification accuracy among matched outfield players | 94.6% | **94.0%** |
| End-to-end correct outfield detection and grouping | 74.3% | **66.8%** |
| Automatic offside decision coverage | 1/301 | **0/129** |

The held-out evaluation matched 1,156 of 1,715 annotated players at IoU ≥ 0.30, with 224 unmatched detections and 559 missed annotations. Matched outfield accuracy represents 1,066 of 1,134 matched outfield players. End-to-end accuracy includes missed player detections.

> [!IMPORTANT]
> All 129 held-out photos returned **Uncertain** in automatic mode. Ball and goalkeeper detection remain the main bottlenecks. Ball localization accuracy and final offside classification accuracy require human reference labels and are unavailable. Manual calibration allows the reference geometry to be explored when automatic evidence is unresolved.

Ten controlled checks of the offside rule and projective geometry passed. Full experiments, diagnostic counts and confusion matrices are documented in the [notebook](Offside_Detection.ipynb) and [technical report](Documents/Offside%20Detection%20-%20PDF%20Documentation.pdf).

## Project methodology

The notebook follows **CRISP-DM (Cross-Industry Standard Process for Data Mining)**.

| Phase | Project activity |
| :--- | :--- |
| 1. Business Understanding | Define the positional offside problem, assumptions and limitations. |
| 2. Data Understanding | Inspect broadcast photographs and player keypoints. |
| 3. Data Preparation | Remove duplicates, group similar frames and create the development/test split. |
| 4. Modeling | Develop and compare the classical image-processing stages. |
| 5. Evaluation | Measure player and team results on the held-out dataset and report decision coverage. |
| 6. Deployment | Deliver the publicly hosted Streamlit application, report and presentation. |

## Project deliverables

| Resource | Description |
| :--- | :--- |
| [Live Streamlit Demo](https://offside-detection-project.streamlit.app/) | Public interactive application |
| [Main Jupyter Notebook](Offside_Detection.ipynb) | Implementation, visualizations and experimental evaluation |
| [Technical Documentation (PDF)](Documents/Offside%20Detection%20-%20PDF%20Documentation.pdf) | Full methodology, implementation and results |
| [PowerPoint Presentation](Documents/Offside%20Detection%20PPT.pptx) | Project presentation and live-demo overview |
| [Discussion Guide](Documents/Project%20Discussion%20Guide.md) | Algorithm explanations and project discussion preparation |

## Run locally

### 1. Clone and install dependencies

```powershell
git clone https://github.com/mina297/Offside-detection-Project.git
cd Offside-detection-Project
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Python 3.14 is the development environment. On Linux and macOS, use `.venv/bin/python` in place of `.\.venv\Scripts\python.exe`. The requirements file uses headless OpenCV on Linux for server compatibility.

### 2. Start Streamlit

```powershell
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

Open `http://localhost:8501` in your browser. The application accepts uploaded photographs without a local dataset.

### 3. Optional: reproduce the dataset and evaluation

```powershell
.\.venv\Scripts\python.exe data/prepare_dataset.py
```

Open `Offside_Detection.ipynb` in VS Code or Jupyter and run the notebook to reproduce the documented experiments. Broadcast images and raw annotations are excluded from Git because of redistribution restrictions.

The local annotation interface allows independent human ball and offside labels to be saved without showing the model's predictions.

```powershell
.\.venv\Scripts\python.exe -m streamlit run data/annotate_ground_truth.py --server.port 8502
.\.venv\Scripts\python.exe data/evaluate_manual_labels.py
```

The second command evaluates human labels against the frozen predictions saved by the held-out evaluation cell.

## Repository structure

```text
Offside-detection-Project/
├── Offside_Detection.ipynb     # CRISP-DM experiments and evaluation
├── offside_pipeline.py         # Shared computer vision functions
├── streamlit_app.py            # Interactive public application
├── .streamlit/config.toml      # Application theme
├── assets/
│   └── offside-rule.png        # Original schematic illustration
├── data/
│   ├── prepare_dataset.py      # Reproduce the dataset split
│   ├── annotate_ground_truth.py
│   ├── evaluate_manual_labels.py
│   ├── annotations/            # Evaluation references
│   └── README.md               # Dataset details
├── Documents/                  # Report, presentation and discussion guide
├── requirements.txt
└── README.md
```

## Author

| | |
| :--- | :--- |
| **Student** | Mina Samaan Zakaria |
| **University** | Misr International University (MIU) |
| **Course** | Image Processing — Fall 2026 |
| **Project** | 94 — Offside Detection |
| **Team** | 55 |

## References

- Panse, N. and Mahabaleshwarkar, A., *A Dataset & Methodology for Computer Vision based Offside Detection in Soccer*, ACM MMSports 2020. [Dataset repository](https://github.com/Neerajj9/Computer-Vision-based-Offside-Detection-in-Soccer).
- IFAB, *Laws of the Game*, Law 11 — Offside. The notebook implements a simplified positional rule.
- MIU Image Processing course materials and project specification, Fall 2026.

---

<div align="center">
  <strong>Offside Detection · MIU Image Processing · Team 55</strong><br>
  <a href="https://offside-detection-project.streamlit.app/">Try the live application</a>
</div>
