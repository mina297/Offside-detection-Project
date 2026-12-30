<div align="center">

<a href="https://offside-detection-project.streamlit.app/">
  <img src="assets/readme/banner.svg" alt="Offside Detection. One photo, classical computer vision, zero neural networks. A football pitch in perspective with a magenta offside line." width="100%">
</a>

<a href="https://offside-detection-project.streamlit.app/"><img src="https://img.shields.io/badge/Try_the_live_demo-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Try the live demo"></a>
<a href="Offside_Detection.ipynb"><img src="https://img.shields.io/badge/Open_the_notebook-17603F?style=for-the-badge&logo=jupyter&logoColor=white" alt="Open the notebook"></a>
<a href="Documents/Offside%20Detection%20-%20PDF%20Documentation.pdf"><img src="https://img.shields.io/badge/Read_the_report-0E2A20?style=for-the-badge&logo=readthedocs&logoColor=white" alt="Read the report"></a>

![Python 3.14](https://img.shields.io/badge/Python-3.14-3776AB?style=flat-square&logo=python&logoColor=white)
![OpenCV 5.1](https://img.shields.io/badge/OpenCV-5.1-5C3EE8?style=flat-square&logo=opencv&logoColor=white)
![NumPy 2.5](https://img.shields.io/badge/NumPy-2.5-013243?style=flat-square&logo=numpy&logoColor=white)
![Streamlit 1.68](https://img.shields.io/badge/Streamlit-1.68-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)

[See it work](#see-it-work) · [How it works](#how-it-works) · [Results](#results) · [Experiments](#experiments-behind-the-design) · [Run it](#run-it-locally)

</div>

---

Give it a football photo taken at the moment of a pass. It finds the pitch, the players, both teams, the ball and the camera perspective, then applies the offside rule and answers **Potential Offside**, **Onside** or **Uncertain**.

Every step is classical image processing: colour, morphology, connected components, K-means, Hough lines and projective geometry. There are no pretrained detectors, so every decision can be traced back to pixels.

<div align="center">
<table>
<tr>
<td align="center" width="25%"><h3>99.9%</h3>of players' feet kept<br>inside the pitch mask</td>
<td align="center" width="25%"><h3>94.0%</h3>team accuracy on<br>matched outfield players</td>
<td align="center" width="25%"><h3>74.7%</h3>player detection F1<br>at IoU ≥ 0.30</td>
<td align="center" width="25%"><h3>129</h3>held-out photos,<br>thresholds frozen</td>
</tr>
</table>
</div>

## See it work

<img src="assets/readme/result-onside.jpg" alt="Liverpool against Crystal Palace. Both teams are boxed in different colours, the ball is circled in yellow and a magenta offside line passes through the ball." width="100%">

**Verdict: Onside.** This is the pipeline's own output on a held-out test photo, with no manual input. The ball is nearer the goal than the last outfield defender, so the magenta offside line passes through the ball. The player on the ball is the passer and is not judged. Every other detected Liverpool player is behind the line.

<sub>Blue: Liverpool · Red: Crystal Palace · Yellow: ball · Green: goal mouth · Magenta: offside line</sub>

## How it works

The same photo, one stage at a time:

<table>
<tr>
<td width="50%"><img src="assets/readme/stage-1-grass.jpg" alt="Two-tone grass mask with players visible as dark silhouettes"><br><b>1. Find the grass</b><br>Take the photo's own dominant green hue and keep pixels within ±12 of it.</td>
<td width="50%"><img src="assets/readme/stage-2-pitch.jpg" alt="Pitch area kept bright while most of the stands are dimmed"><br><b>2. Recover the pitch</b><br>Opening, closing, largest component, then a convex hull to fill the holes left by players.</td>
</tr>
<tr>
<td width="50%"><img src="assets/readme/stage-3-players.jpg" alt="White player silhouettes on a dark background with the pitch lines removed"><br><b>3. Isolate the players</b><br>Remove thin white lines, then keep 8-connected blobs whose shape fits a player.</td>
<td width="50%"><img src="assets/readme/stage-4-teams.jpg" alt="Players boxed in red or blue by team, with a small white torso box inside each"><br><b>4. Separate the teams</b><br>Build an HSV histogram of each torso and split them with K-means, k = 2.</td>
</tr>
<tr>
<td width="50%"><img src="assets/readme/stage-5-ball.jpg" alt="Sixteen ball candidates circled in orange with the selected ball in yellow"><br><b>5. Pick out the ball</b><br>Score small bright blobs on shape, size and surrounding grass. Choose one only if it clearly wins.</td>
<td width="50%"><img src="assets/readme/stage-6-geometry.jpg" alt="Detected line segments in cyan, goal-parallel lines in magenta and the goal mouth in green"><br><b>6. Read the perspective</b><br>Canny and Hough find straight lines. The goal-parallel ones meet at a vanishing point.</td>
</tr>
</table>

### From pixels to a verdict

```mermaid
flowchart LR
    A([Photo]) --> B[Pitch]
    B --> C[Players] --> D[Teams]
    B --> E[Ball]
    B --> F[Lines and<br/>vanishing point]
    D --> G{Offside rule}
    E --> G
    F --> G
    G --> H([Potential Offside])
    G --> I([Onside])
    G --> J([Uncertain])
    classDef step fill:#17603F,stroke:#A8DDBD,color:#FFFFFF
    classDef rule fill:#8A1F78,stroke:#FF9BEC,color:#FFFFFF
    classDef io fill:#0E2A20,stroke:#A8DDBD,color:#FFFFFF
    class B,C,D,E,F step
    class G rule
    class A,H,I,J io
```

**Comparing depth.** In a photo, "nearer the goal" is not the same as "further right". Each ground point $(x, y)$ is slid along its line through the vanishing point $(v_x, v_y)$ down to one shared reference row, so all players can be compared on a single axis:

```math
q = v_x + (x - v_x) \cdot \frac{y_{ref} - v_y}{y - v_y}
```

**Applying the rule.** The offside line passes through the ball or the second-last opponent, whichever is nearer the goal. If the goalkeeper is not detected, they are assumed to be the last opponent.

<img src="assets/offside-rule.png" alt="Top-down pitch diagram with the offside line through the second-last opponent and one attacker beyond it" width="100%">

| Verdict | When |
| :--- | :--- |
| 🚩 **Potential Offside** | An attacker is clearly beyond the line, in the opponents' half |
| ✅ **Onside** | Every judged attacker is clearly behind the line, or in their own half |
| ⚠️ **Uncertain** | Evidence is missing, or an attacker is too close to the line to call |

## Results

Every threshold was chosen on 301 development photos, then frozen before scoring the 129 test photos.

| Metric | Development | Held-out test |
| :--- | ---: | ---: |
| Annotated feet inside the pitch mask | 99.9% | **99.9%** |
| Team accuracy, matched outfield players | 94.6% | **94.0%** |
| Player precision, IoU ≥ 0.30 | 86.5% | **83.8%** |
| Player recall, IoU ≥ 0.30 | 76.0% | **67.4%** |
| Player F1, IoU ≥ 0.30 | 80.9% | **74.7%** |
| Player F1, IoU ≥ 0.50 | 68.9% | **63.6%** |
| Outfield players detected *and* given the right team | 74.3% | **66.8%** |
| Photos given an automatic verdict | 3 / 301 | **1 / 129** |

> [!IMPORTANT]
> **The individual stages work far better than the full automatic chain.** A verdict needs the ball, the perspective and both teams from the same photo. On the test set the ball was selected in 40 of 129 photos and a vanishing point found in 57, so 128 photos ended as **Uncertain**. The one automatic verdict, shown above, is correct.
>
> Overall offside accuracy is not reported because the dataset has no ball or offside labels. In the app, missing evidence can be supplied by hand.

## Experiments behind the design

Each choice was tested against alternatives on the development set.

| Question | Compared | Chosen |
| :--- | :--- | :--- |
| Which colour rule finds grass? | RGB rule: 89.3% of grass found, 6.2% of jerseys mistaken for grass | **Adaptive HSV:** 94.8% found, 5.0% mistaken |
| Does the mask need cleaning? | Raw grass mask: 41.5% of feet inside | **Morphology and convex hull:** 99.9% inside |
| Should pitch lines be removed? | Morphology only: F1 78.9% | **Line removal added:** F1 80.9% |
| Which jersey feature is best? | Mean HSV: 94.8% accuracy, 58.1% of goalkeepers kept out of the teams | **HSV histogram:** 94.6% accuracy, 80.0% kept out |

The offside rule also passes 10 controlled checks on synthetic player layouts. All experiments are in the [notebook](Offside_Detection.ipynb).

## The app

**[offside-detection-project.streamlit.app](https://offside-detection-project.streamlit.app/)**: upload a photo or open a built-in demo case.

| Tab | What you can do |
| :--- | :--- |
| **Results** | See the verdict, the evidence behind it and the annotated photo, ready to download |
| **Processing stages** | Step through the masks, player boxes, teams, ball candidates and lines |
| **Calibration** | Click the ball, goalkeeper or pitch lines when the automatic search misses them |
| **Technical details** | Inspect every detected player and the evaluation figures |

## Run it locally

```powershell
git clone https://github.com/mina297/Offside-detection-Project.git
cd Offside-detection-Project
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

Then open `http://localhost:8501`. The demo cases and photo upload work without the dataset. The project was developed on Python 3.14.

<details>
<summary><b>Linux and macOS</b></summary>

```bash
git clone https://github.com/mina297/Offside-detection-Project.git
cd Offside-detection-Project
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run streamlit_app.py
```

</details>

<details>
<summary><b>Use the pipeline from Python</b></summary>

```python
import cv2
from offside_pipeline import analyze_offside

photo = cv2.imread("assets/demo/164.jpg")
result = analyze_offside(photo)

print(result["status"])   # Onside
print(result["reason"])   # All identified attackers are behind the reference or halfway line
```

</details>

<details>
<summary><b>Rebuild the dataset and rerun the experiments</b></summary>

```powershell
.\.venv\Scripts\python.exe data/prepare_dataset.py
```

Then run `Offside_Detection.ipynb` in VS Code or Jupyter. Apart from the two demo photos, broadcast images are not stored in this repository.

</details>

## Dataset

Broadcast photos from Panse and Mahabaleshwarkar (ACM MMSports 2020), with nine body keypoints per player. Of the 482 originals, 30 skipped images and 22 exact duplicates were removed, leaving **430 photos**.

Near-identical frames were grouped before the 70/30 split, so near-duplicates always stay in the same set. Annotations are used only for scoring, never by the pipeline. See the [data notes](data/README.md) for details.

## Limitations

- **One photo, one moment.** The image is assumed to show the instant the ball is played.
- **Position, not offence.** Involvement in active play cannot be judged from a still image.
- **Feet stand in for the body.** The real rule considers every body part that can score a goal.
- **Hard cases remain.** White boots resemble the ball, green goalkeeper kits resemble grass, and overlapping players merge. Only 22 of 118 test goalkeepers were detected.

## Project files

```text
├── offside_pipeline.py       The complete computer vision pipeline
├── streamlit_app.py          Interactive app
├── Offside_Detection.ipynb   Experiments and evaluation (CRISP-DM)
├── data/                     Dataset builder, split and notes
├── assets/                   Demo photos and README visuals
└── Documents/                Report, slides and discussion guide
```

**Read more:** [Technical report](Documents/Offside%20Detection%20-%20PDF%20Documentation.pdf) · [Slides](Documents/Offside%20Detection%20PPT.pptx) · [Discussion guide](Documents/Project%20Discussion%20Guide.md)

## References

- N. Panse and A. Mahabaleshwarkar, *A Dataset & Methodology for Computer Vision based Offside Detection in Soccer*, ACM MMSports 2020. [Repository](https://github.com/Neerajj9/Computer-Vision-based-Offside-Detection-in-Soccer)
- IFAB, *Laws of the Game*, Law 11: Offside. This project implements a simplified positional version.

---

<div align="center">

**Mina Samaan Zakaria**

Image Processing, Fall 2026 · Misr International University<br>
Project 94 · Team 55

</div>
