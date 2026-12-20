# Offside Detection — Discussion Guide

**Mina Samaan Zakaria | 2024/04830 | Team 55 | Project 94 | MIU**

[Public Streamlit demonstration](https://offside-detection-project.streamlit.app/)

## 1. One-minute introduction

My project estimates potential football offside positions from a match photograph using classical image processing. I first isolate the pitch using adaptive HSV thresholding and morphology. I find player candidates using connected components and shape descriptors, then group their jerseys into two teams using HSV histograms and K-means. The pipeline searches for the ball, pitch lines, goal and goalkeeper. Perspective geometry projects player ground positions onto a common coordinate so the ball and second-last opponent can define the offside reference. The Streamlit demo displays the processing stages and permits manual calibration when a required estimate is unresolved.

I used 301 images for development and 129 separate held-out images for testing. Player detection achieved 74.7% F1 on the held-out set, and team classification achieved 94.0% accuracy among matched outfield players. Automatic offside coverage was 0% on the held-out photos because the required detections were often missing or ambiguous. The system reports Uncertain in these cases. Manual offside reference labels still need to be supplied before offside accuracy can be calculated.

## 2. Questions and answers

### Q1. What is the offside rule you implemented?

At the instant a teammate plays the ball, an attacker in the opponents' half can occupy an offside position if they are closer to the goal line than both the ball and the second-last opponent. The goalkeeper counts as an opponent. The reference is the more goalward of the ball and the second-last opponent. The teammate who plays the ball (the passer) is not judged, so the attacker nearest the ball is excluded. The system estimates a potential position. A real offence also depends on involvement in active play.

### Q2. Why did you choose still images?

They reduce the complexity of tracking players and detecting a pass event. A photograph permits the image-processing stages to be evaluated independently. I assume the image captures the moment the teammate plays the ball. This timing assumption is a known limitation.

### Q3. Why convert BGR to HSV?

HSV separates colour type (hue), colour purity (saturation) and brightness (value). Grass usually has a consistent green hue even when illumination varies. In OpenCV, hue ranges from 0 to 179 and saturation/value from 0 to 255. I detect each photo's dominant green hue from a histogram and select a window of ±12 hue units, with saturation at least 50 and value at least 40.

### Q4. What is the purpose of morphology?

Opening is erosion followed by dilation. It removes small foreground noise. Closing is dilation followed by erosion. It fills small gaps and connects nearby regions. The pitch stage uses opening with a 5 × 5 kernel and closing with a 25 × 25 kernel. A convex hull of the largest connected grass region fills the holes made by players.

### Q5. How are players segmented?

The foreground is the pitch mask intersected with the inverse grass mask. Thin bright structures are removed by subtracting the opened white mask from the original white mask. Closing (3 × 5) and opening (3 × 3) repair small gaps and remove noise. I label the resulting connected components using N8 connectivity, which considers the horizontal, vertical and diagonal neighbours.

### Q6. Which shape features did you use?

Area is the number of component pixels. Perimeter is the contour length. Aspect ratio is width divided by height. Extent is component area divided by its bounding-box area. Compactness is area divided by perimeter squared, as defined in the course. At a normalized 540-pixel image height, components must be between 18 and 100 pixels high, have area at least 60 and an admissible shape. A padded box represents each candidate and its bottom centre estimates the ground position.

### Q7. How do you classify the two teams?

Extract the central 60% of the box width and 20–60% of its height, excluding grass pixels. Represent the torso with a normalized 15-bin HSV histogram. K-means groups the feature vectors into two clusters by repeatedly assigning each vector to its nearest centre and recomputing the centres. A candidate farther than 0.60 times the inter-centre distance is labelled Other. Team A and Team B are local cluster names, so evaluation aligns the two possible label assignments with the annotated teams.

### Q8. How do you detect the ball?

At a working image height of 720 pixels, threshold white and bright-yellow regions inside the pitch. Filter candidates by area, aspect ratio, compactness, surrounding grass and size relative to a nearby player. Penalize likely boot pixels. Rank the remaining candidates and select a ball only when its score is sufficiently high and sufficiently separated from the second candidate. This is difficult because small white objects, boots and pitch lines can resemble the ball.

### Q9. What is Canny edge detection and the Hough transform?

Canny detects intensity boundaries using smoothing, gradients, thinning and strong/weak edge linking. The probabilistic Hough transform finds straight line segments by voting for line parameters from edge pixels. I apply these operations to a white pitch-line mask. The detected lines provide candidates for projective geometry.

### Q10. Why is the vanishing point important?

Parallel lines on the physical pitch converge in a perspective photograph. Let the vanishing point be V = (vx, vy) and a player ground point be P = (x, y). The line VP intersects a common horizontal reference row at:

`q = vx + (x - vx) * (yref - vy) / (y - vy)`

Comparing q coordinates gives a perspective-aware estimate of which player is more goalward. With an unreliable vanishing point, two manually selected goal-parallel lines provide a geometric fallback.

### Q11. How do you determine attacking direction and the goalkeeper?

Look for two nearly vertical bright goalposts and a supported connecting bar and base. A goal near the left or right side suggests that attack direction. I use the teams closest to the goal to estimate the defending side and check agreement with a possible ball owner. The goalkeeper is a unique plausible Other candidate near the goal mouth. Both estimates are heuristic and can fail; the user can supply them manually.

### Q12. Why does the system return Uncertain?

The reference requires the ball, at least two opponents including the keeper, valid geometry, the attacking team and direction. If any are unresolved, or an attacker is within the projected tolerance derived from development foot-position error, the decision is uncertain. The system does not present a confident position from insufficient evidence.

### Q13. What are precision, recall, F1 and IoU?

- **Precision** = TP / (TP + FP), the fraction of detections matched to a player.
- **Recall** = TP / (TP + FN), the fraction of annotated players matched by the detector.
- **F1** = 2 × precision × recall / (precision + recall), balancing both.
- **IoU** = intersection area / union area, comparing detected and annotation-derived bounding boxes. Matching uses each box at most once. IoU ≥ 0.30 provides an approximate localization test for sparse keypoints; IoU ≥ 0.50 is stricter.

### Q14. What results did you obtain?

| Metric | Development (301 photos) | Test (129 photos) |
| --- | ---: | ---: |
| Player precision at IoU 0.30 | 86.5% | 83.8% |
| Player recall at IoU 0.30 | 76.0% | 67.4% |
| Player F1 at IoU 0.30 | 80.9% | 74.7% |
| Player F1 at IoU 0.50 | 68.9% | 63.6% |
| Matched outfield team accuracy | 94.6% | 94.0% |
| Correct detection and grouping of all annotated outfield players | 74.3% | 66.8% |
| Automatic decision coverage | 1/301 | 0/129 |

On test, I matched 1,156 of 1,715 annotated players at IoU 0.30, with 224 unmatched candidates and 559 missed annotations. Team accuracy is conditional on matched outfield detections (1,066/1,134). Final ball and offside accuracy are unavailable because the ground-truth file contains no manual ball or offside labels. The 10 controlled geometric rule checks passed, but these checks do not measure real-image accuracy.

### Q15. How did you avoid data leakage?

From 482 original images, exclude 30 skipped annotations and 22 exact duplicates. Group near-duplicates by distance between 64 × 36 grayscale thumbnails. Split whole groups with seed 42 into 301 development and 129 held-out images. Choose parameters on the development photos and freeze them before final evaluation. The annotations provide evaluation references only. The inference module receives image pixels and optional user calibration.

### Q16. What would you improve?

Goalkeeper player-detection recall was 22/118 (18.6%) on test. The automatic goal/keeper and ball estimates are bottlenecks. Improve separation of overlapping players and grass-coloured jerseys, identification of actual goal-parallel lines, and discrimination between balls and white boots. Manually annotate the missing test references to quantify correctness, and improve methods on development data before collecting a new independent evaluation set.

## 2b. Hard questions to expect

### Q17. Automatic mode says Uncertain on almost every photo. What does the project actually achieve?

Every stage works and is measured separately:

- pitch segmentation keeps 99.9% of annotated feet inside the mask;
- player detection reaches 74.7% F1 on the test set;
- team classification is 94.0% accurate on matched players;
- the rule itself passes 10 controlled checks.

The final decision needs all of these at once, plus the ball, the goalkeeper and a reliable vanishing point. Ball detection succeeded on only 40 of 129 test photos and the goalkeeper on 4, so the chain rarely completes. I chose to answer Uncertain rather than guess. A system that says "offside" from missing evidence would be worse than one that admits it cannot decide. With manual calibration of the missing inputs, the same rule gives a decision (for example, Onside on 191.jpg).

### Q18. The one automatic development decision (300.jpg) says Onside. Is it right?

Not reliably. When I inspected it:

- the selected "ball" is a white object near the goal post;
- the referee is grouped with a team;
- the reference line is not parallel to the goal line.

It shows why the evidence checks exist, and why coverage must be reported together with correctness.

### Q19. Why is the player who plays the ball excluded?

Law 11 is judged at the moment a teammate plays the ball. The passer is the one playing it, so he cannot be in an offside position relative to his own pass. He also stands at the ball, which is often the reference, so including him would always land inside the tolerance band. The attacker whose feet are nearest the ball (within 0.75 of his box height) is treated as the passer.

### Q20. Why not use deep learning (YOLO, pose estimation)?

The course project requires classical image processing: colour spaces, morphology, connected components, shape descriptors, edges, Hough lines and clustering. Every threshold here can be explained and traced in the notebook experiments. Deep detectors would improve player and ball recall, which are exactly the bottlenecks, and are the natural next step outside this course.

### Q21. Is "offside position" the same as an offside offence?

No. A position is only an offence if the player then becomes involved in active play: interfering with play or an opponent, or gaining an advantage. There is also no offence when the ball comes directly from a goal kick, throw-in or corner. One photo cannot show any of this, so the output is a potential offside position.

## 3. Demonstration order

1. Open the public Streamlit app. Explain that the hosted version accepts uploaded photos.
2. If presenting locally, select the Everton vs Liverpool development photo, `191.jpg`.
3. Show the original automatic result and explain the unresolved evidence panel.
4. Open **Processing stages** and demonstrate HSV masking, morphological processing, player boxes, jersey classification, ball candidates and Hough segments.
5. Choose **Manual calibration** and **Load notebook calibration** for the local example. Explain that these are disclosed manual inputs. Show the ball, keeper and two goal-parallel lines, then the magenta reference line.
6. Explain the **Onside** result: the ball is the reference, the passer is excluded, and the other Everton attacker is behind the magenta line. Then show the held-out metrics and explain why automatic mode returns Uncertain. Be prepared to distinguish candidate availability, coverage and accuracy.

Run locally from the project root:

```powershell
.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

To label the missing reference data independently, use the local annotation tool:

```powershell
.venv\Scripts\python.exe -m streamlit run data/annotate_ground_truth.py --server.port 8502
```
