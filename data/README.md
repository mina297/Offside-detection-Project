# Data

The project works on **photos**: each photo shows the moment a teammate plays the ball,
and the system decides whether an attacker is in a potential offside position.

## Folders

| Path | Purpose |
| --- | --- |
| `train/` | **Development set** (301 images). Used to design the pipeline and choose thresholds (HSV ranges, area limits, etc.). No neural network is trained. |
| `test/` | **Held-out test set** (129 images). Never used to tune parameters; used only for the final evaluation. |
| `annotations/player_keypoints.json` | Player annotations from the original dataset (see below). Evaluation only. |
| `annotations/split.csv` | Which split each image belongs to, and its similarity group. |
| `annotations/ground_truth.csv` | Offside ground truth, filled in manually (see below). Evaluation only. |
| `prepare_dataset.py` | Rebuilds `train/`, `test/` and the annotation files from the original download. |
| `raw/` | Downloaded zip and extracted original files. |
| `videos/` + `video_sources.csv` | Earlier video clips. No longer the main dataset; kept as an extra source of photos. |

Images and videos are **not committed to Git** (see `.gitignore`). To rebuild the image dataset:

```bash
python data/prepare_dataset.py
```

The detection pipeline must never read anything in `annotations/`: those files are used only to measure results.

## Source

**Offside detection dataset**: Panse, N. and Mahabaleshwarkar, A., "A Dataset & Methodology for
Computer Vision based Offside Detection in Soccer", ACM MMSports 2020.
Repository: <https://github.com/Neerajj9/Computer-Vision-based-Offside-Detection-in-Soccer>
(dataset linked from its README). The images are frames from professional broadcasts and are used
here for non-commercial academic research only.

- 482 broadcast images (1920x1080, 2560x1440 or 1920x1012), elevated side views of attacks near goal.
- 452 images are annotated; 30 are marked "Skip" and are not used.
- For every player: 9 keypoints, grouped as `Team1`, `Team2` or `GK` (goalkeeper).
  Referees are not annotated. Keypoint order (checked visually):

  | Index | Body part |
  | --- | --- |
  | 0 | head |
  | 1, 8 | shoulders |
  | 2, 7 | hips |
  | 3, 6 | knees |
  | 4, 5 | feet |

  The feet (4 and 5) give each player's position on the ground, which is what the offside check needs.
- **Not included**: which team is attacking, the ball position, and offside/onside labels.
  These are added manually in `annotations/ground_truth.csv`.

## How the split was made (`prepare_dataset.py`)

1. Keep the 452 annotated images.
2. Remove 22 exact duplicates (the original dataset contains the same image under two IDs).
3. Group near-duplicate images: frames from the same match and camera view, often one second apart.
   Similarity = mean absolute difference between 64x36 grayscale thumbnails; a pair below 10 is the
   same group (threshold chosen by inspecting pairs at different distances).
4. Split whole groups 70/30 with random seed 42, so near-duplicate frames never appear in both sets.
   The closest train/test pair has distance 10.1.

Result: 430 images in 287 groups. Train has 301 images (1,830 Team1 + 1,988 Team2 players, 266 goalkeepers);
test has 129 images (770 Team1 + 827 Team2 players, 118 goalkeepers).

Known limitation: different groups can still come from the same match (same kits and stadium).

## Ground truth to annotate (`annotations/ground_truth.csv`)

The held-out player/team evaluation has been completed. The ball and offside reference fields still need independent manual labels. Open the local labeling interface with `python -m streamlit run data/annotate_ground_truth.py --server.port 8502`. It displays the existing team keypoints but keeps model predictions hidden to avoid influencing annotations. After labeling, run `python data/evaluate_manual_labels.py` from the project root to compare the labels against the frozen held-out prediction CSV in `outputs/`.

| Column | Meaning |
| --- | --- |
| `image_id` | File name, e.g. `305.jpg` |
| `split` | `train` or `test` |
| `attacking_team` | `Team1` or `Team2` (as in `player_keypoints.json`) |
| `attacking_direction` | `left` or `right`: side of the image where the attacked goal is |
| `ball_x`, `ball_y` | Ball position in pixels (empty if not visible) |
| `expected_result` | `Potential Offside`, `Onside` or `Uncertain` |
| `offside_players` | Indexes of offside attackers in the `attacking_team` list, separated by `;` |
| `notes` | Anything unusual (occlusion, ball not visible, etc.) |

## Earlier video clips (`videos/`)

20 short clips (Alfheim dataset, Mixkit, Wikimedia Commons) collected before the project moved to photos.
Sources, licences and download links are in `video_sources.csv`. They can be used to extract extra
photos from a different camera setup (fixed wide stadium camera).
