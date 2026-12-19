# Data

## Folders

| Folder | Purpose |
| --- | --- |
| `train/` | **Development set.** Used to design the pipeline and tune thresholds (HSV ranges, area limits, distances). No neural network is trained; "training" here means choosing and calibrating classical parameters. |
| `test/` | **Held-out test set.** Never used to tune parameters. Used only for the final evaluation. |
| `annotations/ground_truth.csv` | Manual ground truth for evaluation only. The detection pipeline must never read this file. |
| `sources.csv` | Origin, licence, technical properties and suitability notes for every clip. |

Videos are **not committed to Git** (see `.gitignore`), because the licences do not allow
redistributing the raw files. Download them again from the links in `sources.csv`.

## Sources and licences

- **Mixkit** (mixkit.co): Stock Video Free License and Stock Video Restricted License.
  The Restricted License allows personal, non-commercial use only. This academic project is non-commercial.
- **Wikimedia Commons**: CC BY 3.0. Attribution is required:
  "Empatan Ciego de Ávila y Granma a un gol en Nacional de Fútbol Primera Categoría", Wikimedia Commons.

## Split rules

- Clips are split by source video, so frames from one video never appear in both sets.
- Known leakage risk: `train_03` and `test_03` come from the same filming session (same team colours).
- Mixkit #35934 was excluded because it is the same footage as `test_01` with a different colour grade.

## Clips reviewed and rejected

| Source | Reason |
| --- | --- |
| Mixkit #43480, #43482, #43483, #43485, #43496, #43498, #42525, #42536, #4576 | Handheld ground-level close-ups; not enough of the pitch or players visible |
| Wikimedia "University v Caloundra 2014-07-19" | Rugby, not football |
| Wikimedia "Euskal selekzioa - Venezuela partidua, 2026" | Phone video of the crowd before the match |
| Wikimedia Galicia vs Brittany clips | Gaelic football, low resolution (384x288) |
| SoccerChat / SoccerNet | Video access requires the SoccerNet NDA; broadcast cameras with cuts |
| SoccerTrack v2 | Suitable, but needs a Hugging Face login and acceptance of the access terms by the user; not downloaded |
| Pexels / Pixabay | Block automated downloads (HTTP 403) |
