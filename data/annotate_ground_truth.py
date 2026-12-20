"""Local, manual annotation of held-out ball and offside ground truth.

Run: python -m streamlit run data/annotate_ground_truth.py --server.port 8502
The annotation screen shows existing dataset keypoints, not model predictions.
"""

import csv
import json
from pathlib import Path

import cv2
import streamlit as st
from streamlit_image_coordinates import streamlit_image_coordinates


DATA_DIR = Path(__file__).resolve().parent
TEST_DIR = DATA_DIR / "test"
ANNOTATION_DIR = DATA_DIR / "annotations"
CSV_PATH = ANNOTATION_DIR / "ground_truth.csv"
FIELDS = ["image_id", "split", "attacking_team", "attacking_direction", "ball_x", "ball_y",
          "expected_result", "offside_players", "notes"]
RESULTS = ["Choose outcome", "Potential Offside", "Onside", "Uncertain"]
COLORS = {"Team1": (255, 65, 65), "Team2": (65, 160, 255), "GK": (255, 220, 0)}

st.set_page_config(page_title="Offside ground-truth annotation", layout="wide")


def read_labels():
    if not CSV_PATH.is_file():
        return []
    with CSV_PATH.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def save_label(row):
    # Replace only this image's record, preserving previously saved labels and the train split.
    rows = read_labels()
    rows = [existing for existing in rows
            if (existing["image_id"], existing["split"]) != (row["image_id"], row["split"])]
    rows.append(row)
    temporary = CSV_PATH.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(CSV_PATH)


def initialize_image(name, existing):
    if st.session_state.get("active_image") == name:
        return
    st.session_state.active_image = name
    st.session_state.team = existing.get("attacking_team") or "Unknown"
    st.session_state.direction = existing.get("attacking_direction") or "Unknown"
    st.session_state.outcome = existing.get("expected_result") or "Choose outcome"
    st.session_state.notes = existing.get("notes", "")
    st.session_state.ball = (int(float(existing["ball_x"])), int(float(existing["ball_y"]))) if existing.get("ball_x") and existing.get("ball_y") else None
    st.session_state.offside_indices = [int(value) for value in existing.get("offside_players", "").split(";") if value.isdigit()]
    st.session_state.last_click = None


def show_keypoints(rgb, teams):
    canvas = rgb.copy()
    for team, players in teams.items():
        for index, player in enumerate(players):
            points = player["geometry"]
            if not points:
                continue
            color = COLORS.get(team, (255, 255, 255))
            head = points[0]
            for point in points[4:6]:
                cv2.circle(canvas, (point["x"], point["y"]), 5, color, -1)
            cv2.putText(canvas, f"{team} #{index}", (head["x"]-12, max(16, head["y"]-10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
    return canvas


def reset_offside_indices():
    st.session_state.offside_indices = []


st.title("Manual offside ground truth")
st.caption("Held-out test set. Use the photograph and existing player keypoints to enter a human judgment. The detector's output is hidden to avoid influencing labels.")
images = sorted(TEST_DIR.glob("*.jpg"), key=lambda path: int(path.stem))
keypoint_path = ANNOTATION_DIR / "player_keypoints.json"
if not images or not keypoint_path.is_file():
    st.error("The test photos and player keypoints must be present locally. Rebuild the dataset first.")
    st.stop()

with keypoint_path.open(encoding="utf-8") as file:
    keypoints = json.load(file)
names = [path.name for path in images]
labels = {row["image_id"]: row for row in read_labels() if row["split"] == "test" and row["image_id"] in names}
complete = {name for name, row in labels.items() if row["expected_result"] in RESULTS[1:]}
st.progress(len(complete) / len(names), text=f"{len(complete)} / {len(names)} images labelled")
if "requested_image" in st.session_state:
    st.session_state.image_select = st.session_state.pop("requested_image")
if "image_select" not in st.session_state:
    st.session_state.image_select = next((name for name in names if name not in complete), names[0])

with st.sidebar:
    st.header("Test photographs")
    name = st.selectbox("Image", names, key="image_select", format_func=lambda value: f"{'✓' if value in complete else '○'} {value}")
    previous, following = st.columns(2)
    position = names.index(name)
    if previous.button("Previous", disabled=position == 0):
        st.session_state.requested_image = names[position-1]
        st.rerun()
    if following.button("Next", disabled=position == len(names)-1):
        st.session_state.requested_image = names[position+1]
        st.rerun()
    show_annotations = st.checkbox("Show existing player labels", value=True)

initialize_image(name, labels.get(name, {}))
image = cv2.imread(str(TEST_DIR / name))
if image is None:
    st.error(f"Could not read {name}")
    st.stop()
height, width = image.shape[:2]
rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
teams = keypoints[name]
canvas = show_keypoints(rgb, teams) if show_annotations else rgb.copy()
if st.session_state.ball is not None:
    cv2.circle(canvas, st.session_state.ball, 13, (255, 255, 0), 3, cv2.LINE_AA)

left, right = st.columns([3, 1], gap="large")
with left:
    st.subheader(f"{name} ({width} × {height})")
    st.caption("Click the centre of the visible ball. Red = Team1, blue = Team2, yellow = goalkeeper. If you cannot identify the ball, leave its position blank.")
    event = streamlit_image_coordinates(canvas, width="stretch", image_format="JPEG", jpeg_quality=88,
                                       cursor="crosshair", key=f"annotation_{name}")
    if event and event.get("width", 0) > 0 and event.get("height", 0) > 0 and event.get("unix_time") != st.session_state.last_click:
        st.session_state.last_click = event["unix_time"]
        x = min(width-1, max(0, round(event["x"] * width / event["width"])))
        y = min(height-1, max(0, round(event["y"] * height / event["height"])))
        st.session_state.ball = (x, y)
        st.rerun()
    st.write("Ball centre:", st.session_state.ball if st.session_state.ball is not None else "Unknown / not visible")
    if st.button("Clear ball position"):
        st.session_state.ball = None
        st.rerun()

with right:
    st.subheader("Human judgment")
    team = st.selectbox("Attacking team", ["Unknown", "Team1", "Team2"], key="team", on_change=reset_offside_indices)
    direction = st.selectbox("Attacking direction", ["Unknown", "left", "right"], key="direction")
    expected = st.selectbox("Expected result", RESULTS, key="outcome")
    options = list(range(len(teams.get(team, []))))
    if any(index not in options for index in st.session_state.offside_indices):
        st.session_state.offside_indices = []
    indices = st.multiselect("Offside attacker indices (if known)", options, key="offside_indices",
                             format_func=lambda index: f"{team} #{index}")
    notes = st.text_area("Notes (occlusion, ball not visible, uncertain timing)", key="notes")
    st.caption("Use Uncertain when the photo does not supply enough evidence for a human judgment.")
    if st.button("Save and next", type="primary", width="stretch"):
        if expected == "Choose outcome":
            st.warning("Select an expected result before saving.")
        elif expected != "Uncertain" and (team == "Unknown" or direction == "Unknown"):
            st.warning("Identify the attacking team and direction for a definite positional label, or select Uncertain.")
        else:
            ball = st.session_state.ball
            save_label({"image_id": name, "split": "test", "attacking_team": "" if team == "Unknown" else team,
                        "attacking_direction": "" if direction == "Unknown" else direction,
                        "ball_x": ball[0] if ball else "", "ball_y": ball[1] if ball else "",
                        "expected_result": expected, "offside_players": ";".join(map(str, indices)) if expected == "Potential Offside" else "",
                        "notes": notes})
            remaining = [value for value in names[position+1:] + names[:position] if value not in complete]
            if remaining:
                st.session_state.requested_image = remaining[0]
            else:
                st.session_state.saved_all = True
            st.rerun()
    if st.session_state.pop("saved_all", False):
        st.success("All selected test images have labels saved.")
