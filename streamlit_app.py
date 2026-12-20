"""Interactive demonstration of the classical football offside pipeline."""

import hashlib
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from streamlit_image_coordinates import streamlit_image_coordinates

import offside_pipeline as pipeline


PROJECT_DIR = Path(__file__).resolve().parent
EXAMPLES = {
    "Everton vs Liverpool (191.jpg)": "191.jpg",
    "Manchester United (57.jpg)": "57.jpg",
    "Barcelona vs Real Madrid (381.jpg)": "381.jpg",
    "Liverpool vs Chelsea (298.jpg)": "298.jpg",
}
CALIBRATION_TARGETS = {
    "Ball ground position": ("ball", 1, (255, 215, 0)),
    "Goalkeeper feet": ("goalkeeper", 1, (35, 230, 105)),
    "First goal-parallel line": ("line1", 2, (255, 95, 255)),
    "Second goal-parallel line": ("line2", 2, (120, 210, 255)),
    "Goal mouth (post bases)": ("goal", 2, (0, 255, 150)),
    "Halfway line": ("halfway", 2, (255, 255, 255)),
}
STATUS_COLORS = {
    "Potential Offside": ("#9C251B", "#FFF1EE"),
    "Onside": ("#176341", "#E7F5EA"),
    "Uncertain": ("#86530B", "#FFF5D9"),
}

st.set_page_config(page_title="Offside Detection | MIU", page_icon="⚽", layout="wide")
cv2.setNumThreads(2)


def decode_image(contents):
    """Decode an upload into a three-channel OpenCV BGR image."""
    encoded = np.frombuffer(contents, dtype=np.uint8)
    if not encoded.size:
        return None
    try:
        return cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    except cv2.error:
        return None


def to_rgb(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


@st.cache_data(show_spinner=False, max_entries=12)
def analyze_photo(contents, overrides):
    image = decode_image(contents)
    result = pipeline.analyze_offside(image, **overrides)
    return result


@st.cache_data(show_spinner=False, max_entries=8)
def processing_stages(contents):
    """Run the same individual functions used in the notebook's stage figures."""
    image = decode_image(contents)
    grass = pipeline.get_grass_mask(image)
    pitch = pipeline.get_pitch_mask(grass)
    pitch_only = cv2.bitwise_and(image, image, mask=pitch)
    _, foreground, thin_white, without_lines = pipeline.player_foreground(image)
    cleaned = pipeline.clean_player_mask(without_lines)
    players = pipeline.detect_players(image)
    rgb = to_rgb(image)
    return {
        "original": rgb,
        "grass": grass,
        "pitch": pitch,
        "pitch_only": to_rgb(pitch_only),
        "foreground": foreground,
        "thin_white": thin_white,
        "without_lines": without_lines,
        "cleaned": cleaned,
        "players": pipeline.draw_detected_players(rgb, players),
        "teams": pipeline.draw_teams(rgb, pipeline.classify_teams(image, players), show_torso=True),
    }


def initialize_calibration(photo_id):
    """A new photograph starts with fresh calibration and role selections."""
    if st.session_state.get("photo_id") != photo_id:
        st.session_state.photo_id = photo_id
        st.session_state.calibration = {}
        st.session_state.last_click = {}
        st.session_state.attacking_team = "Automatic"
        st.session_state.direction = "Automatic"
        st.session_state.half = "Infer from goal area"
        st.session_state.target = "Ball ground position"


def completed_points(key, count):
    points = st.session_state.calibration.get(key, [])
    return points if len(points) == count else None


def manual_overrides():
    """Pass only fully specified manual points to the pipeline."""
    overrides = {}
    if st.session_state.attacking_team != "Automatic":
        overrides["attacking_team"] = st.session_state.attacking_team
    if st.session_state.direction != "Automatic":
        overrides["direction"] = st.session_state.direction.lower()
    if st.session_state.half != "Infer from goal area":
        overrides["opponents_half_confirmed"] = st.session_state.half == "Confirmed opponents' half"
    for key, argument in [("ball", "ball_point"), ("goalkeeper", "goalkeeper_point")]:
        points = completed_points(key, 1)
        if points:
            overrides[argument] = points[0]
    for key, argument in [("goal", "goal_line"), ("halfway", "halfway_line")]:
        points = completed_points(key, 2)
        if points:
            overrides[argument] = points
    first, second = completed_points("line1", 2), completed_points("line2", 2)
    if first and second:
        overrides["parallel_lines"] = [first, second]
    return overrides


def reset_calibration():
    st.session_state.calibration = {}
    st.session_state.last_click = {}
    st.session_state.attacking_team = "Automatic"
    st.session_state.direction = "Automatic"
    st.session_state.half = "Infer from goal area"
    st.session_state.target = "Ball ground position"
    st.session_state.calibration_generation = st.session_state.get("calibration_generation", 0) + 1


def load_notebook_example():
    """Explicit manual demonstration values from notebook section 4.8."""
    reset_calibration()
    st.session_state.calibration = {
        "ball": [(819, 343)],
        "goalkeeper": [(1480, 453)],
        "line1": [(777, 230), (1787, 455)],
        "line2": [(398, 407), (1919, 945)],
    }
    st.session_state.attacking_team = "Team B"
    st.session_state.direction = "Right"
    st.session_state.half = "Confirmed opponents' half"


def record_point(target_key, count, point):
    current = list(st.session_state.calibration.get(target_key, []))
    if len(current) >= count:
        current = []
    if current and current[-1] == point:
        return
    current.append(point)
    st.session_state.calibration[target_key] = current


def draw_calibration(image, points):
    canvas = to_rgb(image)
    for label, (key, _, color) in CALIBRATION_TARGETS.items():
        selected = points.get(key, [])
        if len(selected) == 2:
            cv2.line(canvas, selected[0], selected[1], color, 4, cv2.LINE_AA)
        for index, point in enumerate(selected, 1):
            cv2.circle(canvas, point, 9, color, 3, cv2.LINE_AA)
            short_label = key.upper() + (str(index) if len(selected) == 2 else "")
            cv2.putText(canvas, short_label, (point[0] + 12, max(22, point[1] - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2, cv2.LINE_AA)
    return canvas


def evidence_rows(result):
    return [
        ("Ball", result["ball"] is not None),
        ("Goalkeeper", result["goalkeeper"] is not None),
        ("Pitch geometry", result["geometry"] is not None),
        ("Attacking team", result["attacking_team"] is not None),
        ("Attack direction", result["direction"] is not None),
        ("Reference line", result["reference"] is not None),
    ]


def draw_ball_candidates(image, result):
    canvas = to_rgb(image)
    for candidate in result["ball_candidates"][:20]:
        point = tuple(map(round, candidate["point"]))
        cv2.circle(canvas, point, 8, (255, 165, 20), 2, cv2.LINE_AA)
    if result["ball"] is not None:
        cv2.circle(canvas, tuple(map(round, result["ball"])), 13, (255, 255, 0), 4)
    return canvas


def draw_pitch_lines(image, result):
    canvas = to_rgb(image)
    for segment in result["segments"]:
        a, b = np.asarray(segment).round().astype(int)
        cv2.line(canvas, tuple(a), tuple(b), (40, 220, 255), 2)
    for segment in result["inlier_lines"]:
        a, b = np.asarray(segment).round().astype(int)
        cv2.line(canvas, tuple(a), tuple(b), (255, 70, 255), 4)
    if result["goal_line"] is not None:
        a, b = np.asarray(result["goal_line"]).round().astype(int)
        cv2.line(canvas, tuple(a), tuple(b), (0, 255, 150), 4)
    return canvas


def show_calibration(image, photo_id):
    st.subheader("Select ground points and pitch lines")
    st.caption("Choose a target, then click directly on the photograph. Mark the ball and goalkeeper on the ground, and choose two endpoints for each line. Completed selections update the result automatically.")
    left, right = st.columns([3, 1])
    with right:
        target = st.selectbox("Calibration target", list(CALIBRATION_TARGETS), key="target")
        key, count, _ = CALIBRATION_TARGETS[target]
        current = st.session_state.calibration.get(key, [])
        st.write(f"**{len(current)} / {count}** points selected")
        st.caption("Clicking again replaces a complete point or starts a new line.")
        if st.button("Clear selected target", width="stretch"):
            st.session_state.calibration.pop(key, None)
            st.session_state.calibration_generation = st.session_state.get("calibration_generation", 0) + 1
            st.rerun()
        st.divider()
        for label, (name, required, _) in CALIBRATION_TARGETS.items():
            selected_count = len(st.session_state.calibration.get(name, []))
            st.caption(f"{'✓' if selected_count == required else '○'} {label} ({selected_count}/{required})")

    with left:
        preview = draw_calibration(image, st.session_state.calibration)
        event = streamlit_image_coordinates(
            preview, width="stretch", cursor="crosshair", image_format="JPEG", jpeg_quality=88,
            key=f"picker_{photo_id}_{key}_{st.session_state.get('calibration_generation', 0)}",
        )
        if event and event.get("width", 0) > 0 and event.get("height", 0) > 0:
            stamp = event.get("unix_time")
            if st.session_state.last_click.get(key) != stamp:
                st.session_state.last_click[key] = stamp
                height, width = image.shape[:2]
                x = min(width - 1, max(0, round(event["x"] * width / event["width"])))
                y = min(height - 1, max(0, round(event["y"] * height / event["height"])))
                record_point(key, count, (x, y))
                st.rerun()
        st.caption("Points are converted from display coordinates to original-image pixels.")

    with st.expander("Enter exact pixel coordinates"):
        height, width = image.shape[:2]
        col_x, col_y = st.columns(2)
        x = col_x.number_input("X (original image)", 0, width - 1, value=width // 2, key=f"x_{photo_id}_{key}")
        y = col_y.number_input("Y (original image)", 0, height - 1, value=height // 2, key=f"y_{photo_id}_{key}")
        if st.button("Add coordinate", width="stretch"):
            record_point(key, count, (int(x), int(y)))
            st.rerun()


def show_stages(contents, image, result):
    stages = processing_stages(contents)
    selected = st.radio(
        "Processing stage", ["Pitch segmentation", "Player detection", "Team classification", "Ball detection", "Pitch geometry"],
        horizontal=True, label_visibility="collapsed",
    )
    if selected == "Pitch segmentation":
        st.subheader("Adaptive HSV pitch segmentation")
        a, b = st.columns(2)
        a.image(stages["original"], caption="Original photograph", width="stretch")
        b.image(stages["grass"], caption="Adaptive HSV grass mask", width="stretch")
        a.image(stages["pitch"], caption="Morphology and convex hull", width="stretch")
        b.image(stages["pitch_only"], caption="Extracted pitch region", width="stretch")
    elif selected == "Player detection":
        st.subheader("Connected components and morphological processing")
        a, b = st.columns(2)
        a.image(stages["foreground"], caption="Non-grass foreground", width="stretch")
        b.image(stages["without_lines"], caption="Thin white structures removed", width="stretch")
        a.image(stages["cleaned"], caption="Closing and opening", width="stretch")
        b.image(stages["players"], caption="Detected players and estimated feet", width="stretch")
    elif selected == "Team classification":
        st.subheader("HSV jersey histograms and K-means")
        st.image(stages["teams"], caption="Red: Team A · Blue: Team B · Yellow: Other · White: torso crop", width="stretch")
    elif selected == "Ball detection":
        st.subheader("Bright-region ball candidates")
        st.image(draw_ball_candidates(image, result), caption="Orange: ranked candidates · Yellow: selected ball", width="stretch")
        st.write(f"{len(result['ball_candidates'])} candidates retained. Selected ball: {'available' if result['ball'] is not None else 'unresolved'}.")
    else:
        st.subheader("Hough segments and vanishing-point geometry")
        st.image(draw_pitch_lines(image, result), caption="Cyan: segments · Magenta: supporting lines · Green: estimated goal mouth", width="stretch")
        if result["geometry"] is not None:
            st.caption("Pitch geometry estimated or manually calibrated.")
        else:
            st.warning("Pitch geometry unresolved. Select two goal-parallel pitch lines in Calibration.")


def show_result_details(result):
    st.subheader("Analysis evidence")
    for label, found in evidence_rows(result):
        state = "Available" if found else "Unresolved"
        st.write(f"{'✅' if found else '○'} **{label}** — {state}")
    st.divider()
    st.write(f"**Attacking team** — {result['attacking_team'] or 'Unresolved'}")
    st.write(f"**Direction** — {(result['direction'] or 'Unresolved').title()}")
    st.write(f"**Reference** — {result.get('reference_source', 'Unresolved').title()}")
    if result["opponents_half_assumed"]:
        st.caption("The opponents' half is assumed or was manually confirmed.")
    if result["manual_inputs"]:
        st.caption("Manual inputs: " + ", ".join(result["manual_inputs"]))


st.markdown("""
<style>
 .block-container {padding-top: 4.5rem; padding-bottom: 3rem; max-width: 1440px;}
 [data-testid="stSidebar"] {border-right: 1px solid #d7e4db;}
 .hero {background: #123e32; color: #ffffff; border-radius: 16px; padding: 23px 30px; margin-bottom: 20px; border-left: 6px solid #91d3a6;}
 .hero .eyebrow {color: #b7e0c6; font-size: .76rem; font-weight: 650; letter-spacing: .13em; text-transform: uppercase; margin: 0 0 6px;}
 .hero h1 {color: white; font-size: 2.5rem; line-height: 1.05; margin: 0 0 10px; padding: 0;}
 .hero p {color: #d7eddf; font-size: 1.03rem; margin: 0;}
 [data-testid="stMetric"] {background: #fff; border: 1px solid #dce8df; border-radius: 12px; padding: 14px 16px;}
 [data-testid="stMetricValue"] {font-weight: 650; color: #164c38;}
 .status-block {padding: 13px 18px; border-radius: 10px; margin: 12px 0 16px; border-left: 5px solid;}
 .status-block strong {display: block; font-size: 1.33rem; margin: 0 0 4px;}
 .status-block span {font-size: .9rem;}
 .stage-hint {color:#64776c;font-size:.86rem;}
</style>
<div class="hero"><p class="eyebrow">MIU · Image Processing · Team 55</p><h1>Offside Detection</h1>
<p>Classical football image analysis with interactive perspective calibration.</p></div>
""", unsafe_allow_html=True)


with st.sidebar:
    st.header("Match photograph")
    available = {label: PROJECT_DIR / "data" / "train" / filename
                 for label, filename in EXAMPLES.items()
                 if (PROJECT_DIR / "data" / "train" / filename).is_file()}
    sources = ["Development example", "Upload photo"] if available else ["Upload photo"]
    source = st.radio("Image source", sources)
    example_path = None
    contents = None
    if source == "Development example":
        label = st.selectbox("Choose match", list(available))
        example_path = available[label]
        contents = example_path.read_bytes()
        image_name = example_path.name
        st.caption("Development-set photo for the course demonstration.")
    else:
        uploaded = st.file_uploader("Upload a football photo", type=["jpg", "jpeg", "png", "webp"])
        if uploaded is not None:
            contents = uploaded.getvalue()
            image_name = uploaded.name
    st.divider()
    mode = st.radio("Analysis mode", ["Automatic", "Manual calibration"], key="analysis_mode")

if contents is None:
    st.info("Upload a football photograph or select a development example to begin.")
    st.stop()

image = decode_image(contents)
if image is None or min(image.shape[:2]) < 32:
    st.error("Please choose a readable football image of at least 32 × 32 pixels.")
    st.stop()

photo_id = hashlib.sha256(contents).hexdigest()[:16]
initialize_calibration(photo_id)

with st.sidebar:
    if mode == "Manual calibration":
        st.subheader("Manual controls")
        if example_path is not None and example_path.name == "191.jpg" and image.shape[:2] == (1080, 1920):
            st.button("Load notebook calibration", on_click=load_notebook_example, width="stretch",
                      help="Loads the disclosed manual points used in notebook section 4.8.")
        st.button("Reset calibration", on_click=reset_calibration, width="stretch")
        st.selectbox("Attacking team", ["Automatic", "Team A", "Team B"], key="attacking_team")
        st.selectbox("Direction of attack", ["Automatic", "Left", "Right"], key="direction")
        st.selectbox("Opponents' half", ["Infer from goal area", "Confirmed opponents' half", "Unknown"], key="half")
        st.caption("Use the Calibration tab to mark the ball, goalkeeper and goal-parallel lines.")
    st.divider()
    st.markdown("**Project 94 · Fall 2026**")
    st.caption("Mina Samaan Zakaria · 2024/04830")

overrides = manual_overrides() if mode == "Manual calibration" else {}
with st.spinner("Analysing the photograph…"):
    try:
        result = analyze_photo(contents, overrides)
    except (cv2.error, ValueError, OverflowError) as error:
        st.error(f"Analysis could not complete for this image. {error}")
        st.stop()

counts = Counter(player["team"] for player in result["players"])
metrics = st.columns(4)
metrics[0].metric("Player candidates", len(result["players"]))
metrics[1].metric("Team A", counts["Team A"])
metrics[2].metric("Team B", counts["Team B"])
metrics[3].metric("Ball candidates", len(result["ball_candidates"]))

overview, stages, calibration, details = st.tabs(["Results", "Processing stages", "Calibration", "Technical details"])

with overview:
    main, side = st.columns([3, 1], gap="large")
    with main:
        foreground, background = STATUS_COLORS[result["status"]]
        st.markdown(f'<div class="status-block" style="background:{background};color:{foreground};border-color:{foreground}">'
                    f'<strong>{result["status"]}</strong><span>{result["reason"]}</span></div>', unsafe_allow_html=True)
        annotated = pipeline.draw_offside_result(to_rgb(image), result)
        st.image(annotated, caption=f"{image_name} · Red: Team A · Blue: Team B · Yellow: Other/ball · Green: goalkeeper · Magenta: offside reference",
                 width="stretch")
        success, encoded = cv2.imencode(".png", cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR))
        if success:
            st.download_button("Download annotated result", encoded.tobytes(), "offside_result.png", "image/png")
        st.caption("Educational prototype. The image is assumed to show the instant the ball is played. Feet approximate eligible body positions.")
    with side:
        show_result_details(result)

with stages:
    show_stages(contents, image, result)

with calibration:
    if mode == "Manual calibration":
        show_calibration(image, photo_id)
    else:
        st.info("Switch to Manual calibration in the sidebar to select points directly on the photograph.")
        st.image(to_rgb(image), width="stretch", caption="Original photograph")

with details:
    st.subheader("Detected player candidates")
    rows = [{"Candidate": index, "Team": player["team"], "Foot x": round(player["foot"][0]),
             "Foot y": round(player["foot"][1])} for index, player in enumerate(result["players"], 1)]
    st.dataframe(rows, width="stretch", hide_index=True)
    if result["attackers"]:
        st.subheader("Attacker decisions")
        st.dataframe([{"Foot x": round(attacker["player"]["foot"][0]), "Foot y": round(attacker["player"]["foot"][1]),
                       "Decision": attacker["status"]} for attacker in result["attackers"]], width="stretch", hide_index=True)
    st.subheader("Development measurements")
    a, b, c = st.columns(3)
    a.metric("Player F1", "80.9%", help="Development set, IoU ≥ 0.30")
    b.metric("Matched team accuracy", "94.6%", help="3,000 matched outfield players")
    c.metric("Automatic decision coverage", "1 / 301", help="One non-uncertain output, correctness unverified")
    st.subheader("Held-out test measurements")
    a, b, c = st.columns(3)
    a.metric("Player F1", "74.7%", help="129 held-out images, IoU ≥ 0.30")
    b.metric("Matched team accuracy", "94.0%", help="1,134 matched outfield players")
    c.metric("Automatic decision coverage", "0 / 129", help="All held-out photos returned Uncertain")
    st.caption("The selected pipeline was evaluated with frozen thresholds. Ball and actual offside accuracy require manual reference labels, which are still pending.")
