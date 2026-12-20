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
# Demo cases bundled in assets/demo so they also work on the hosted app.
# Manual values are disclosed inputs (clicked on the photo), exactly like the Calibration tab.
DEMO_CASES = {
    "Onside · Everton vs Liverpool (191.jpg)": {
        "file": "191.jpg", "mode": "Manual calibration", "attacking_team": "Team B", "direction": "Right",
        "half": "Confirmed opponents' half",
        "calibration": {"ball": [(819, 343)], "goalkeeper": [(1480, 453)],
                        "line1": [(777, 230), (1787, 455)], "line2": [(398, 407), (1919, 945)]},
        "note": "Manual inputs: team, direction, ball, goalkeeper and two goal-parallel lines. "
                "The ball sets the offside line; the passer is skipped; the other Everton attacker is behind the line.",
    },
    "Uncertain · Liverpool vs Palace, automatic (164.jpg)": {
        "file": "164.jpg", "mode": "Automatic",
        "note": "No manual inputs. The goalkeeper blends into the net and Liverpool pushes high, "
                "so the goalkeeper and the attacking team cannot be confirmed: the system refuses to guess.",
    },
    "Onside · Liverpool vs Palace, calibrated (164.jpg)": {
        "file": "164.jpg", "mode": "Manual calibration", "attacking_team": "Team B", "direction": "Automatic",
        "half": "Infer from goal area", "calibration": {"goalkeeper": [(1674, 432)]},
        "note": "Manual inputs: attacking team and goalkeeper only. The ball is the offside line; Salah (with the ball) "
                "is the passer; every other Liverpool player is behind the ball.",
    },
}

CALIBRATION_TARGETS = {
    "Ball ground position": ("ball", 1, (255, 215, 0)),
    "Goalkeeper feet": ("goalkeeper", 1, (35, 230, 105)),
    "First goal-parallel line": ("line1", 2, (255, 95, 255)),
    "Second goal-parallel line": ("line2", 2, (120, 210, 255)),
    "Goal mouth (post bases)": ("goal", 2, (0, 255, 150)),
    "Halfway line": ("halfway", 2, (255, 255, 255)),
}
STATUS_STYLES = {   # text colour, background, icon, one-line meaning
    "Potential Offside": ("#9C2A20", "#FDEDEB", "🚩", "An attacker is beyond the offside line at the moment of the pass."),
    "Onside": ("#17603F", "#E6F4EC", "✅", "Every judged attacker is behind or level with the offside line."),
    "Uncertain": ("#8A5A06", "#FDF4DE", "⚠️", "Evidence is missing or a player is too close to the line to call."),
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


def show_verdict(result):
    colour, background, icon, meaning = STATUS_STYLES[result["status"]]
    st.markdown(f'''<div class="verdict" style="background:{background};color:{colour}">
        <div class="verdict-icon">{icon}</div>
        <div><div class="verdict-label">Decision</div><div class="verdict-title">{result["status"]}</div>
        <div class="verdict-text">{meaning}<br><span>{result["reason"]}</span></div></div></div>''',
                unsafe_allow_html=True)


def show_result_details(result):
    st.markdown('<div class="panel-title">Evidence found in the photo</div>', unsafe_allow_html=True)
    chips = "".join(f'<div class="chip {"ok" if found else "missing"}">{"●" if found else "○"} {label}'
                    f'<span>{"found" if found else "missing"}</span></div>' for label, found in evidence_rows(result))
    st.markdown(f'<div class="chips">{chips}</div>', unsafe_allow_html=True)
    facts = [("Attacking team", result["attacking_team"] or "Unresolved"),
             ("Direction of attack", (result["direction"] or "Unresolved").title()),
             ("Offside line through", result.get("reference_source", "Unresolved").title())]
    st.markdown("".join(f'<div class="fact"><span>{name}</span><strong>{value}</strong></div>' for name, value in facts),
                unsafe_allow_html=True)
    if result["opponents_half_assumed"]:
        st.caption("The opponents' half is assumed or was manually confirmed.")
    if result["manual_inputs"]:
        st.caption("Manual inputs: " + ", ".join(result["manual_inputs"]))


st.markdown("""
<style>
 .block-container {padding-top: 4.6rem; padding-bottom: 3rem; max-width: 1400px;}
 [data-testid="stSidebar"] {background: #0E2A20;}
 [data-testid="stSidebar"] * {color: #E4F1E9;}
 [data-testid="stSidebar"] [data-baseweb="select"] *, [data-testid="stSidebar"] input {color: #15291F;}
 [data-testid="stSidebar"] hr {border-color: #24493A;}
 [data-testid="stSidebar"] button {background: #17603F; border: 1px solid #2C8A5C;}
 [data-testid="stSidebar"] button:hover {background: #1E7A50; border-color: #A8DDBD;}
 [data-testid="stSidebar"] button p {color: #FFFFFF; font-weight: 600;}
 .hero {position: relative; overflow: hidden; border-radius: 20px; padding: 30px 34px; margin-bottom: 22px; color: #fff;
        background: linear-gradient(120deg, #0E2A20 0%, #17603F 62%, #2C8A5C 100%);
        box-shadow: 0 10px 30px rgba(14, 42, 32, .18);}
 .hero:before {content: ""; position: absolute; right: -70px; top: -70px; width: 280px; height: 280px;
        border: 3px solid rgba(255,255,255,.16); border-radius: 50%;}
 .hero:after {content: ""; position: absolute; right: 70px; top: 0; bottom: 0; width: 3px; background: rgba(255,255,255,.14);}
 .hero .eyebrow {color: #A8DDBD; font-size: .78rem; font-weight: 700; letter-spacing: .14em; text-transform: uppercase; margin: 0 0 8px;}
 .hero h1 {color: #fff; font-size: 2.6rem; line-height: 1.05; margin: 0 0 10px; padding: 0;}
 .hero p {color: #D8EEE1; font-size: 1.05rem; margin: 0; max-width: 720px;}
 .tags {margin-top: 16px; display: flex; gap: 8px; flex-wrap: wrap;}
 .tags span {background: rgba(255,255,255,.12); border: 1px solid rgba(255,255,255,.22); color: #fff;
        border-radius: 999px; padding: 4px 12px; font-size: .8rem; font-weight: 600;}
 [data-testid="stMetric"] {background: #fff; border: 1px solid #DDE9E1; border-radius: 14px; padding: 14px 18px;
        box-shadow: 0 2px 10px rgba(14, 42, 32, .05);}
 [data-testid="stMetricLabel"] {color: #5E7268;}
 [data-testid="stMetricValue"] {font-weight: 700; color: #17603F;}
 .verdict {display: flex; gap: 18px; align-items: center; border-radius: 16px; padding: 18px 22px; margin: 6px 0 16px;
        box-shadow: 0 2px 12px rgba(14, 42, 32, .06);}
 .verdict-icon {font-size: 2.3rem; line-height: 1;}
 .verdict-label {font-size: .72rem; font-weight: 700; letter-spacing: .12em; text-transform: uppercase; opacity: .75;}
 .verdict-title {font-size: 1.7rem; font-weight: 800; line-height: 1.15;}
 .verdict-text {font-size: .92rem; margin-top: 2px;}
 .verdict-text span {opacity: .78; font-size: .85rem;}
 .panel-title {font-weight: 700; color: #15291F; font-size: 1.02rem; margin: 4px 0 10px;}
 .chips {display: flex; flex-direction: column; gap: 7px; margin-bottom: 16px;}
 .chip {display: flex; justify-content: space-between; align-items: center; border-radius: 10px; padding: 8px 12px;
        font-weight: 600; font-size: .9rem;}
 .chip span {font-size: .72rem; font-weight: 700; text-transform: uppercase; letter-spacing: .08em;}
 .chip.ok {background: #E6F4EC; color: #17603F;}
 .chip.missing {background: #F2F4F3; color: #7B8B83;}
 .fact {display: flex; justify-content: space-between; border-bottom: 1px solid #E3ECE6; padding: 8px 2px; font-size: .9rem;}
 .fact span {color: #5E7268;}
 .fact strong {color: #15291F;}
 .steps {display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; margin-top: 8px;}
 .step {background: #fff; border: 1px solid #DDE9E1; border-radius: 16px; padding: 20px;
        box-shadow: 0 2px 10px rgba(14, 42, 32, .05);}
 .step b {display: inline-flex; width: 30px; height: 30px; border-radius: 50%; background: #17603F; color: #fff;
        align-items: center; justify-content: center; margin-bottom: 10px;}
 .step h4 {margin: 0 0 6px; color: #15291F;}
 .step p {margin: 0; color: #5E7268; font-size: .92rem;}
 .flow {display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin: 6px 0 18px;}
 .flow div {background: #fff; border: 1px solid #DDE9E1; border-radius: 12px; padding: 10px 14px; font-size: .86rem;}
 .flow div strong {display: block; color: #17603F;}
 .flow i {color: #9FB5A9; font-style: normal; font-weight: 700;}
 .stTabs [data-baseweb="tab-list"] {gap: 6px;}
 .stTabs [data-baseweb="tab"] {border-radius: 10px 10px 0 0; padding: 8px 18px; font-weight: 600;}
</style>
<div class="hero"><p class="eyebrow">MIU · Image Processing · Project 94 · Team 55</p><h1>⚽ Offside Detection</h1>
<p>Upload a photo taken at the moment of a pass. Classical image processing finds the pitch, players, teams, ball and
perspective, then applies IFAB Law 11.</p>
<div class="tags"><span>HSV + morphology</span><span>Connected components</span><span>K-means teams</span>
<span>Hough + vanishing point</span><span>No deep learning</span></div></div>
""", unsafe_allow_html=True)


with st.sidebar:
    st.header("Match photograph")
    available = {label: PROJECT_DIR / "data" / "train" / filename
                 for label, filename in EXAMPLES.items()
                 if (PROJECT_DIR / "data" / "train" / filename).is_file()}
    sources = ["Demo cases"] + (["Development example"] if available else []) + ["Upload photo"]
    source = st.radio("Image source", sources)
    example_path = None
    contents = None
    demo = None
    if source == "Demo cases":
        demo_label = st.selectbox("Choose a demo case", list(DEMO_CASES))
        demo = DEMO_CASES[demo_label]
        example_path = PROJECT_DIR / "assets" / "demo" / demo["file"]
        contents = example_path.read_bytes()
        image_name = example_path.name
        if st.session_state.get("demo_choice") != demo_label:      # apply the case's mode once, when chosen
            st.session_state.analysis_mode = demo["mode"]
        st.caption(demo["note"])
    elif source == "Development example":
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
    st.markdown("""<div class="steps">
      <div class="step"><b>1</b><h4>Upload a photo</h4><p>A broadcast-style photo of the moment the ball is played.</p></div>
      <div class="step"><b>2</b><h4>Automatic analysis</h4><p>Pitch, players, teams, ball and pitch lines are found step by step.</p></div>
      <div class="step"><b>3</b><h4>Decision</h4><p>Offside, Onside or Uncertain. Missing evidence can be marked by hand in Calibration.</p></div>
    </div>""", unsafe_allow_html=True)
    st.stop()

image = decode_image(contents)
if image is None or min(image.shape[:2]) < 32:
    st.error("Please choose a readable football image of at least 32 × 32 pixels.")
    st.stop()

photo_id = hashlib.sha256(contents).hexdigest()[:16]
initialize_calibration(photo_id)
if demo is not None and st.session_state.get("demo_choice") != demo_label:
    st.session_state.demo_choice = demo_label
    st.session_state.calibration = dict(demo.get("calibration", {}))
    st.session_state.attacking_team = demo.get("attacking_team", "Automatic")
    st.session_state.direction = demo.get("direction", "Automatic")
    st.session_state.half = demo.get("half", "Infer from goal area")
    st.session_state.calibration_generation = st.session_state.get("calibration_generation", 0) + 1
elif demo is None:
    st.session_state.demo_choice = None

with st.sidebar:
    if mode == "Manual calibration":
        st.subheader("Manual controls")
        if example_path is not None and example_path.name == "191.jpg" and image.shape[:2] == (1080, 1920):
            st.button("Load notebook calibration", on_click=load_notebook_example, width="stretch",
                      help="Loads the disclosed manual points used in notebook section 7.4.")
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
        show_verdict(result)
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
    st.subheader("How the pipeline works")
    st.markdown("""<div class="flow">
      <div><strong>1 · Pitch</strong>Adaptive HSV + morphology</div><i>→</i>
      <div><strong>2 · Players</strong>N8 components + shape</div><i>→</i>
      <div><strong>3 · Teams</strong>HSV histogram + K-means</div><i>→</i>
      <div><strong>4 · Ball</strong>Compactness + grass</div><i>→</i>
      <div><strong>5 · Geometry</strong>Canny + Hough + vanishing point</div><i>→</i>
      <div><strong>6 · Law 11</strong>Ball vs second-last opponent</div>
    </div>""", unsafe_allow_html=True)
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
    c.metric("Automatic decision coverage", "3 / 301", help="Three non-uncertain outputs; 300.jpg and 429.jpg are not trustworthy")
    st.subheader("Held-out test measurements")
    a, b, c = st.columns(3)
    a.metric("Player F1", "74.7%", help="129 held-out images, IoU ≥ 0.30")
    b.metric("Matched team accuracy", "94.0%", help="1,134 matched outfield players")
    c.metric("Automatic decision coverage", "1 / 129", help="164.jpg, correctly Onside; all other held-out photos returned Uncertain")
    st.caption("The selected pipeline was evaluated with frozen thresholds. Ball and actual offside accuracy require manual reference labels, which are still pending.")
