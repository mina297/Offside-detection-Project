"""Classical image-processing pipeline shared by the notebook and Streamlit demo.

All detection functions operate on image pixels and optional user input.
"""

from collections import Counter

import cv2
import numpy as np


# 4.2 Pitch segmentation

GRASS_HUE_WINDOW = 12        # keep hues within ±12 of the dominant grass hue
MIN_SATURATION = 50
MIN_VALUE = 40
OPEN_KERNEL_SIZE = 5
CLOSE_KERNEL_SIZE = 25


def find_grass_hue(image_hsv):
    # Hue histogram of saturated pixels only (grey/white pixels have meaningless hue)
    saturated = cv2.inRange(image_hsv, (0, MIN_SATURATION, 0), (179, 255, 255))
    hue_histogram = cv2.calcHist([image_hsv], [0], saturated, [180], [0, 180]).ravel()
    # The grass is the dominant green-ish hue (search between 25 and 100)
    return 25 + int(np.argmax(hue_histogram[25:100]))


def get_grass_mask(image_bgr):
    image_hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    grass_hue = find_grass_hue(image_hsv)
    lower = (grass_hue - GRASS_HUE_WINDOW, MIN_SATURATION, MIN_VALUE)
    upper = (grass_hue + GRASS_HUE_WINDOW, 255, 255)
    return cv2.inRange(image_hsv, lower, upper)


def keep_largest_component(mask):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count <= 1:                      # only background: nothing found
        return mask
    largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    return np.where(labels == largest, 255, 0).astype(np.uint8)


def get_pitch_mask(grass_mask):
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (OPEN_KERNEL_SIZE, OPEN_KERNEL_SIZE))
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (CLOSE_KERNEL_SIZE, CLOSE_KERNEL_SIZE))
    cleaned = cv2.morphologyEx(grass_mask, cv2.MORPH_OPEN, open_kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, close_kernel)
    largest = keep_largest_component(cleaned)

    contours, _ = cv2.findContours(largest, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    pitch_mask = np.zeros_like(grass_mask)
    if contours:
        hull = cv2.convexHull(max(contours, key=cv2.contourArea))
        cv2.fillPoly(pitch_mask, [hull], 255)
    return pitch_mask


# 4.3 Player detection

PLAYER_IMAGE_HEIGHT = 540
WHITE_MAX_SATURATION = 75
WHITE_MIN_VALUE = 140
WHITE_OPEN_SIZE = 5
PLAYER_OPEN_SIZE = 3
PLAYER_CLOSE_SIZE = (3, 5)  # width, height
PLAYER_MIN_HEIGHT, PLAYER_MAX_HEIGHT = 18, 100
PLAYER_MIN_AREA = 60
PLAYER_MIN_ASPECT, PLAYER_MAX_ASPECT = 0.20, 1.15
PLAYER_MIN_EXTENT = 0.20
PLAYER_MIN_COMPACTNESS = 0.008
PLAYER_BOX_PADDING = 0.10
COMPONENT_MIN_HEIGHT, COMPONENT_MAX_HEIGHT = 10, 140
COMPONENT_MIN_WIDTH, COMPONENT_MAX_WIDTH = 4, 140
COMPONENT_MIN_AREA = 25

# Alternative height/shape thresholds for the perspective experiment.
PERSPECTIVE_BASE_HEIGHT = 23
PERSPECTIVE_HEIGHT_SLOPE = 0.08
PERSPECTIVE_MIN_SCALE, PERSPECTIVE_MAX_SCALE = 0.42, 2.0
PERSPECTIVE_MIN_ASPECT, PERSPECTIVE_MAX_ASPECT = 0.18, 1.25
PERSPECTIVE_MIN_AREA = 45
PERSPECTIVE_MIN_EXTENT = 0.15
PERSPECTIVE_MIN_COMPACTNESS = 0.006


def player_foreground(image_bgr):
    height, width = image_bgr.shape[:2]
    resized_width = max(1, round(width * PLAYER_IMAGE_HEIGHT / height))
    resized = cv2.resize(image_bgr, (resized_width, PLAYER_IMAGE_HEIGHT), interpolation=cv2.INTER_AREA)
    grass = get_grass_mask(resized)
    pitch = get_pitch_mask(grass)
    foreground = cv2.bitwise_and(pitch, cv2.bitwise_not(grass))
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    white = cv2.inRange(hsv, (0, 0, WHITE_MIN_VALUE), (179, WHITE_MAX_SATURATION, 255))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (WHITE_OPEN_SIZE, WHITE_OPEN_SIZE))
    thick_white = cv2.morphologyEx(white, cv2.MORPH_OPEN, kernel)
    thin_white = cv2.subtract(white, thick_white)
    without_lines = cv2.bitwise_and(foreground, cv2.bitwise_not(thin_white))
    return resized, foreground, thin_white, without_lines


def clean_player_mask(mask, close_size=PLAYER_CLOSE_SIZE):
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, close_size)
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (PLAYER_OPEN_SIZE, PLAYER_OPEN_SIZE))
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel)
    return cv2.morphologyEx(closed, cv2.MORPH_OPEN, open_kernel)


def player_components(mask):
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    components = []
    for label, (x, y, w, h, area) in enumerate(stats[1:], 1):
        # Exclude tiny regions or very large structures before calculating their perimeter.
        if (not COMPONENT_MIN_HEIGHT <= h <= COMPONENT_MAX_HEIGHT
                or not COMPONENT_MIN_WIDTH <= w <= COMPONENT_MAX_WIDTH or area < COMPONENT_MIN_AREA):
            continue
        region = (labels[y:y+h, x:x+w] == label).astype(np.uint8) * 255
        contours, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        perimeter = sum(cv2.arcLength(contour, True) for contour in contours)
        compactness = area / perimeter**2 if perimeter else 0
        components.append((x, y, w, h, area, compactness))
    return components


def filter_player_components(components, original_shape, resized_shape,
                             perspective=False, padding=PLAYER_BOX_PADDING):
    height, width = original_shape[:2]
    scale_x = width / resized_shape[1]
    scale_y = height / resized_shape[0]
    players = []
    for x, y, w, h, area, compactness in components:
        aspect = w / h
        extent = area / (w * h)
        if perspective:
            expected_height = PERSPECTIVE_BASE_HEIGHT + PERSPECTIVE_HEIGHT_SLOPE * (y + h)
            valid = (PERSPECTIVE_MIN_SCALE * expected_height <= h <= PERSPECTIVE_MAX_SCALE * expected_height
                     and PERSPECTIVE_MIN_ASPECT <= aspect <= PERSPECTIVE_MAX_ASPECT
                     and area >= PERSPECTIVE_MIN_AREA and extent >= PERSPECTIVE_MIN_EXTENT
                     and compactness >= PERSPECTIVE_MIN_COMPACTNESS)
        else:
            valid = (PLAYER_MIN_HEIGHT <= h <= PLAYER_MAX_HEIGHT
                     and PLAYER_MIN_ASPECT <= aspect <= PLAYER_MAX_ASPECT
                     and area >= PLAYER_MIN_AREA and extent >= PLAYER_MIN_EXTENT
                     and compactness >= PLAYER_MIN_COMPACTNESS)
        if valid:
            pad = padding * h
            box = (max(0, round((x-pad) * scale_x)), max(0, round((y-pad) * scale_y)),
                   min(width, round((x+w+pad) * scale_x)), min(height, round((y+h+pad) * scale_y)))
            foot = (min(width-1, round((x+w/2) * scale_x)), min(height-1, round((y+h) * scale_y)))
            players.append({"box": box, "foot": foot})
    return players


def detect_players(image_bgr):
    resized, _, _, without_lines = player_foreground(image_bgr)
    cleaned = clean_player_mask(without_lines)
    components = player_components(cleaned)
    return filter_player_components(components, image_bgr.shape, resized.shape)


def draw_detected_players(image_rgb, players):
    result = image_rgb.copy()
    for player in players:
        x1, y1, x2, y2 = player["box"]
        cv2.rectangle(result, (x1, y1), (x2-1, y2-1), (255, 180, 0), 2)
        cv2.circle(result, player["foot"], 4, (0, 255, 255), -1)
    return result


# 4.4 Team classification

TORSO_SIDE_MARGIN = 0.20
TORSO_TOP, TORSO_BOTTOM = 0.20, 0.60
MIN_TORSO_PIXELS = 8
MIN_TORSO_FRACTION = 0.15
DARK_VALUE_LIMIT = 0.25
NEUTRAL_SATURATION_LIMIT = 0.25
BRIGHT_VALUE_LIMIT = 0.65
HUE_BIN_WIDTH = 15
JERSEY_HISTOGRAM_BINS = 15
TEAM_DISTANCE_RATIO = 0.60
MIN_REJECTION_DISTANCE = 0.06
MIN_TEAM_SEPARATION = 0.40
TEAM_CLUSTER_SEED = 42
KMEANS_MAX_ITERATIONS = 50
KMEANS_EPSILON = 0.001
KMEANS_ATTEMPTS = 5
TEAM_NAMES = ("Team A", "Team B", "Other")


def torso_box(box, top=TORSO_TOP, bottom=TORSO_BOTTOM):
    x1, y1, x2, y2 = box
    width, height = x2-x1, y2-y1
    return (round(x1 + TORSO_SIDE_MARGIN * width), round(y1 + top * height),
            round(x2 - TORSO_SIDE_MARGIN * width), round(y1 + bottom * height))


def jersey_colour_features(image_bgr, players, remove_grass=True,
                          top=TORSO_TOP, bottom=TORSO_BOTTOM):
    grass = get_grass_mask(image_bgr) if remove_grass else None
    features = []
    for player in players:
        x1, y1, x2, y2 = torso_box(player["box"], top, bottom)
        crop = image_bgr[y1:y2, x1:x2]
        if crop.size == 0:
            features.append(None)
            continue
        mask = grass[y1:y2, x1:x2] == 0 if remove_grass else np.ones(crop.shape[:2], dtype=bool)
        if np.count_nonzero(mask) < max(MIN_TORSO_PIXELS, MIN_TORSO_FRACTION * mask.size):
            features.append(None)
            continue

        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)[mask].astype(float)
        hue, saturation, value = hsv[:, 0], hsv[:, 1]/255, hsv[:, 2]/255
        hue_bin = 3 + (hue // HUE_BIN_WIDTH).astype(int)
        bins = np.where(value < DARK_VALUE_LIMIT, 0,
                        np.where(saturation < NEUTRAL_SATURATION_LIMIT,
                                 np.where(value < BRIGHT_VALUE_LIMIT, 1, 2), hue_bin))
        histogram = np.bincount(bins, minlength=JERSEY_HISTOGRAM_BINS) / len(bins)

        # Mean-colour alternatives for the comparison experiment.
        bgr_mean = (crop[mask] / 255).mean(axis=0)
        angle = hue * 2 * np.pi / 180
        chroma = saturation * value
        hsv_mean = np.stack([chroma * np.cos(angle), chroma * np.sin(angle), value], axis=1).mean(axis=0)
        features.append({"histogram": np.sqrt(histogram), "bgr": bgr_mean, "hsv": hsv_mean})
    return features


def cluster_jersey_features(features, feature_name="histogram", k=2,
                            rejection_ratio=TEAM_DISTANCE_RATIO, min_separation=MIN_TEAM_SEPARATION):
    labels = np.full(len(features), 2, dtype=int)  # Other by default
    valid_indices = [i for i, feature in enumerate(features) if feature is not None]
    if len(valid_indices) < k:
        return labels
    vectors = np.float32([features[i][feature_name] for i in valid_indices])
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, KMEANS_MAX_ITERATIONS, KMEANS_EPSILON)
    cv2.setRNGSeed(TEAM_CLUSTER_SEED)
    _, assignment, centres = cv2.kmeans(vectors, k, None, criteria, KMEANS_ATTEMPTS, cv2.KMEANS_PP_CENTERS)
    assignment = assignment.ravel()
    # For the k=3 experiment, the two most populated clusters represent the teams.
    counts = np.bincount(assignment, minlength=k)
    team_clusters = np.argsort(-counts, kind="stable")[:2]
    separation = np.linalg.norm(centres[team_clusters[0]] - centres[team_clusters[1]])
    if separation < min_separation:
        return labels
    for team, cluster in enumerate(team_clusters):
        for j in np.where(assignment == cluster)[0]:
            distance = np.linalg.norm(vectors[j] - centres[cluster])
            if rejection_ratio is None or distance <= max(MIN_REJECTION_DISTANCE, rejection_ratio * separation):
                labels[valid_indices[j]] = team
    return labels


def classify_teams(image_bgr, players):
    features = jersey_colour_features(image_bgr, players)
    labels = cluster_jersey_features(features)
    return [{**player, "team": TEAM_NAMES[label]} for player, label in zip(players, labels)]


TEAM_DISPLAY_COLORS = {"Team A": (255, 80, 80), "Team B": (80, 170, 255), "Other": (255, 220, 0)}  # RGB


def draw_teams(image_rgb, players, show_torso=False):
    result = image_rgb.copy()
    for player in players:
        x1, y1, x2, y2 = player["box"]
        color = TEAM_DISPLAY_COLORS[player["team"]]
        cv2.rectangle(result, (x1, y1), (x2-1, y2-1), color, 3)
        cv2.circle(result, player["foot"], 4, color, -1)
        if show_torso:
            tx1, ty1, tx2, ty2 = torso_box(player["box"])
            cv2.rectangle(result, (tx1, ty1), (tx2-1, ty2-1), (255, 255, 255), 1)
    return result


# 4.5 Ball detection

GEOMETRY_IMAGE_HEIGHT = 720
BALL_MAX_SATURATION = 105
BALL_YELLOW_HUE_MIN, BALL_YELLOW_HUE_MAX = 18, 36
BALL_YELLOW_MIN_VALUE = 195
BALL_YELLOW_MIN_SATURATION = 65
BALL_MIN_VALUE = 165
BALL_MIN_SIZE, BALL_MAX_SIZE = 2, 16
BALL_MIN_AREA, BALL_MAX_AREA = 4, 170
BALL_MIN_ASPECT, BALL_MAX_ASPECT = 0.55, 1.80
BALL_MIN_COMPACTNESS = 0.033
BALL_MIN_GRASS_FRACTION = 0.42
BALL_PLAYER_SIZE_RATIO = 0.10
BALL_MIN_SCORE = 0.66
BALL_SCORE_MARGIN = 0.06
BALL_REFINED_MIN_SIZE = 3
BALL_REFINED_MIN_AREA = 7
BALL_MIN_RELATIVE_SIZE, BALL_MAX_RELATIVE_SIZE = 0.40, 1.80
BALL_MIN_REFINED_GRASS = 0.60
BALL_PLAYER_BODY_FRACTION = 0.78
BALL_SHOE_PENALTY = 0.20
BALL_SHOE_FOOT_DISTANCE = 0.15


def geometry_image(image_bgr):
    height, width = image_bgr.shape[:2]
    size = (max(1, round(width * GEOMETRY_IMAGE_HEIGHT / height)), GEOMETRY_IMAGE_HEIGHT)
    resized = cv2.resize(image_bgr, size, interpolation=cv2.INTER_AREA)
    scale = np.array([width/size[0], height/size[1]])
    grass = get_grass_mask(resized)
    pitch = get_pitch_mask(grass)
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    return resized, hsv, grass, pitch, scale


def ball_candidates(hsv, grass, pitch, scale, players, use_grass_surroundings=True, refined=True):
    white = cv2.inRange(hsv, (0, 0, BALL_MIN_VALUE), (179, BALL_MAX_SATURATION, 255))
    if refined:
        yellow = cv2.inRange(hsv, (BALL_YELLOW_HUE_MIN, BALL_YELLOW_MIN_SATURATION, BALL_YELLOW_MIN_VALUE),
                             (BALL_YELLOW_HUE_MAX, 255, 255))
        white = cv2.bitwise_or(white, yellow)
    mask = cv2.bitwise_and(white, pitch)
    _, labels, stats, centres = cv2.connectedComponentsWithStats(mask, connectivity=8)
    candidates = []
    height, width = mask.shape
    for label, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if not (BALL_MIN_SIZE <= w <= BALL_MAX_SIZE and BALL_MIN_SIZE <= h <= BALL_MAX_SIZE
                and BALL_MIN_AREA <= area <= BALL_MAX_AREA and BALL_MIN_ASPECT <= w/h <= BALL_MAX_ASPECT):
            continue
        if refined and (min(w, h) < BALL_REFINED_MIN_SIZE or area < BALL_REFINED_MIN_AREA):
            continue
        component = np.uint8(labels[y:y+h, x:x+w] == label) * 255
        contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        perimeter = sum(cv2.arcLength(contour, True) for contour in contours)
        # Add a small perimeter correction for tiny digital components.
        compactness = area / (perimeter + 4)**2
        if compactness < BALL_MIN_COMPACTNESS:
            continue
        radius = 2 * max(w, h)
        x0, y0 = centres[label]
        left, right = max(0, int(x0-radius)), min(width, int(x0+radius+1))
        top, bottom = max(0, int(y0-radius)), min(height, int(y0+radius+1))
        region = grass[top:bottom, left:right]
        grass_fraction = np.mean(region > 0) if region.size else 0
        if use_grass_surroundings and grass_fraction < (BALL_MIN_REFINED_GRASS if refined else BALL_MIN_GRASS_FRACTION):
            continue
        point = np.array([x0, y0]) * scale
        if refined and any(p["box"][0] <= point[0] <= p["box"][2]
                           and p["box"][1] <= point[1] <= p["box"][1] + BALL_PLAYER_BODY_FRACTION*(p["box"][3]-p["box"][1])
                           for p in players):
            continue
        if players:
            nearest = min(players, key=lambda p: np.linalg.norm(point - p["foot"]))
            expected_size = BALL_PLAYER_SIZE_RATIO * (nearest["box"][3] - nearest["box"][1]) / scale[1]
        else:
            expected_size = 6.0
        relative_size = max(w, h)/max(expected_size, 1)
        if refined and not BALL_MIN_RELATIVE_SIZE <= relative_size <= BALL_MAX_RELATIVE_SIZE:
            continue
        size_score = min(relative_size, 1/relative_size)
        shape_score = min(compactness / 0.08, 1.0)
        score = (0.25 * shape_score + 0.30 * grass_fraction + 0.45 * size_score if refined else
                 0.40 * shape_score + 0.35 * grass_fraction + 0.25 * size_score)
        if refined and players:
            px1, py1, px2, py2 = nearest["box"]
            near_foot = np.linalg.norm(point-np.asarray(nearest["foot"])) <= BALL_SHOE_FOOT_DISTANCE*(py2-py1)
            inside_box = px1 <= point[0] <= px2 and py1 <= point[1] <= py2
            if inside_box or near_foot:
                score -= BALL_SHOE_PENALTY
        candidates.append({"point": tuple(point), "score": float(score), "compactness": float(compactness),
                           "box": (round(x*scale[0]), round(y*scale[1]),
                                   round((x+w)*scale[0]), round((y+h)*scale[1]))})
    return sorted(candidates, key=lambda c: c["score"], reverse=True)


def select_ball(candidates):
    if not candidates or candidates[0]["score"] < BALL_MIN_SCORE:
        return None
    if len(candidates) > 1 and candidates[0]["score"] - candidates[1]["score"] < BALL_SCORE_MARGIN:
        return None
    return candidates[0]["point"]


def detect_ball(image_bgr, players):
    _, hsv, grass, pitch, scale = geometry_image(image_bgr)
    candidates = ball_candidates(hsv, grass, pitch, scale, players)
    return select_ball(candidates), candidates


# 4.6 Pitch lines and vanishing point

LINE_MAX_SATURATION = 90
LINE_MIN_VALUE = 145
LINE_CANNY_LOW, LINE_CANNY_HIGH = 50, 150
LINE_HOUGH_THRESHOLD = 35
LINE_MIN_LENGTH = 55
LINE_MAX_GAP = 22
LINE_MIN_GRASS_NEARBY = 0.45
LINE_DUPLICATE_ANGLE = 5
LINE_DUPLICATE_DISTANCE = 9
VP_MIN_TRANSVERSE_ANGLE = 17
VP_MIN_ANGLE_DIFFERENCE = 2
VP_MAX_ANGLE_ERROR = 4
VP_MAX_GOAL_ANGLE = 13
VP_MAX_DISTANCE = 25
VP_MIN_HORIZON_GAP = 18
VP_MIN_SUPPORT = 2
VP_MIN_SUPPORT_WITHOUT_GOAL = 3
VP_AMBIGUITY_RATIO = 0.85
VP_MIN_SEPARATION = 0.15


def segment_length(segment):
    return np.linalg.norm(np.array(segment[1]) - segment[0])


def segment_angle(segment):
    dx, dy = np.array(segment[1]) - segment[0]
    return np.degrees(np.arctan2(dy, dx)) % 180


def angle_difference(first, second):
    return abs((first-second+90) % 180 - 90)


def line_coefficients(segment):
    first, second = segment
    line = np.cross([*first, 1], [*second, 1]).astype(float)
    length = np.linalg.norm(line[:2])
    return line/length if length else None


def line_intersection(first, second):
    a, b = line_coefficients(first), line_coefficients(second)
    if a is None or b is None:
        return None
    point = np.cross(a, b)
    return point[:2]/point[2] if abs(point[2]) > 1e-8 else None


def segment_white_support(mask, segment, radius=2):
    length = max(2, round(segment_length(segment)))
    points = np.linspace(segment[0], segment[1], length).round().astype(int)
    expanded = cv2.dilate(mask, np.ones((2*radius+1, 2*radius+1), np.uint8)) if radius else mask
    h, w = mask.shape
    x, y = points[:, 0], points[:, 1]
    inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    return float(np.mean(expanded[y[inside], x[inside]] > 0)) if inside.any() else 0


def hough_segments(mask, threshold, min_length, max_gap):
    edges = cv2.Canny(mask, LINE_CANNY_LOW, LINE_CANNY_HIGH)
    found = cv2.HoughLinesP(edges, 1, np.pi/180, threshold,
                            minLineLength=min_length, maxLineGap=max_gap)
    if found is None:
        return []
    return [np.array(line.reshape(2, 2), dtype=float) for line in found]


def remove_duplicate_lines(segments):
    unique = []
    for segment in sorted(segments, key=segment_length, reverse=True):
        middle = segment.mean(axis=0)
        duplicate = False
        for kept in unique:
            line = line_coefficients(kept)
            if (angle_difference(segment_angle(segment), segment_angle(kept)) < LINE_DUPLICATE_ANGLE
                    and abs(line @ np.array([*middle, 1])) < LINE_DUPLICATE_DISTANCE):
                duplicate = True
                break
        if not duplicate:
            unique.append(segment)
    return unique


def detect_pitch_lines(hsv, grass, pitch):
    white = cv2.inRange(hsv, (0, 0, LINE_MIN_VALUE), (179, LINE_MAX_SATURATION, 255))
    white_pitch = cv2.bitwise_and(white, pitch)
    near_grass = cv2.dilate(grass, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    segments = hough_segments(white_pitch, LINE_HOUGH_THRESHOLD, LINE_MIN_LENGTH, LINE_MAX_GAP)
    segments = [segment for segment in segments
                if segment_white_support(near_grass, segment, radius=0) >= LINE_MIN_GRASS_NEARBY]
    return remove_duplicate_lines(segments), white


def vanishing_point_from_lines(segments, shape, ground_points, goal_line=None):
    height, width = shape[:2]
    # A goal-mouth line is a direct goal-parallel cue. Include it as independent evidence.
    if goal_line is not None:
        goal_angle = segment_angle(goal_line)
        candidates = [s for s in segments if angle_difference(segment_angle(s), goal_angle) <= VP_MAX_GOAL_ANGLE]
        candidates = remove_duplicate_lines([np.asarray(goal_line, dtype=float)] + candidates)
        minimum_support = VP_MIN_SUPPORT
    else:
        candidates = [s for s in segments if angle_difference(segment_angle(s), 0) >= VP_MIN_TRANSVERSE_ANGLE]
        minimum_support = VP_MIN_SUPPORT_WITHOUT_GOAL
    horizon_limit = min((p[1] for p in ground_points), default=height*0.45) - VP_MIN_HORIZON_GAP
    hypotheses = []
    for i, first in enumerate(candidates):
        for second in candidates[i+1:]:
            if angle_difference(segment_angle(first), segment_angle(second)) < VP_MIN_ANGLE_DIFFERENCE:
                continue
            point = line_intersection(first, second)
            if point is None or point[1] >= horizon_limit or np.linalg.norm(point) > VP_MAX_DISTANCE * max(width, height):
                continue
            if goal_line is not None and angle_difference(segment_angle(goal_line), segment_angle(np.array([goal_line[0], point]))) > VP_MAX_ANGLE_ERROR:
                continue
            inliers = [s for s in candidates if angle_difference(segment_angle(s),
                       segment_angle(np.array([s.mean(axis=0), point]))) <= VP_MAX_ANGLE_ERROR]
            if len(inliers) >= minimum_support:
                score = sum(segment_length(s) for s in inliers)
                hypotheses.append((score, point, inliers))
    if not hypotheses:
        return None, []
    hypotheses.sort(key=lambda item: item[0], reverse=True)
    score, point, inliers = hypotheses[0]
    # Another comparably supported point with a very different line direction is ambiguous.
    reference = np.array([width/2, height])
    for other_score, other, _ in hypotheses[1:]:
        if other_score < VP_AMBIGUITY_RATIO * score:
            break
        if (np.linalg.norm(other-point) > VP_MIN_SEPARATION * width
                and angle_difference(segment_angle(np.array([reference, point])),
                                     segment_angle(np.array([reference, other]))) > 2 * VP_MAX_ANGLE_ERROR):
            return None, []
    return tuple(point), inliers


def manual_pitch_geometry(lines, image_shape):
    first, second = [np.asarray(line, dtype=float) for line in lines]
    if min(segment_length(first), segment_length(second)) < 2:
        return None
    difference = angle_difference(segment_angle(first), segment_angle(second))
    if difference < VP_MIN_ANGLE_DIFFERENCE:
        dx, dy = first[1] - first[0]
        if abs(dy) < 1e-6:
            return None
        return {"vanishing_point": None, "slope": float(dx/dy), "reference_y": image_shape[0]}
    point = line_intersection(first, second)
    if point is None:
        return None
    return {"vanishing_point": tuple(point), "slope": None, "reference_y": image_shape[0]}


def pitch_coordinate(point, geometry):
    x, y = point
    reference_y = geometry["reference_y"]
    if geometry["vanishing_point"] is None:
        return float(x + geometry["slope"] * (reference_y-y))
    vx, vy = geometry["vanishing_point"]
    if y-vy < VP_MIN_HORIZON_GAP * reference_y / GEOMETRY_IMAGE_HEIGHT or reference_y <= vy:
        return None
    return float(vx + (x-vx) * (reference_y-vy) / (y-vy))


# 4.7 Attacking direction and goalkeeper identification

GOAL_POST_ANGLE_TOLERANCE = 15
GOAL_MIN_POST_HEIGHT, GOAL_MAX_POST_HEIGHT = 19, 145
GOAL_MIN_WIDTH, GOAL_MAX_WIDTH = 24, 280
GOAL_MIN_POST_HEIGHT_RATIO = 0.55
GOAL_MIN_WIDTH_HEIGHT_RATIO, GOAL_MAX_WIDTH_HEIGHT_RATIO = 0.8, 7.0
GOAL_MIN_CROSSBAR_SUPPORT = 0.76
GOAL_MIN_GROUND_SUPPORT = 0.50
GOAL_SIDE_MARGIN = 0.10
GOAL_MIN_BASE_Y, GOAL_MAX_BASE_Y = 0.09, 0.60
GOAL_MIN_BASE_WHITE_SUPPORT = 0.30
GOAL_PITCH_NEIGHBOURHOOD = (291, 91)  # vertical, horizontal
GOAL_MAX_BASE_ANGLE = 45
GOAL_SCORE_MARGIN = 0.10
GOALKEEPER_MAX_DISTANCE = 1.8
GOALKEEPER_DISTANCE_MARGIN = 0.30
TEAM_GOAL_NEIGHBOURS = 3
TEAM_GOAL_POSITION_MARGIN = 0.02
BALL_OWNER_MAX_DISTANCE = 0.60


def find_goal_frame(white, grass, pitch):
    height, width = white.shape
    near_pitch = cv2.dilate(pitch, np.ones(GOAL_PITCH_NEIGHBOURHOOD, np.uint8))
    goal_mask = cv2.bitwise_and(white, near_pitch)
    # Elevated side-view photos in this dataset place the goal toward the far side.
    goal_mask[round((GOAL_MAX_BASE_Y+0.10)*height):, :] = 0
    goal_mask[:round(0.02*height), :] = 0
    near_grass = cv2.dilate(grass, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
    posts = []
    for segment in hough_segments(goal_mask, 15, GOAL_MIN_POST_HEIGHT, 6):
        length = segment_length(segment)
        if (angle_difference(segment_angle(segment), 90) <= GOAL_POST_ANGLE_TOLERANCE
                and GOAL_MIN_POST_HEIGHT <= length <= GOAL_MAX_POST_HEIGHT):
            posts.append(segment[np.argsort(segment[:, 1])])
    posts = remove_duplicate_lines(posts)
    # Dilate once for efficient line sampling.
    supported_white = cv2.dilate(goal_mask, np.ones((5, 5), np.uint8))
    candidates = []
    for i, first in enumerate(posts):
        for second in posts[i+1:]:
            top_line = np.array([first[0], second[0]])
            ground_line = np.array([first[1], second[1]])
            centre_ground = ground_line.mean(axis=0)
            width_px = segment_length(ground_line)
            first_height, second_height = segment_length(first), segment_length(second)
            average_height = (first_height+second_height)/2
            height_ratio = min(first_height, second_height)/max(first_height, second_height)
            if (not GOAL_MIN_WIDTH <= width_px <= GOAL_MAX_WIDTH
                    or abs(first[1, 0]-second[1, 0]) < GOAL_MIN_WIDTH
                    or height_ratio < GOAL_MIN_POST_HEIGHT_RATIO
                    or not GOAL_MIN_WIDTH_HEIGHT_RATIO <= width_px/average_height <= GOAL_MAX_WIDTH_HEIGHT_RATIO
                    or angle_difference(segment_angle(top_line), segment_angle(ground_line)) > 12
                    or angle_difference(segment_angle(ground_line), 0) > GOAL_MAX_BASE_ANGLE
                    or abs(centre_ground[0]/width-0.5) < GOAL_SIDE_MARGIN
                    or not GOAL_MIN_BASE_Y <= centre_ground[1]/height <= GOAL_MAX_BASE_Y):
                continue
            crossbar = segment_white_support(supported_white, top_line, radius=0)
            ground_support = segment_white_support(near_grass, ground_line, radius=0)
            base_white = segment_white_support(supported_white, ground_line, radius=0)
            if (crossbar < GOAL_MIN_CROSSBAR_SUPPORT or ground_support < GOAL_MIN_GROUND_SUPPORT
                    or base_white < GOAL_MIN_BASE_WHITE_SUPPORT):
                continue
            score = 0.40*crossbar + 0.20*height_ratio + 0.20*ground_support + 0.20*base_white
            candidates.append({"ground_line": ground_line, "crossbar": top_line, "score": score,
                               "direction": "left" if centre_ground[0] < width/2 else "right"})
    if not candidates:
        return None
    candidates.sort(key=lambda c: c["score"], reverse=True)
    best = candidates[0]
    # Similar-looking frames on different sides make automatic direction ambiguous.
    if any(c["direction"] != best["direction"] and c["score"] >= best["score"]-GOAL_SCORE_MARGIN for c in candidates[1:]):
        return None
    return best


def identify_goalkeeper(players, goal_line):
    if goal_line is None:
        return None
    goal_line = np.asarray(goal_line, dtype=float)
    centre = goal_line.mean(axis=0)
    goal_width = segment_length(goal_line)
    if goal_width <= 0:
        return None
    candidates = [(np.linalg.norm(np.array(player["foot"])-centre)/goal_width, i)
                  for i, player in enumerate(players) if player["team"] == "Other"]
    candidates = sorted((distance, i) for distance, i in candidates if distance <= GOALKEEPER_MAX_DISTANCE)
    if not candidates or (len(candidates)>1 and candidates[1][0]-candidates[0][0] < GOALKEEPER_DISTANCE_MARGIN):
        return None
    return candidates[0][1]


def infer_attacking_team(players, direction, geometry, ball, image_width):
    if direction not in ("left", "right") or geometry is None:
        return None
    sign = 1 if direction == "right" else -1
    ranked = []
    for player in players:
        coordinate = pitch_coordinate(player["foot"], geometry)
        if player["team"] in TEAM_NAMES[:2] and coordinate is not None:
            ranked.append((sign*coordinate, player))
    ranked.sort(key=lambda pair: pair[0], reverse=True)
    if len(ranked) < TEAM_GOAL_NEIGHBOURS:
        return None
    nearest_teams = Counter(p["team"] for _, p in ranked[:TEAM_GOAL_NEIGHBOURS])
    defenders, count = nearest_teams.most_common(1)[0]
    attacker = TEAM_NAMES[1] if defenders == TEAM_NAMES[0] else TEAM_NAMES[0]
    attacker_positions = [q for q, p in ranked if p["team"] == attacker]
    defender_positions = [q for q, p in ranked if p["team"] == defenders]
    if (count < 2 or not attacker_positions or not defender_positions
            or np.median(defender_positions)-np.median(attacker_positions) < TEAM_GOAL_POSITION_MARGIN*image_width):
        return None
    if ball is not None:
        owner = min((p for _, p in ranked), key=lambda p: np.linalg.norm(np.array(p["foot"])-ball))
        distance = np.linalg.norm(np.array(owner["foot"])-ball)
        owner_height = owner["box"][3]-owner["box"][1]
        if distance <= BALL_OWNER_MAX_DISTANCE*owner_height and owner["team"] != attacker:
            return None
    return attacker


# 4.8 Offside decision

FOOT_ERROR_TOLERANCE = 16 / PLAYER_IMAGE_HEIGHT
MIN_DEFENDERS = 2
MIN_TEAM_PLAYERS = 3        # a real attack shows several players of both teams
HALFWAY_MAX_ANGLE_ERROR = 8


PASSER_MAX_DISTANCE = 1.0      # ball-to-foot distance, in player box heights (a dribbler pushes the ball about one stride ahead)


def find_passer(attackers, ball):
    """Index of the attacker whose feet are nearest the ball, if close enough to be playing it."""
    if not attackers or ball is None:
        return None
    distances = [np.linalg.norm(np.asarray(p["foot"]) - ball) / max(1, p["box"][3] - p["box"][1])
                 for p in attackers]
    best = int(np.argmin(distances))
    return best if distances[best] <= PASSER_MAX_DISTANCE else None


def projected_tolerance(point, geometry, image_height):
    # A horizontal pixel perturbation at the reference is transformed by the projection.
    delta = FOOT_ERROR_TOLERANCE * image_height
    centre = pitch_coordinate(point, geometry)
    left = pitch_coordinate((point[0]-delta, point[1]), geometry)
    right = pitch_coordinate((point[0]+delta, point[1]), geometry)
    if centre is None or left is None or right is None:
        return None
    return max(abs(centre-left), abs(right-centre))


def decide_offside(players, attacking_team, direction, ball, goalkeeper, geometry, image_shape,
                   halfway_line=None, opponents_half_confirmed=False):
    decision = {"status": "Uncertain", "reason": "", "reference": None, "tolerance": None, "attackers": []}
    if attacking_team not in TEAM_NAMES[:2] or direction not in ("left", "right"):
        decision["reason"] = "Attacking team or direction unresolved"
        return decision
    if ball is None or geometry is None:
        decision["reason"] = "Ball or pitch geometry unresolved"
        return decision
    sign = 1 if direction == "right" else -1
    defending_team = TEAM_NAMES[1] if attacking_team == TEAM_NAMES[0] else TEAM_NAMES[0]
    attackers = [p for p in players if p["team"] == attacking_team]
    # The teammate playing the ball (the passer) is not judged by Law 11: drop the attacker at the ball.
    passer = find_passer(attackers, ball)
    if passer is not None:
        attackers.pop(passer)
    defenders = [p["foot"] for p in players if p["team"] == defending_team]
    if goalkeeper is not None:
        defenders.append(goalkeeper)
    team_sizes = [sum(p["team"] == team for p in players) for team in TEAM_NAMES[:2]]
    if min(team_sizes) < MIN_TEAM_PLAYERS:
        decision["reason"] = "Team colours not separated reliably (fewer than 3 players in a team)"
        return decision
    if not attackers or len(defenders) < MIN_DEFENDERS:
        decision["reason"] = "Insufficient identified players"
        return decision
    defender_coordinates = [pitch_coordinate(point, geometry) for point in defenders]
    ball_q = pitch_coordinate(ball, geometry)
    if ball_q is None or any(q is None for q in defender_coordinates):
        decision["reason"] = "Ground position too close to the vanishing point"
        return decision
    opponents = sorted(zip(defender_coordinates, defenders), key=lambda pair: sign*pair[0], reverse=True)
    # Without a detected goalkeeper, assume he is the last opponent (behind his defenders), so the
    # deepest outfield defender is the second-last opponent.
    defender_q, defender_point = opponents[1] if goalkeeper is not None else opponents[0]
    reference_q, reference_point = (ball_q, ball) if sign*ball_q > sign*defender_q else (defender_q, defender_point)
    tolerance = projected_tolerance(reference_point, geometry, image_shape[0])
    if tolerance is None:
        decision["reason"] = "Invalid reference geometry"
        return decision
    decision.update({"reference": reference_point, "reference_source": "ball" if sign*ball_q > sign*defender_q else "second-last opponent",
                     "reference_coordinate": reference_q, "tolerance": tolerance, "second_last_opponent": defender_point})
    halfway_q = None
    if halfway_line is not None:
        halfway_points = [pitch_coordinate(point, geometry) for point in halfway_line]
        halfway_middle = np.mean(halfway_line, axis=0)
        if geometry["vanishing_point"] is None:
            expected_line = np.array([halfway_middle, halfway_middle + [geometry["slope"], 1]])
        else:
            expected_line = np.array([halfway_middle, geometry["vanishing_point"]])
        if (any(q is None for q in halfway_points)
                or angle_difference(segment_angle(np.asarray(halfway_line)), segment_angle(expected_line)) > HALFWAY_MAX_ANGLE_ERROR):
            decision["reason"] = "Halfway line inconsistent with pitch geometry"
            return decision
        halfway_q = float(np.mean(halfway_points))
    # Unidentified candidates could be additional opponents. The selected goalkeeper is already included.
    possible_defenders = list(defender_coordinates)
    for player in players:
        if player["team"] == "Other" and (goalkeeper is None or tuple(player["foot"]) != tuple(goalkeeper)):
            q = pitch_coordinate(player["foot"], geometry)
            if q is not None:
                possible_defenders.append(q)
    possible_second = sorted(possible_defenders, key=lambda q: sign*q, reverse=True)[1 if goalkeeper is not None else 0]
    conservative_reference = max(sign*reference_q, sign*possible_second)
    for attacker in attackers:
        q = pitch_coordinate(attacker["foot"], geometry)
        status = "Uncertain"
        if q is not None:
            attacker_tolerance = projected_tolerance(attacker["foot"], geometry, image_shape[0])
            band = tolerance + attacker_tolerance if attacker_tolerance is not None else tolerance
            if halfway_q is not None and sign*(q-halfway_q) <= 0:
                status = "Onside"
            elif sign*q < sign*reference_q-band:
                status = "Onside"
            elif sign*q > conservative_reference+band and (halfway_q is not None or opponents_half_confirmed):
                status = "Potential Offside"
        decision["attackers"].append({"player": attacker, "status": status, "coordinate": q})
    statuses = [p["status"] for p in decision["attackers"]]
    if "Potential Offside" in statuses:
        decision["status"] = "Potential Offside"
        decision["reason"] = "At least one attacker is beyond the reference and tolerance"
    elif statuses and all(status == "Onside" for status in statuses):
        decision["status"] = "Onside"
        decision["reason"] = "All identified attackers are behind the reference or halfway line"
    else:
        decision["reason"] = "A player is near the reference, the half is unknown or an opponent is unresolved"
    return decision


def analyze_offside(image_bgr, attacking_team=None, direction=None, ball_point=None, goalkeeper_point=None,
                    goal_line=None, parallel_lines=None, halfway_line=None, opponents_half_confirmed=None):
    # All optional coordinates are original-image pixels; none are taken from annotations.
    manual_team, manual_direction = attacking_team, direction
    players = classify_teams(image_bgr, detect_players(image_bgr))
    resized, hsv, grass, pitch, scale = geometry_image(image_bgr)
    candidates = ball_candidates(hsv, grass, pitch, scale, players)
    ball = tuple(ball_point) if ball_point is not None else select_ball(candidates)
    segments, white = detect_pitch_lines(hsv, grass, pitch)
    automatic_goal = find_goal_frame(white, grass, pitch) if goal_line is None else None
    detected_goal = (np.asarray(goal_line, dtype=float) if goal_line is not None else
                     automatic_goal["ground_line"] * scale if automatic_goal is not None else None)
    if direction is None and detected_goal is not None:
        direction = "left" if detected_goal[:, 0].mean() < image_bgr.shape[1]/2 else "right"
    if parallel_lines is not None:
        geometry = manual_pitch_geometry(parallel_lines, image_bgr.shape)
        inliers = []
    else:
        ground_points = [np.asarray(player["foot"]) / scale for player in players]
        point, inliers = vanishing_point_from_lines(segments, resized.shape, ground_points,
                                                   detected_goal/scale if detected_goal is not None else None)
        geometry = {"vanishing_point": tuple(np.asarray(point)*scale), "slope": None,
                    "reference_y": image_bgr.shape[0]} if point is not None else None
    keeper_index = identify_goalkeeper(players, detected_goal) if goalkeeper_point is None else None
    goalkeeper = (tuple(goalkeeper_point) if goalkeeper_point is not None else
                  players[keeper_index]["foot"] if keeper_index is not None else None)
    if goalkeeper_point is not None and players:
        # If a manual keeper point lies inside a detected box, prevent double-counting that candidate.
        inside = [i for i, p in enumerate(players) if p["box"][0] <= goalkeeper[0] <= p["box"][2]
                  and p["box"][1] <= goalkeeper[1] <= p["box"][3]]
        if inside:
            keeper_index = min(inside, key=lambda i: np.linalg.norm(np.array(players[i]["foot"])-goalkeeper))
    if keeper_index is not None:
        players[keeper_index] = {**players[keeper_index], "team": "GK", "foot": goalkeeper}
    if attacking_team is None and ball is not None:
        # The player with the ball at his feet is playing it, so his team is attacking.
        outfield = [p for p in players if p["team"] in TEAM_NAMES[:2]]
        passer = find_passer(outfield, ball)
        if passer is not None:
            attacking_team = outfield[passer]["team"]
    if attacking_team is None and detected_goal is not None:
        attacking_team = infer_attacking_team(players, direction, geometry, ball, image_bgr.shape[1])
    half_assumption = detected_goal is not None if opponents_half_confirmed is None else opponents_half_confirmed
    decision = decide_offside(players, attacking_team, direction, ball, goalkeeper, geometry, image_bgr.shape,
                              halfway_line, half_assumption)
    return {**decision, "players": players, "ball": ball, "ball_candidates": candidates, "goal_line": detected_goal,
            "segments": [segment*scale for segment in segments], "inlier_lines": [segment*scale for segment in inliers],
            "geometry": geometry, "goalkeeper": goalkeeper, "attacking_team": attacking_team, "direction": direction,
            "opponents_half_assumed": bool(half_assumption and halfway_line is None), "halfway_line": halfway_line,
            "manual_inputs": [name for name, value in [("attacking team", manual_team), ("direction", manual_direction),
                               ("ball", ball_point), ("goalkeeper", goalkeeper_point),
                               ("goal mouth", goal_line), ("parallel lines", parallel_lines), ("halfway line", halfway_line),
                               ("opponents half", opponents_half_confirmed)] if value is not None]}


def draw_reference_line(image_rgb, point, geometry, color, thickness=3):
    if point is None or geometry is None:
        return
    if geometry["vanishing_point"] is None:
        slope = geometry["slope"]
    else:
        vx, vy = geometry["vanishing_point"]
        if abs(point[1]-vy) < 1e-6:
            return
        slope = (point[0]-vx)/(point[1]-vy)
    height, width = image_rgb.shape[:2]
    start = (round(point[0]-slope*point[1]), 0)
    end = (round(point[0]+slope*(height-1-point[1])), height-1)
    # Clip using a line that extends through the image from top to bottom.
    visible, first, second = cv2.clipLine((0, 0, width, height), start, end)
    if visible:
        cv2.line(image_rgb, first, second, color, thickness)


def draw_offside_result(image_rgb, result):
    canvas = image_rgb.copy()
    colors = {**TEAM_DISPLAY_COLORS, "GK": (50, 255, 100)}
    for player in result["players"]:
        x1, y1, x2, y2 = player["box"]
        color = colors[player["team"]]
        cv2.rectangle(canvas, (x1, y1), (x2-1, y2-1), color, 3)
        cv2.circle(canvas, tuple(map(round, player["foot"])), 5, color, -1)
    if result["goal_line"] is not None:
        first, second = np.asarray(result["goal_line"]).round().astype(int)
        cv2.line(canvas, tuple(first), tuple(second), (0, 255, 150), 4)
    if result["ball"] is not None:
        cv2.circle(canvas, tuple(map(round, result["ball"])), 11, (255, 255, 0), 3)
    if result["goalkeeper"] is not None:
        cv2.circle(canvas, tuple(map(round, result["goalkeeper"])), 9, (50, 255, 100), 3)
    draw_reference_line(canvas, result["reference"], result["geometry"], (255, 70, 255), 4)
    if result["halfway_line"] is not None:
        draw_reference_line(canvas, np.mean(result["halfway_line"], axis=0), result["geometry"], (255, 255, 255), 2)
    for attacker in result["attackers"]:
        if attacker["status"] == "Potential Offside":
            x1, y1, x2, y2 = attacker["player"]["box"]
            cv2.rectangle(canvas, (x1, y1), (x2-1, y2-1), (255, 0, 0), 5)
    return canvas
