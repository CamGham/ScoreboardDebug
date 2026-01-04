from ultralytics import YOLO
from pathlib import Path
import cv2
from collections import deque
import numpy as np

model = YOLO("/Users/camgham/Documents/repos/VideoToFrames/runs4/detect/train2/weights/best.pt")

# results = model("284e6811-frame_000027.jpg")
# for res in results:
#     res.show()  # Display the image with detections



frames_dir = Path("./frames_5")

#MISS
# image_paths = sorted(
#     p for p in frames_dir.iterdir()
#     if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
# )[30:80]

#MADE
# image_paths = sorted(
#     p for p in frames_dir.iterdir()
#     if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
# )[160:220]


frames_dir = Path("./frames_6")
#MISS
# image_paths = sorted(
#     p for p in frames_dir.iterdir()
#     if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
# )[40:90]

#miss
# image_paths = sorted(
#     p for p in frames_dir.iterdir()
#     if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
# )[200:300]

frames_dir = Path("./frames_7_full")

# Total retained frames: 830
# Index range: [0 .. 829]

# miss
image_paths = sorted(
    p for p in frames_dir.iterdir()
    if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
)[0:94]

# miss
# image_paths = sorted(
#     p for p in frames_dir.iterdir()
#     if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
# )[94:142]

# # miss - back rim
# image_paths = sorted(
#     p for p in frames_dir.iterdir()
#     if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
# )[142:202]

# # make
# image_paths = sorted(
#     p for p in frames_dir.iterdir()
#     if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
# )[202:282]

# # make
# image_paths = sorted(
#     p for p in frames_dir.iterdir()
#     if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
# )[282:327]

# # make - reverse layup bank
# image_paths = sorted(
#     p for p in frames_dir.iterdir()
#     if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
# )[327:399]

# # double make
# image_paths = sorted(
#     p for p in frames_dir.iterdir()
#     if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
# )[399:546]

# # miss - front rim (relative)
# image_paths = sorted(
#     p for p in frames_dir.iterdir()
#     if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
# )[546:628]

# # miss off backboard
# image_paths = sorted(
#     p for p in frames_dir.iterdir()
#     if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
# )[628:713]

# # miss
# image_paths = sorted(
#     p for p in frames_dir.iterdir()
#     if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
# )[713:778]

# # make
# image_paths = sorted(
#     p for p in frames_dir.iterdir()
#     if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
# )[778:830]


cv2.namedWindow("YOLO Preview", cv2.WINDOW_NORMAL)

# Rolling buffer of recent ball centers
BALL_BUFFER_SIZE = 30  # ~0.5s if 60 FPS
ball_history = deque(maxlen=BALL_BUFFER_SIZE)

segments = []
current_segment_pts = []
conf = 0.0

RMSE_BREAK = 10
SEGMENT_MIN_POINTS = 5
CONF_THRESH = 0.70

obs_near_rim = deque(maxlen=5)



# Shot state
shot_state = "IDLE"
shot_result = None

MIN_SAMPLES_FOR_FIT = 6   # 6–10 is a good range
MAX_RESIDUAL_ERROR = 6.0 # px, tune visually
MIN_GRAVITY = 0.001      # prevents flat/linear motion

class MotionSegment:
    def __init__(self, points, cause="FREE"):
        self.points = points
        self.fit = fit_motion_weighted(points)
        self.cause = cause  # FREE | RIM | BOARD


def get_detections(results, names):
    balls = []
    rims = []

    boxes = results[0].boxes
    if boxes is None:
        return balls, rims

    for box in boxes:
        cls_id = int(box.cls[0])
        label = names[cls_id]
        conf = float(box.conf[0])
        x1, y1, x2, y2 = box.xyxy[0].tolist()

        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2

        if label == "Basketball":
            balls.append((cx, cy, conf))
        elif label in {"Rim", "Hoop"}:
            rims.append((x1, y1, x2, y2, conf))

    return balls, rims

def clamp01(x):
    return max(0.0, min(1.0, x))

def fit_quality_score(fit, history, sigma=7.0, window=10):
    if len(history) < 5:
        return 0.0

    pts = list(history)[-window:]
    errors = []

    for t, x_obs, y_obs in pts:
        x_hat, y_hat = predict_xy(fit, t)
        errors.append(np.hypot(x_hat - x_obs, y_hat - y_obs))

    rmse = np.mean(errors)
    return np.exp(-rmse / sigma)


def fit_motion(points):
    if len(points) < 5:
        return None

    t = np.array([p[0] for p in points])
    x = np.array([p[1] for p in points])
    y = np.array([p[2] for p in points])

    # x(t) ≈ linear
    px = np.polyfit(t, x, 1)

    # y(t) ≈ quadratic
    py = np.polyfit(t, y, 2)

    return px, py

# explore detection confience as added weight layer
def fit_motion_weighted(points, decay=0.92):
    """
    decay < 1.0 means newer points matter more
    """
    if len(points) < 5:
        return None

    t = np.array([p[0] for p in points])
    x = np.array([p[1] for p in points])
    y = np.array([p[2] for p in points])

    # ---- Exponential weights ----
    ages = t.max() - t
    w = decay ** ages

    px = np.polyfit(t, x, 1, w=w)
    py = np.polyfit(t, y, 2, w=w)

    return px, py

def detect_fit_break(history, fit, rmse_thresh=14):
    if fit is None or len(history) < 8:
        return False

    pts = list(history)[-8:]
    errors = []

    for t, x, y, *_ in pts:
        xh, yh = predict_xy(fit, t)
        errors.append(np.hypot(xh - x, yh - y))

    return np.mean(errors) > rmse_thresh


def shot_confidence(
    fit,
    rim_top,
    rim_bottom,
    rim_x,
    rim_r,
    t_now,
    ball_history
):
    px, py = fit

    ts = np.linspace(t_now - 2, t_now + 5, 30)

    inside_frames = 0
    clearance_scores = []
    vy_scores = []

    for t in ts:
        x, y = predict_xy(fit, t)

        inside_y = rim_top < y < rim_bottom
        inside_x = abs(x - rim_x) < rim_r

        if inside_y and inside_x:
            inside_frames += 1

            # ---- Horizontal clearance ----
            dx = abs(x - rim_x)
            # clearance_scores.append(clamp01(1.0 - dx / rim_r))
            clearance_scores.append(clamp01(1.0 - (dx / (rim_r * 0.85))**2))

            # ---- Downward velocity ----
            vy = 2 * py[0] * t + py[1]
            # vy_scores.append(clamp01((vy - 0.5) / 6.0))
            vy_scores.append(clamp01((vy - 0.5) / 3.0))

    if inside_frames == 0:
        return 0.0, {}

    # ---- Aggregate metrics ----
    clearance = np.mean(clearance_scores)
    crossing = clamp01(inside_frames / 2.0)
    vy_score = np.mean(vy_scores)
    persistence = clamp01((inside_frames - 1) / 2.0)

    fit_score = fit_quality_score(fit, ball_history)
    if fit_score < 0.4:
        return 0.0, {}

    # confidence = (
    #     0.35 * clearance +
    #     0.25 * crossing +
    #     0.20 * vy_score +
    #     0.15 * fit_score +
    #     0.05 * persistence
    # )
    confidence = (
        0.45 * clearance +
        0.30 * crossing +
        0.20 * vy_score +
        0.05 * persistence
    )

    # metrics = {
    #     "clearance": clearance,
    #     "crossing": crossing,
    #     "vy": vy_score,
    #     "fit": fit_score,
    #     "persistence": persistence
    # }
    metrics = {
        "clearance": clearance,
        "crossing": crossing,
        "vy": vy_score,
        "persistence": persistence
    }

    return clamp01(confidence), metrics


def observed_confidence(obs, rim_geom):
    if len(obs) == 0:
        return 0.0

    rim_top, rim_bottom, _, _ = rim_geom

    xs = []
    ys = []

    for o in obs:
        xs.append(clamp01(1.0 - o["dx"]**2))
        ys.append(clamp01((o["y"] - rim_top) / (rim_bottom - rim_top)))

    x_score = np.mean(xs)
    y_score = clamp01(len(obs) / 2.0)

    return clamp01(0.7 * x_score + 0.3 * y_score)


def observation_strength(obs_near_rim):
    return clamp01(len(obs_near_rim) / 3.0)



def rim_geometry(rim_box):
    x1, y1, x2, y2, _ = rim_box
    rim_top = y1
    rim_bottom = y2
    rim_center_x = (x1 + x2) / 2
    rim_radius = (x2 - x1) / 2
    return rim_top, rim_bottom, rim_center_x, rim_radius

def predict_xy(fit, t):
    px, py = fit
    x = px[0] * t + px[1]
    y = py[0] * t**2 + py[1] * t + py[2]
    return x, y

def is_rim_hit(ball_pt, rim_geom, tol=8):
    _, x, y, *_ = ball_pt
    rim_top, rim_bottom, rim_x, rim_r = rim_geom

    near_y = abs(y - rim_top) < tol or abs(y - rim_bottom) < tol
    near_x = abs(x - rim_x) < rim_r * 1.1

    return near_y and near_x

def estimate_board_x(rim_geom, offset=25):
    _, _, rim_x, rim_r = rim_geom
    return rim_x + offset

def is_board_hit(ball_pt, board_x, tol=10):
    _, x, *_ = ball_pt
    return abs(x - board_x) < tol

def segment_scores(segment, rim_geom, t_now):
    return shot_confidence(
        segment.fit,
        *rim_geom,
        t_now,
        segment.points
    )

def collision_bonus(cause):
    if cause == "FREE":
        return 1.0
    if cause == "RIM":
        return 0.85   # rim-outs exist
    if cause == "BOARD":
        return 0.90   # banks are common
    return 1.0

def observation_strength(obs_near_rim):
    # 0 frames → 0.0
    # 3+ frames → 1.0
    return clamp01(len(obs_near_rim) / 3.0)

def collect_obs_near_rim(ball_pt, rim_geom, tol_y=6, tol_x=1.1):
    """
    Returns observation dict if ball is near rim vertically.
    """
    _, x, y = ball_pt
    rim_top, rim_bottom, rim_x, rim_r = rim_geom

    if rim_top - tol_y <= y <= rim_bottom + tol_y:
        return {
            "x": x,
            "y": y,
            "dx": abs(x - rim_x) / rim_r,
            "down": None  # filled later if needed
        }
    return None



cv2.namedWindow("YOLO Preview", cv2.WINDOW_NORMAL)

for frame_idx, image_path in enumerate(image_paths):
    print(f"Processing: {image_path.name}")

    results = model.predict(source=str(image_path))
    names = results[0].names

    balls, rims = get_detections(results, names)
    frame = results[0].plot(labels=False)

    # --------------------------------------------------
    # 1. Ball tracking
    # --------------------------------------------------
    if balls:
        cx, cy, det_conf = max(balls, key=lambda b: b[2])
        ball_pt = (frame_idx, cx, cy)
        ball_history.append(ball_pt)
        current_segment_pts.append(ball_pt)

        


        cv2.circle(frame, (int(cx), int(cy)), 5, (0, 255, 255), -1)
    

    # --------------------------------------------------
    # 2. Rim geometry (if present)
    # --------------------------------------------------
    rim_geom = None
    if rims:
        rim = max(rims, key=lambda r: r[4])
        rim_geom = rim_geometry(rim)

    # --------------------------------------------------
    # 3. Fit current segment ONLY
    # --------------------------------------------------
    fit = None
    if len(current_segment_pts) >= 5:
        fit = fit_motion_weighted(current_segment_pts)

    # --------------------------------------------------
    # 4. Detect collision → split segment
    # --------------------------------------------------
    if fit and detect_fit_break(ball_history, fit):
        cause = "FREE"

        if rim_geom:
            if is_rim_hit(ball_pt, rim_geom):
                cause = "RIM"
            elif is_board_hit(ball_pt, estimate_board_x(rim_geom)):
                cause = "BOARD"

            obs = collect_obs_near_rim(ball_pt, rim_geom)
            if obs:
                obs_near_rim.append(obs)


        # Close segment (exclude collision point)
        if len(current_segment_pts) > 1:
            segments.append(MotionSegment(current_segment_pts[:-1], cause))

        # Start new segment with collision point
        current_segment_pts = [ball_pt]
        obs_near_rim.clear()


        conf = 0.0  # do not score on collision frame

    # --------------------------------------------------
    # 5. Score active segment (FIT + OBS FUSION)
    # --------------------------------------------------
    if (
        fit
        and rim_geom
        and len(current_segment_pts) > SEGMENT_MIN_POINTS
        and shot_result is None
    ):
        t_now = frame_idx

        # --- Fit-based confidence ---
        fit_conf, fit_metrics = shot_confidence(
            fit,
            *rim_geom,
            t_now,
            current_segment_pts
        )

        # --- Observation-based confidence ---
        α = observation_strength(obs_near_rim)
        obs_conf = observed_confidence(obs_near_rim, rim_geom)

        # --- Fusion ---
        conf = clamp01(
            (1 - 0.7 * α) * fit_conf +
            (0.7 * α) * obs_conf
        )

        # --- Collision context ---
        if segments:
            conf *= collision_bonus(segments[-1].cause)

        if conf >= CONF_THRESH:
            shot_result = "MADE"


    # --------------------------------------------------
    # 6. Debug drawing
    # --------------------------------------------------
    if rim_geom:
        rim_top, rim_bottom, _, _ = rim_geom
        cv2.line(frame, (0, int(rim_top)), (frame.shape[1], int(rim_top)), (0, 255, 0), 1)
        cv2.line(frame, (0, int(rim_bottom)), (frame.shape[1], int(rim_bottom)), (0, 0, 255), 1)

    if fit:
        ts = np.linspace(current_segment_pts[0][0], frame_idx + 10, 40)
        arc = []
        for t in ts:
            x, y = predict_xy(fit, t)
            if 0 <= x < frame.shape[1] and 0 <= y < frame.shape[0]:
                arc.append((int(x), int(y)))
        for i in range(1, len(arc)):
            cv2.line(frame, arc[i - 1], arc[i], (255, 0, 255), 2)

    # --------------------------------------------------
    # 7. UI
    # --------------------------------------------------
    cv2.putText(frame, f"Segments: {len(segments)}", (20, 160),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 1)

    cv2.putText(frame, f"Conf: {conf:.2f}", (20, 120),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)

    if shot_result:
        cv2.putText(frame, shot_result, (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 3)

    cv2.imshow("YOLO Preview", frame)
    if cv2.waitKey(0) & 0xFF == ord("q"):
        break