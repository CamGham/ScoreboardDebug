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
image_paths = sorted(
    p for p in frames_dir.iterdir()
    if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
)[160:220]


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
# miss
# image_paths = sorted(
#     p for p in frames_dir.iterdir()
#     if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
# )[0:94]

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

# # make into front rim miss
# image_paths = sorted(
#     p for p in frames_dir.iterdir()
#     if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
# )[399:546]

# # miss - front rim (relative)
# image_paths = sorted(
#     p for p in frames_dir.iterdir()
#     if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
# )[560:628]

# # miss off backboard
# image_paths = sorted(
#     p for p in frames_dir.iterdir()
#     if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
# )[642:713]

# make
# image_paths = sorted(
#     p for p in frames_dir.iterdir()
#     if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
# )[713:778]



BALL_BUFFER_SIZE = 30
ball_history = deque(maxlen=BALL_BUFFER_SIZE)

segments = []

shot_state = "IDLE"
shot_result = None
conf = 0.0

conf_history = []
predicted_crossing_time = None

# -------------------------
# Utility
# -------------------------

def clamp01(x):
    return max(0.0, min(1.0, x))


def smoothed_radius(history, window=5):
    if len(history) == 0:
        return 0
    rs = [p[3] for p in list(history)[-window:]]
    return np.median(rs)


def predict_xy(fit, t):
    px, py = fit
    x = px[0] * t + px[1]
    y = py[0] * t**2 + py[1] * t + py[2]
    return x, y

def segment(history):
    segments.append(ball_history.copy())
    history.clear()
    predicted_crossing_time = None
    conf_history.clear()
    conf = 0.0
# -------------------------
# Detection
# -------------------------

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
            r = 0.5 * (x2 - x1)
            balls.append((cx, cy, r, conf))
        elif label in {"Rim", "Hoop"}:
            rims.append((x1, y1, x2, y2, conf))

    return balls, rims


def rim_geometry(rim_box):
    x1, y1, x2, y2, _ = rim_box

    rim_cx = (x1 + x2) / 2
    rim_cy = (y1 + y2) / 2

    a = (x2 - x1) / 2   # horizontal radius
    b = (y2 - y1) / 2   # vertical radius 

    return rim_cx, rim_cy, a, b


def ellipse_ball_clearance(x, y, ball_r, rim_geom):
    rim_cx, rim_cy, a, b = rim_geom

    dx = x - rim_cx
    dy = y - rim_cy

    # shrink ellipse by ball radius (edge-to-edge test)
    # a_eff = max(1.0, a - ball_r)
    # b_eff = max(1.0, b - ball_r)

    ellipse_norm = (dx*dx)/(a*a) + (dy*dy)/(b*b)

    # > 0 : ball fits
    # = 0 : grazing
    # < 0 : collision / impossible
    return 1.0 - ellipse_norm

# Fit Break (rim hit detection)
def detect_fit_break(history, fit, rmse_thresh=14):
    if fit is None or len(history) < 8:
        return False

    pts = list(history)[-8:]
    errors = []

    for t, x, y, *_ in pts:
        xh, yh = predict_xy(fit, t)
        errors.append(np.hypot(xh - x, yh - y))

    return np.mean(errors) > rmse_thresh

# -------------------------
# Motion fit
# -------------------------

def fit_motion_weighted(points, decay=0.92):
    if len(points) < 5:
        return None

    t = np.array([p[0] for p in points])
    x = np.array([p[1] for p in points])
    y = np.array([p[2] for p in points])

    ages = t.max() - t
    w = decay ** ages

    px = np.polyfit(t, x, 1, w=w)
    py = np.polyfit(t, y, 2, w=w)

    return px, py


def fit_quality_score(fit, history, sigma=7.0, window=10):
    if len(history) < 5:
        return 0.0

    pts = list(history)[-window:]
    errors = []

    for t, x_obs, y_obs, _ in pts:
        x_hat, y_hat = predict_xy(fit, t)
        errors.append(np.hypot(x_hat - x_obs, y_hat - y_obs))

    rmse = np.mean(errors)
    return np.exp(-rmse / sigma)


# -------------------------
# Confidence
# -------------------------

def shot_confidence(
    fit,
    rim_geom,
    t_now,
    ball_history
):
    px, py = fit
    ts = np.linspace(t_now - 2, t_now + 5, 30)

    inside_frames = 0
    clearance_scores = []
    vy_scores = []

    ball_r = smoothed_radius(ball_history)

    for t in ts:
        x, y = predict_xy(fit, t)

        clearance = ellipse_ball_clearance(x, y, ball_r, rim_geom)
        print(clearance)
        vy = 2 * py[0] * t + py[1]

        # physically valid make conditions
        if vy > 0 and clearance > -0.15:
            inside_frames += 1

            # normalized clearance (physically meaningful)
            clearance_scores.append(
                clamp01(clearance / 0.25)
            )

            vy_scores.append(clamp01((vy - 0.5) / 6.0))

    if inside_frames == 0:
        return 0.0, {}

    clearance_score = np.mean(clearance_scores)
    crossing = clamp01(inside_frames / 3.0)
    vy_score = np.mean(vy_scores)
    fit_score = fit_quality_score(fit, ball_history)
    persistence = clamp01(inside_frames / 4.0)

    confidence = (
        0.40 * clearance_score +
        0.25 * crossing +
        0.15 * vy_score +
        0.15 * fit_score +
        0.05 * persistence
    )

    return clamp01(confidence), {
        "clearance": clearance_score,
        "crossing": crossing,
        "vy": vy_score,
        "fit": fit_score,
        "persistence": persistence
    }



# -------------------------
# Debug helper
# -------------------------

def find_y_crossing_time(fit, y_target, t0, t1, steps=60):
    ts = np.linspace(t0, t1, steps)
    for t in ts:
        _, y = predict_xy(fit, t)
        if y > y_target:
            return t
    return None


# =========================
# Main loop
# =========================
global_rims = []
for frame_idx, image_path in enumerate(image_paths):
    results = model.predict(source=str(image_path))
    names = results[0].names
    balls, rims = get_detections(results, names)
    frame = results[0].plot(labels=False)
    if len(rims) > 0 and len(global_rims) == 0:
        global_rims = rims

    # ---- Track ball ----
    if balls:
        cx, cy, r, _ = max(balls, key=lambda b: b[3])
        ball_history.append((frame_idx, cx, cy, r))

        # Detected radius
        cv2.circle(frame, (int(cx), int(cy)), int(r), (0, 0, 255), 2)
        cv2.circle(frame, (int(cx), int(cy)), 3, (0, 0, 0), -1)

    fit = fit_motion_weighted(list(ball_history))

    if global_rims and fit and len(ball_history) > 5:
        rim = max(global_rims, key=lambda r: r[4])
        rim_geom = rim_geometry(rim)
        rim_cx, rim_cy, a, b = rim_geom


        



        t_now = ball_history[-1][0]
        conf, metrics = shot_confidence(
            fit,
            rim_geom,
            t_now,
            ball_history
        )

        # track confidence history
        if conf > 0.0:
            conf_history.append(conf)



        ball_r_dbg = smoothed_radius(ball_history)


        # ---- Predicted disks ----
        ts = np.linspace(t_now - 1, t_now + 2, 12)
        for t in ts:
            x, y = predict_xy(fit, t)
            if 0 <= x < frame.shape[1] and 0 <= y < frame.shape[0]:
                cv2.circle(
                    frame,
                    (int(x), int(y)),
                    int(ball_r_dbg),
                    (200, 200, 255),
                    1
                )

        tsl = np.linspace(
            ball_history[0][0],
            ball_history[-1][0] + 10,
            50
        )

        arc_points = []
        for t in tsl:
            x, y = predict_xy(fit, t)
            if 0 <= x < frame.shape[1] and 0 <= y < frame.shape[0]:
                arc_points.append((int(x), int(y)))

        for i in range(1, len(arc_points)):
            cv2.line(frame, arc_points[i-1], arc_points[i], (255, 0, 255), 3)

        # ---- Rim crossing slice ----
        t_cross = find_y_crossing_time(fit, rim[3], t_now - 1, t_now + 2)
        dy_dt = 2 * fit[1][0] * t + fit[1][1]
        moving_down = dy_dt > 0
        if not predicted_crossing_time and t_cross and moving_down: # predict crossing time based on first trajectory
            cv2.putText(frame, f"Crossing at: {t_cross}", (20, 140),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
            predicted_crossing_time = t_cross
        if predicted_crossing_time and predicted_crossing_time <= t_now: # stop conf based on first trajectory cross. 
            cv2.putText(frame, f"STOP CONF", (20, 160),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)

            # at this time we can predict the shot result
            # or if the dy has inversed, presume the ball hit the rim and track new segment
            y_now = ball_history[-1][2]
            if detect_fit_break(ball_history, fit) and y_now < rim[1]:
                cv2.putText(frame, f"TRACK NEW SEGMENT", (20, 180),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
                segment(ball_history)
            



        # ---- Confidence tint rim ----
        overlay = frame.copy()
        # rim
        cv2.ellipse(
            frame,
            (int(rim_cx), int(rim_cy)),
            (int(a), int(b)),
            0, 0, 360,
            (0, int(255 * conf), 0),
            2
        )
        cv2.addWeighted(overlay, 0.25, frame, 0.75, 0, frame)

    # ---- UI ----
    cv2.putText(frame, f"Conf: {conf:.2f}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    
    mean_avg_conf = np.mean(conf_history) if conf_history else 0.0
    cv2.putText(frame, f"Avg Conf: {mean_avg_conf:.2f}", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    
    if len(ball_history) > 5:
        cv2.putText(frame, f"Current time: {t_now}", (20, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)

    cv2.imshow("YOLO Preview", frame)

    if cv2.waitKey(0) & 0xFF == ord('q'):
        break

cv2.destroyAllWindows()