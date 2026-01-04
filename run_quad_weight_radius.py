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

#miss
# image_paths = sorted(
#     p for p in frames_dir.iterdir()
#     if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
# )[2170:2264]

#miss
# image_paths = sorted(
#     p for p in frames_dir.iterdir()
#     if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
# )[2372:2420]

#miss - back rim
# image_paths = sorted(
#     p for p in frames_dir.iterdir()
#     if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
# )[2880:2940]

#make
# image_paths = sorted(
#     p for p in frames_dir.iterdir()
#     if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
# )[3070:3150]

#make
# image_paths = sorted(
#     p for p in frames_dir.iterdir()
#     if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
# )[3272:3317]

# make - reverse layup bank
# image_paths = sorted(
#     p for p in frames_dir.iterdir()
#     if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
# )[3378:3450]

# double make
# image_paths = sorted(
#     p for p in frames_dir.iterdir()
#     if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
# )[3378:3525]

# miss - front rim (relative)
# image_paths = sorted(
#     p for p in frames_dir.iterdir()
#     if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
# )[3868:3950]

# miss off backboard
# image_paths = sorted(
#     p for p in frames_dir.iterdir()
#     if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
# )[4018:4103]

# miss
# image_paths = sorted(
#     p for p in frames_dir.iterdir()
#     if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
# )[5691:5756]

# make
image_paths = sorted(
    p for p in frames_dir.iterdir()
    if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
)[8284:8336]

cv2.namedWindow("YOLO Preview", cv2.WINDOW_NORMAL)

# Rolling buffer of recent ball centers
BALL_BUFFER_SIZE = 30  # ~0.5s if 60 FPS
ball_history = deque(maxlen=BALL_BUFFER_SIZE)
# Shot state
shot_state = "IDLE"
shot_result = None

MIN_SAMPLES_FOR_FIT = 6   # 6–10 is a good range
MAX_RESIDUAL_ERROR = 6.0 # px, tune visually
MIN_GRAVITY = 0.001      # prevents flat/linear motion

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

def clamp01(x):
    return max(0.0, min(1.0, x))

def fit_quality_score(fit, history, sigma=7.0, window=10):
    if len(history) < 5:
        return 0.0

    pts = list(history)[-window:]
    errors = []

    for t, x_obs, y_obs, r in pts:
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

def find_y_crossing_time(fit, y_target, t0, t1, steps=50):
    ts = np.linspace(t0, t1, steps)
    for t in ts:
        _, y = predict_xy(fit, t)
        if y > y_target:
            return t
    return None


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

        ball_r = smoothed_radius(ball_history)

        vertical_clearance = (rim_bottom - y) - ball_r # what about rim top
        horizontal_clearance = rim_r - abs(x - rim_x) - ball_r


        # inside_y = rim_top < y < rim_bottom
        # inside_x = abs(x - rim_x) < rim_r

        # if inside_y and inside_x:

        if vertical_clearance > 0 and horizontal_clearance > -ball_r * 0.3:
            inside_frames += 1

            # ---- Horizontal clearance ----
            dx = abs(x - rim_x)
            # clearance_scores.append(clamp01(1.0 - dx / rim_r))
            clearance_scores.append(
                clamp01(horizontal_clearance / (0.6 * rim_r))
            )

            # ---- Downward velocity ----
            vy = 2 * py[0] * t + py[1]
            vy_scores.append(clamp01((vy - 0.5) / 6.0))

    if inside_frames == 0:
        return 0.0, {}

    # ---- Aggregate metrics ----
    clearance = np.mean(clearance_scores)
    crossing = clamp01(inside_frames / 3.0)
    vy_score = np.mean(vy_scores)
    fit_score = fit_quality_score(fit, ball_history)
    persistence = clamp01(inside_frames / 4.0)

    confidence = (
        0.35 * clearance +
        0.25 * crossing +
        0.20 * vy_score +
        0.15 * fit_score +
        0.05 * persistence
    )

    metrics = {
        "clearance": clearance,
        "crossing": crossing,
        "vy": vy_score,
        "fit": fit_score,
        "persistence": persistence
    }

    return clamp01(confidence), metrics

def smoothed_radius(history, window=5):
    rs = [p[3] for p in list(history)[-window:]]
    return np.median(rs)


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

cv2.namedWindow("YOLO Preview", cv2.WINDOW_NORMAL)

for frame_idx, image_path in enumerate(image_paths):
    print(f"Processing: {image_path.name}")

    results = model.predict(source=str(image_path))
    names = results[0].names
    

    balls, rims = get_detections(results, names)
    frame = results[0].plot(labels=False)


    # ---- Track ball ----
    if balls:
        cx, cy, r, conf = max(balls, key=lambda b: b[3])
        ball_history.append((frame_idx, cx, cy, r))
        cv2.circle(frame, (int(cx), int(cy)), int(r), (0, 0, 255), 2)
        cv2.circle(frame, (int(cx), int(cy)), 3, (0, 0, 0), -1)


    # ---- Quadratic fit (authoritative) ----
    fit = fit_motion_weighted(list(ball_history))

    if rims and fit:
        rim = max(rims, key=lambda r: r[4])
        rim_top, rim_bottom, rim_cx, rim_r = rim_geometry(rim)

        t_now = ball_history[-1][0]

        # rim clearance
        t_cross = find_y_crossing_time(
            fit,
            rim_top,
            t_now - 1,
            t_now + 2
        )

        if t_cross:
            x_cross, y_cross = predict_xy(fit, t_cross)
            ball_r_dbg = smoothed_radius(ball_history)

            # Draw clearance lines
            cv2.line(
                frame,
                (int(x_cross - ball_r_dbg), int(y_cross)),
                (int(x_cross + ball_r_dbg), int(y_cross)),
                (0, 255, 255),
                2
            )

            cv2.line(
                frame,
                (int(rim_cx - rim_r), int(y_cross)),
                (int(rim_cx + rim_r), int(y_cross)),
                (255, 0, 0),
                2
            )
            if conf > 0:
                alpha = int(255 * conf)
                overlay = frame.copy()

                cv2.rectangle(
                    overlay,
                    (int(rim_cx - rim_r), int(rim_top)),
                    (int(rim_cx + rim_r), int(rim_bottom)),
                    (0, alpha, 0),
                    -1
                )

                cv2.addWeighted(overlay, 0.25, frame, 0.75, 0, frame)


        # shot confidence
        conf, metrics = shot_confidence(
            fit,
            rim_top,
            rim_bottom,
            rim_cx,
            rim_r,
            t_now,
            ball_history
        )

        if conf > 0.85:
            shot_result = "CLEAN MAKE"
        elif conf > 0.65:
            shot_result = "MAKE"
        elif conf > 0.45:
            shot_result = "UNCERTAIN"
        else:
            shot_result = "MISS"



    # ---- Draw rim lines (debug only) ----
    if rims:
        rim = max(rims, key=lambda r: r[4])
        rim_top, rim_bottom, _, _ = rim_geometry(rim)
        # cv2.line(frame, (0, int(rim_top)), (frame.shape[1], int(rim_top)), (0, 255, 0), 1)
        # cv2.line(frame, (0, int(rim_bottom)), (frame.shape[1], int(rim_bottom)), (0, 0, 255), 1)


        ball_r_dbg = smoothed_radius(ball_history)

        # Valid vertical band for ball center
        top_c = int(rim_top + ball_r_dbg)
        bot_c = int(rim_bottom - ball_r_dbg)

        cv2.line(frame, (0, top_c), (frame.shape[1], top_c), (255, 200, 0), 1)
        cv2.line(frame, (0, bot_c), (frame.shape[1], bot_c), (255, 200, 0), 1)

        cv2.putText(
            frame,
            "CENTER CLEARANCE BAND",
            (10, top_c - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 200, 0),
            1
        )


    # ---- Draw quadratic arc (debug) ----
    

    if fit:
        ts = np.linspace(
            ball_history[0][0],
            ball_history[-1][0] + 10,
            50
        )

        arc_points = []
        for t in ts:
            x, y = predict_xy(fit, t)
            if 0 <= x < frame.shape[1] and 0 <= y < frame.shape[0]:
                arc_points.append((int(x), int(y)))

        for i in range(1, len(arc_points)):
            cv2.line(frame, arc_points[i-1], arc_points[i], (255, 0, 255), 3)
    
    # -- Draw predicted positions ----
    if fit:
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


    # ---- UI ----
    cv2.putText(
        frame,
        f"State: {shot_state}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 255, 0),
        2
    )

    if shot_result:
        cv2.putText(
            frame,
            shot_result,
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.5,
            (0, 255, 0),
            3
        )

    cv2.putText(
        frame,
        f"Conf: {conf:.2f}",
        (20, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 255, 255),
        2
    )


    cv2.imshow("YOLO Preview", frame)

    key = cv2.waitKey(0) & 0xFF
    if key == ord('q'):
        break


cv2.destroyAllWindows()