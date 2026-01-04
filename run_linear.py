from ultralytics import YOLO
from pathlib import Path
import cv2
from collections import deque
import numpy as np

model = YOLO("/Users/camgham/Documents/repos/VideoToFrames/runs4/detect/train2/weights/best.pt")

# results = model("284e6811-frame_000027.jpg")
# for res in results:
#     res.show()  # Display the image with detections


# generic_model = YOLO("yolov8n.pt")
    # Path to frames folder
frames_dir = Path("./frames_5")

image_paths = sorted(
    p for p in frames_dir.iterdir()
    if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
)[30:80]

#MADE
# image_paths = sorted(
#     p for p in frames_dir.iterdir()
#     if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
# )[160:220]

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
            balls.append((cx, cy, conf))
        elif label in {"Rim", "Hoop"}:
            rims.append((x1, y1, x2, y2, conf))

    return balls, rims

def fit_quadratic_y(samples):
    """
    samples: list of (t, x, y)
    returns dict with a, b, c, residual or None
    """
    if len(samples) < MIN_SAMPLES_FOR_FIT:
        return None

    t = np.array([s[0] for s in samples], dtype=np.float32)
    y = np.array([s[2] for s in samples], dtype=np.float32)

    try:
        a, b, c = np.polyfit(t, y, 2)
        y_pred = a * t**2 + b * t + c
        residual = np.mean(np.abs(y - y_pred))

        if residual > MAX_RESIDUAL_ERROR:
            return None
        if a < MIN_GRAVITY:
            return None

        return {
            "a": a,
            "b": b,
            "c": c,
            "residual": residual
        }
    except Exception:
        return None

def predict_y(fit, t):
    return fit["a"] * t**2 + fit["b"] * t + fit["c"]

def quadratic_intersections_y(fit, y_line):
    """
    Returns sorted real roots where trajectory crosses y_line
    """
    a, b, c = fit["a"], fit["b"], fit["c"] - y_line
    roots = np.roots([a, b, c])

    real_roots = [r.real for r in roots if np.isreal(r)]
    return sorted(real_roots)

def valid_rim_crossing(fit, rim_top, rim_bottom, t_now):
    top_roots = quadratic_intersections_y(fit, rim_top)
    bottom_roots = quadratic_intersections_y(fit, rim_bottom)

    if not top_roots or not bottom_roots:
        return False

    # pick roots near current time
    top_t = min(top_roots, key=lambda t: abs(t - t_now))
    bottom_t = min(bottom_roots, key=lambda t: abs(t - t_now))

    # must cross top first, then bottom
    if bottom_t <= top_t:
        return False

    # must be descending
    if fit["b"] + 2 * fit["a"] * top_t <= 0:
        return False

    return True

def rim_geometry(rim_box):
    x1, y1, x2, y2, _ = rim_box
    rim_top = y1
    rim_bottom = y2
    rim_center_x = (x1 + x2) / 2
    rim_radius = (x2 - x1) / 2
    return rim_top, rim_bottom, rim_center_x, rim_radius

def crossed_down(prev_y, curr_y, line_y):
    return prev_y < line_y and curr_y >= line_y

def update_shot_state(ball_history, rim_geom):
    global shot_state, shot_result

    if len(ball_history) < 3:
        return

    (t1, x1, y1), (t2, x2, y2) = ball_history[-2], ball_history[-1]
    vy = y2 - y1  # +ve = downward (image space)

    rim_top, rim_bottom, rim_cx, rim_r = rim_geom

    # ---- State machine ----
    if shot_state == "IDLE":
        if vy < -2 and y2 < rim_top:
            shot_state = "RISING"

    elif shot_state == "RISING":
        if vy > 1:
            shot_state = "DESCENDING"

    elif shot_state == "DESCENDING":
        if crossed_down(y1, y2, rim_top):
            if abs(x2 - rim_cx) < rim_r * 0.8:
                shot_state = "CROSSED_TOP"

    elif shot_state == "CROSSED_TOP":
        if crossed_down(y1, y2, rim_bottom):
            shot_state = "MADE"
            shot_result = "MADE"

    elif shot_state == "MADE":
        pass

cv2.namedWindow("YOLO Preview", cv2.WINDOW_NORMAL)

for frame_idx, image_path in enumerate(image_paths):
    print(f"Processing: {image_path.name}")

    results = model(str(image_path))
    names = results[0].names

    balls, rims = get_detections(results, names)

    frame = results[0].plot()

    # ---- Track ball ----
    if balls:
        # take highest confidence ball
        cx, cy, conf = max(balls, key=lambda b: b[2])
        ball_history.append((frame_idx, cx, cy))

        cv2.circle(frame, (int(cx), int(cy)), 5, (0, 255, 255), -1)

    # ---- Rim logic ----
    if rims and ball_history:
        rim = max(rims, key=lambda r: r[4])
        rim_geom = rim_geometry(rim)
        update_shot_state(ball_history, rim_geom)

        rim_top, rim_bottom, _, _ = rim_geom
        cv2.line(frame, (0, int(rim_top)), (frame.shape[1], int(rim_top)), (0, 255, 0), 1)
        cv2.line(frame, (0, int(rim_bottom)), (frame.shape[1], int(rim_bottom)), (0, 0, 255), 1)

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

    cv2.imshow("YOLO Preview", frame)

    key = cv2.waitKey(0) & 0xFF
    if key == ord('q'):
        break

cv2.destroyAllWindows()