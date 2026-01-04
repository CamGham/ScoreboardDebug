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
# frames_dir = Path("./frames_5")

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

image_paths = sorted(
    p for p in frames_dir.iterdir()
    if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
)[200:300]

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


def valid_rim_crossing(fit, rim_top, rim_bottom, rim_x, rim_r, t_now):
    px, py = fit

    ts = np.linspace(t_now - 3, t_now + 6, 40)

    prev_y = None
    prev_inside = False

    for t in ts:
        x, y = predict_xy(fit, t)

        inside_y = rim_top < y < rim_bottom
        inside_x = abs(x - rim_x) < rim_r * 0.8
       
        # downward motion only
        dy_dt = 2 * py[0] * t + py[1]
        moving_down = dy_dt > 0

        if prev_inside and inside_y and inside_x and moving_down:
            return True

        prev_inside = inside_y and inside_x
        prev_y = y

    return False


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
        cx, cy, conf = max(balls, key=lambda b: b[2])
        ball_history.append((frame_idx, cx, cy))
        cv2.circle(frame, (int(cx), int(cy)), 5, (0, 255, 255), -1)

    # ---- Quadratic fit (authoritative) ----
    fit = fit_motion(list(ball_history))

    if rims and fit and shot_result is None:
        rim = max(rims, key=lambda r: r[4])
        rim_top, rim_bottom, rim_cx, rim_r = rim_geometry(rim)

        t_now = ball_history[-1][0]

        if valid_rim_crossing(
            fit,
            rim_top,
            rim_bottom,
            rim_cx,
            rim_r,
            t_now
        ):
            shot_state = "MADE"
            shot_result = "MADE"

    # ---- Draw rim lines (debug only) ----
    if rims:
        rim = max(rims, key=lambda r: r[4])
        rim_top, rim_bottom, _, _ = rim_geometry(rim)
        cv2.line(frame, (0, int(rim_top)), (frame.shape[1], int(rim_top)), (0, 255, 0), 1)
        cv2.line(frame, (0, int(rim_bottom)), (frame.shape[1], int(rim_bottom)), (0, 0, 255), 1)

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