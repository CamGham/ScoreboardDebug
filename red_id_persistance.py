from ultralytics import YOLO
from pathlib import Path
import cv2
from collections import deque
import numpy as np

model = YOLO("/Users/camgham/Documents/repos/VideoToFrames/runs4/detect/train2/weights/best.pt")

# results = model("284e6811-frame_000027.jpg")
# for res in results:
#     res.show()  # Display the image with detections

frames_dir = Path("./frames_8_full")
image_paths = sorted(
    p for p in frames_dir.iterdir()
    if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
)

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
# image_paths = sorted(
#     p for p in frames_dir.iterdir()
#     if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
# )[8284:8336]
# cv2.namedWindow("YOLO Preview", cv2.WINDOW_NORMAL)


# ---- Classes ----
class PlayerIdentity:
    _next_id = 1

    def __init__(self, bbox, color_sig, frame_idx, frame_shape, grid_size=32):
        self.id = PlayerIdentity._next_id
        PlayerIdentity._next_id += 1

        self.bbox = bbox
        self.color_sig = color_sig
        self.last_seen = frame_idx
        self.velocity = np.array([0.0, 0.0])

        # Frame info
        h, w = frame_shape[:2]
        self.frame_shape = (w, h)

        # Side info
        self.update_side()

        # Heatmap memory
        self.grid_size = grid_size
        self.heatmap = np.zeros((grid_size, grid_size), dtype=np.float32)
        self.update_heatmap()

    def center(self):
        x1, y1, x2, y2 = self.bbox
        return np.array([(x1 + x2) / 2, (y1 + y2) / 2])

    def update_side(self):
        cx, cy = self.center()
        w, h = self.frame_shape
        self.side_x = "left" if cx < w / 2 else "right"
        self.side_y = "top" if cy < h / 2 else "bottom"

    def update_heatmap(self, decay=0.95):
        """Update heatmap with current position"""
        self.heatmap *= decay  # decay old memory
        cx, cy = self.center()
        gx = int((cx / self.frame_shape[0]) * self.grid_size)
        gy = int((cy / self.frame_shape[1]) * self.grid_size)
        gx = np.clip(gx, 0, self.grid_size - 1)
        gy = np.clip(gy, 0, self.grid_size - 1)
        self.heatmap[gy, gx] += 1.0  # reinforce current position



class PlayerIdentityManager:
    def __init__(self):
        self.players = []

    def update(self, detections, frame, frame_idx):
        assignments = []

        for bbox, conf in detections:
            sig = extract_color_signature(frame, bbox)

            best_player = None
            best_score = 0.0

            for player in self.players:
                score = match_score(bbox, sig, player, frame_idx)
                if score > best_score:
                    best_score = score
                    best_player = player

            if best_score > 0.45 and best_player is not None:
                # Update existing player
                new_center = np.array([(bbox[0] + bbox[2]) / 2,
                                       (bbox[1] + bbox[3]) / 2])
                old_center = best_player.center()
                best_player.velocity = new_center - old_center
                best_player.bbox = bbox
                best_player.color_sig = sig
                best_player.last_seen = frame_idx
                best_player.update_side()
                best_player.update_heatmap()
                assignments.append(best_player)
            else:
                # Create new identity
                new_player = PlayerIdentity(bbox, sig, frame_idx, frame.shape)
                self.players.append(new_player)
                assignments.append(new_player)

        return assignments





# -------------------------
# Utility
# -------------------------

def clamp01(x):
    return max(0.0, min(1.0, x))

def extract_color_signature(frame, bbox, bins=8):
    x1, y1, x2, y2 = map(int, bbox)
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return None

    h, w, _ = crop.shape
    upper = crop[: int(h * 0.6), :]
    lower = crop[int(h * 0.6):, :]

    def hist(img):
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        h_hist = cv2.calcHist([hsv], [0], None, [bins], [0, 180])
        s_hist = cv2.calcHist([hsv], [1], None, [bins], [0, 256])
        hist = np.concatenate([h_hist, s_hist]).flatten()
        return hist / (np.linalg.norm(hist) + 1e-6)

    return {
        "upper": hist(upper),
        "lower": hist(lower)
    }

def color_similarity(sig1, sig2):
    if sig1 is None or sig2 is None:
        return 0.0

    upper_sim = np.dot(sig1["upper"], sig2["upper"])
    lower_sim = np.dot(sig1["lower"], sig2["lower"])
    return 0.6 * upper_sim + 0.4 * lower_sim


def bbox_distance(b1, b2):
    c1 = np.array([(b1[0] + b1[2]) / 2, (b1[1] + b1[3]) / 2])
    c2 = np.array([(b2[0] + b2[2]) / 2, (b2[1] + b2[3]) / 2])
    return np.linalg.norm(c1 - c2)

def match_score(detection_bbox, sig, player, frame_idx):
    # Distance
    dist = bbox_distance(detection_bbox, player.bbox)
    dist_score = max(0.0, 1.0 - dist / 300)

    # Color similarity
    color_sim = color_similarity(sig, player.color_sig)

    # Side consistency bonus
    cx, cy = (detection_bbox[0] + detection_bbox[2]) / 2, (detection_bbox[1] + detection_bbox[3]) / 2
    side_bonus = 0.0
    if cx < player.frame_shape[0]/2 and player.side_x == "left":
        side_bonus += 0.1
    elif cx >= player.frame_shape[0]/2 and player.side_x == "right":
        side_bonus += 0.1

    if cy < player.frame_shape[1]/2 and player.side_y == "top":
        side_bonus += 0.1
    elif cy >= player.frame_shape[1]/2 and player.side_y == "bottom":
        side_bonus += 0.1

    # Heatmap memory score
    gx = int((cx / player.frame_shape[0]) * player.grid_size)
    gy = int((cy / player.frame_shape[1]) * player.grid_size)
    gx = np.clip(gx, 0, player.grid_size - 1)
    gy = np.clip(gy, 0, player.grid_size - 1)
    heat_score = player.heatmap[gy, gx]  # higher if player was recently here
    heat_score = min(heat_score, 1.0)  # cap

    # Absence penalty (optional, can be soft now)
    dt = frame_idx - player.last_seen
    # absence_penalty = np.exp(-dt / 60)  # slower decay than before

    # Combine
    score = 0.5 * color_sim + 0.25 * dist_score + 0.1 * side_bonus + 0.15 * heat_score
    # score *= absence_penalty
    return score



# -------------------------
# Detection
# -------------------------

def get_detections(results, names):
    players = []
    boxes = results[0].boxes
    if boxes is None:
        return players

    for box in boxes:
        cls_id = int(box.cls[0])
        label = names[cls_id]
        conf = float(box.conf[0])
        x1, y1, x2, y2 = box.xyxy[0].tolist()

        if label == "Player":
            players.append(((x1, y1, x2, y2), conf))

    return players




# =========================
# Main loop
# =========================
identity_manager = PlayerIdentityManager()

# for frame_idx, image_path in enumerate(image_paths):
#     results = model.predict(source=str(image_path), verbose=False)
#     names = results[0].names
#     detections = get_detections(results, names)

#     frame = cv2.imread(str(image_path))
#     assigned_players = identity_manager.update(detections, frame, frame_idx)

#     # Draw
#     for player in assigned_players:
#         x1, y1, x2, y2 = map(int, player.bbox)
#         cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
#         cv2.putText(
#             frame,
#             f"ID {player.id}",
#             (x1, y1 - 10),
#             cv2.FONT_HERSHEY_SIMPLEX,
#             0.6,
#             (0, 255, 0),
#             2
#         )

#     cv2.imshow("YOLO Preview", frame)
#     if cv2.waitKey(0) & 0xFF == ord('q'):
#         break

# cv2.destroyAllWindows()

identity_manager = PlayerIdentityManager()
frame_idx = 0
num_frames = len(image_paths)

while 0 <= frame_idx < num_frames:
    image_path = image_paths[frame_idx]

    # Load YOLO detections for this frame
    results = model.predict(source=str(image_path), verbose=False)
    names = results[0].names
    detections = get_detections(results, names)

    # Read frame (BGR)
    frame = cv2.imread(str(image_path))

    # Update identities
    assigned_players = identity_manager.update(detections, frame, frame_idx)

    # Draw detections + IDs
    for player in assigned_players:
        x1, y1, x2, y2 = map(int, player.bbox)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 0), 2)
        cv2.putText(
            frame,
            f"ID {player.id}",
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.6,
            (0, 0, 0),
            4
        )

    cv2.imshow("YOLO Preview", frame)

    # Wait for key
    key = cv2.waitKey(0) & 0xFF

    if key == ord('q'):
        break
    elif key == ord('d') or key == 83:  # right arrow / 'd' for next
        frame_idx += 1
    elif key == ord('a') or key == 81:  # left arrow / 'a' for prev
        frame_idx -= 1
    else:
        # Any other key: just advance
        frame_idx += 1

cv2.destroyAllWindows()
