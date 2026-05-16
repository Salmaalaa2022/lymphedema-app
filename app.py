from flask import Flask, request, jsonify, render_template
import cv2
import numpy as np
import base64
import math

app = Flask(__name__)

ARUCO_REAL_SIZE_CM = 5.0

# ─── Helpers ────────────────────────────────────────────────────────────────

def decode_image(b64):
    if "," in b64:
        b64 = b64.split(",")[1]
    data = base64.b64decode(b64)
    arr = np.frombuffer(data, np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def ramanujan(width_cm, depth_cm):
    a = width_cm / 2
    b = depth_cm / 2
    h = ((a - b) ** 2) / ((a + b) ** 2 + 1e-9)
    return math.pi * (a + b) * (1 + (3 * h) / (10 + math.sqrt(max(4 - 3 * h, 0))))


# ─── ArUco ──────────────────────────────────────────────────────────────────

def detect_aruco(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    for dict_id in [cv2.aruco.DICT_4X4_50, cv2.aruco.DICT_5X5_50,
                    cv2.aruco.DICT_6X6_50, cv2.aruco.DICT_4X4_100]:
        aruco_dict = cv2.aruco.getPredefinedDictionary(dict_id)
        params = cv2.aruco.DetectorParameters()
        detector = cv2.aruco.ArucoDetector(aruco_dict, params)
        corners, ids, _ = detector.detectMarkers(gray)
        if ids is not None and len(ids) > 0:
            c = corners[0][0]
            sides = [np.linalg.norm(c[(i+1)%4] - c[i]) for i in range(4)]
            avg_px = sum(sides) / 4
            ppc = avg_px / ARUCO_REAL_SIZE_CM
            return {"found": True, "pixels_per_cm": ppc,
                    "corners": c.tolist(), "center": c.mean(axis=0).tolist()}
    return {"found": False}


# ─── Pose (MediaPipe) ────────────────────────────────────────────────────────

def detect_pose(img):
    try:
        import mediapipe as mp
        mp_pose = mp.solutions.pose
        with mp_pose.Pose(static_image_mode=True, min_detection_confidence=0.4) as pose:
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            res = pose.process(rgb)
            if res.pose_landmarks:
                h, w = img.shape[:2]
                lm = res.pose_landmarks.landmark
                PL = mp_pose.PoseLandmark
                lw = lm[PL.LEFT_WRIST];  rw = lm[PL.RIGHT_WRIST]
                le = lm[PL.LEFT_ELBOW];  re = lm[PL.RIGHT_ELBOW]
                if lw.visibility >= rw.visibility:
                    wrist, elbow = lw, le
                else:
                    wrist, elbow = rw, re
                return {
                    "found": True,
                    "wrist": {"x": int(wrist.x*w), "y": int(wrist.y*h), "v": round(wrist.visibility,2)},
                    "elbow": {"x": int(elbow.x*w), "y": int(elbow.y*h), "v": round(elbow.visibility,2)},
                }
    except Exception as e:
        return {"found": False, "error": str(e)}
    return {"found": False}


# ─── Edge detection for arm width ───────────────────────────────────────────

def arm_edges_at_y(img, y, band=8):
    h, w = img.shape[:2]
    y = max(band, min(y, h - band - 1))
    strip = img[y-band:y+band, :]
    gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 20, 80)
    cols = np.where(edges.max(axis=0) > 0)[0]
    if len(cols) >= 2:
        return int(cols[0]), int(cols[-1])
    # fallback: thresholding
    _, th = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    cols = np.where(th.max(axis=0) > 0)[0]
    if len(cols) >= 2:
        return int(cols[0]), int(cols[-1])
    return None, None


# ─── Routes ─────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/auto_detect", methods=["POST"])
def auto_detect():
    """Run ArUco + MediaPipe and return landmark positions for canvas overlay."""
    d = request.json
    results = {}
    for side in ["front", "side"]:
        if side not in d:
            continue
        img = decode_image(d[side])
        h, w = img.shape[:2]
        aruco = detect_aruco(img)
        pose  = detect_pose(img)
        entry = {"aruco": aruco, "pose": pose, "image_size": {"w": w, "h": h}}

        # Auto-measure arm widths if everything found
        if aruco["found"] and pose["found"]:
            ppc = aruco["pixels_per_cm"]
            wy = pose["wrist"]["y"]
            ey = pose["elbow"]["y"]
            wl, wr = arm_edges_at_y(img, wy)
            el, er = arm_edges_at_y(img, ey)
            entry["auto_lines"] = {
                "aruco_y":     int(aruco["center"][1]),
                "aruco_x1":    int(aruco["corners"][0][0]),
                "aruco_x2":    int(aruco["corners"][1][0]),
                "wrist_y":     wy,
                "wrist_x1":    wl,
                "wrist_x2":    wr,
                "elbow_y":     ey,
                "elbow_x1":    el,
                "elbow_x2":    er,
                "length_x":    pose["wrist"]["x"],
                "length_y1":   ey,
                "length_y2":   wy,
            }
        results[side] = entry
    return jsonify(results)


@app.route("/calculate", methods=["POST"])
def calculate():
    """Accept manual line pixel coords + compute circumferences."""
    d = request.json
    out = {}

    def extract(side_data):
        ppc = side_data.get("pixels_per_cm")
        if not ppc:
            return {}
        r = {}
        for key in ["aruco_width", "wrist_width", "elbow_width", "arm_length"]:
            px = side_data.get(key + "_px")
            if px is not None:
                r[key + "_cm"] = round(px / ppc, 2)
        return r

    front = extract(d.get("front", {}))
    side  = extract(d.get("side",  {}))
    out["front"] = front
    out["side"]  = side

    # Circumferences
    ww = front.get("wrist_width_cm")
    wd = side.get("wrist_width_cm")
    ew = front.get("elbow_width_cm")
    ed = side.get("elbow_width_cm")

    if ww and wd:
        out["wrist_circumference_cm"]  = round(ramanujan(ww, wd), 1)
    if ew and ed:
        out["elbow_circumference_cm"]  = round(ramanujan(ew, ed), 1)

    arm_len = front.get("arm_length_cm") or side.get("arm_length_cm")
    if arm_len:
        out["arm_length_cm"] = round(arm_len, 1)

    return jsonify(out)


if __name__ == "__main__":
    print("=" * 50)
    print("  Arm Measurement System (ArUco + MediaPipe)")
    print("  http://127.0.0.1:5000")
    print("=" * 50)
    app.run(debug=True, port=5000)
