
import cv2
import numpy as np
import os
import sys
import urllib.request
import time
from collections import deque, Counter

# ─────────────────────────────────────────────
#  MODEL DOWNLOAD TABLE
# ─────────────────────────────────────────────
MODELS = {
    "opencv_face_detector.pbtxt": [
        "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/opencv_face_detector.pbtxt",
        "https://raw.githubusercontent.com/spmallick/learnopencv/master/AgeGender/opencv_face_detector.pbtxt",
        "https://raw.githubusercontent.com/smahesh29/Gender-and-Age-Detection/master/opencv_face_detector.pbtxt",
    ],
    "opencv_face_detector_uint8.pb": [
        "https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_samples_face_detector_20180220_uint8/opencv_face_detector_uint8.pb",
        "https://github.com/spmallick/learnopencv/raw/master/AgeGender/opencv_face_detector_uint8.pb",
        "https://github.com/smahesh29/Gender-and-Age-Detection/raw/master/opencv_face_detector_uint8.pb",
    ],
    "gender_deploy.prototxt": [
        "https://raw.githubusercontent.com/GilLevi/AgeGenderDeepLearning/master/gender_net_definitions/deploy.prototxt",
        "https://raw.githubusercontent.com/smahesh29/Gender-and-Age-Detection/master/gender_deploy.prototxt",
        "https://raw.githubusercontent.com/spmallick/learnopencv/master/AgeGender/gender_deploy.prototxt",
    ],
    "gender_net.caffemodel": [
        "https://github.com/GilLevi/AgeGenderDeepLearning/raw/master/models/gender_net.caffemodel",
        "https://github.com/smahesh29/Gender-and-Age-Detection/raw/master/gender_net.caffemodel",
        "https://github.com/spmallick/learnopencv/raw/master/AgeGender/gender_net.caffemodel",
    ],
    "age_deploy.prototxt": [
        "https://raw.githubusercontent.com/GilLevi/AgeGenderDeepLearning/master/age_net_definitions/deploy.prototxt",
        "https://raw.githubusercontent.com/smahesh29/Gender-and-Age-Detection/master/age_deploy.prototxt",
        "https://raw.githubusercontent.com/spmallick/learnopencv/master/AgeGender/age_deploy.prototxt",
    ],
    "age_net.caffemodel": [
        "https://github.com/GilLevi/AgeGenderDeepLearning/raw/master/models/age_net.caffemodel",
        "https://github.com/smahesh29/Gender-and-Age-Detection/raw/master/age_net.caffemodel",
        "https://github.com/spmallick/learnopencv/raw/master/AgeGender/age_net.caffemodel",
    ],
}

# ─────────────────────────────────────────────
#  LABELS & CONSTANTS
# ─────────────────────────────────────────────
GENDER_LIST = ["Male", "Female"]
AGE_LIST    = ["0-2", "4-6", "8-12", "15-20", "25-32", "38-43", "48-53", "60-100"]
AGE_MID     = [1,      5,     10,     17,       28,      40,      50,      75]

FACE_CONF_THRESHOLD = 0.65
MODEL_MEAN_VALUES   = (78.4263377603, 87.7689143744, 114.895847746)

# Smoothing: how many frames to keep per face
HISTORY_SIZE = 20   # collect 20 frames
MIN_VOTES    = 12   # need 12/20 same gender to call it FINAL

COLOUR_MALE   = (30, 160, 255)   # blue
COLOUR_FEMALE = (180, 60, 200)   # purple
COLOUR_LOCK   = (0,  220,  60)   # green = confirmed
FONT = cv2.FONT_HERSHEY_SIMPLEX
FONTD = cv2.FONT_HERSHEY_DUPLEX

# ─────────────────────────────────────────────
#  FACE HISTORY STORE  (per bounding-box position)
# ─────────────────────────────────────────────
# Simple dict keyed by rounded face centre
_history = {}   # key -> {'g': deque, 'gc': deque, 'ap': deque}

def _face_key(x1, y1, x2, y2):
    """Snap face centre to 30-px grid so small jitter doesn't break tracking."""
    cx = ((x1+x2)//2) // 30
    cy = ((y1+y2)//2) // 30
    return (cx, cy)

def _clean_history(active_keys):
    """Remove stale entries not seen this frame."""
    dead = [k for k in _history if k not in active_keys]
    for k in dead:
        del _history[k]

# ─────────────────────────────────────────────
#  AUTO-DOWNLOAD WITH FALLBACK MIRRORS
# ─────────────────────────────────────────────
def _try_download(filename, urls, dest):
    for i, url in enumerate(urls):
        print(f"      mirror {i+1}/{len(urls)}: ...{url[-55:]}")
        try:
            def _progress(count, block, total):
                if total > 0:
                    pct = min(count * block / total * 100, 100)
                    bar = "=" * int(pct / 5) + "-" * (20 - int(pct / 5))
                    print(f"\r      [{bar}] {pct:5.1f}%", end="", flush=True)
            urllib.request.urlretrieve(url, dest, reporthook=_progress)
            size_kb = os.path.getsize(dest) // 1024
            if size_kb < 1:
                print(f"\r      WARNING: too small ({size_kb} KB), trying next")
                os.remove(dest)
                continue
            print(f"\r      OK  {size_kb} KB saved{' '*30}")
            return True
        except Exception as exc:
            print(f"\r      FAIL: {exc}{' '*30}")
            if os.path.isfile(dest):
                os.remove(dest)
    return False

def download_models(model_dir="."):
    missing = [f for f in MODELS if not os.path.isfile(os.path.join(model_dir, f))]
    if not missing:
        return True
    print(f"\n[DOWNLOAD] {len(missing)} file(s) needed — this happens only once.\n")
    for filename in missing:
        print(f"  --> {filename}")
        dest = os.path.join(model_dir, filename)
        if not _try_download(filename, MODELS[filename], dest):
            print(f"\nERROR: All mirrors failed for: {filename}")
            return False
        print()
    print("[DOWNLOAD] All models ready.\n")
    return True

# ─────────────────────────────────────────────
#  LOAD NETWORKS
# ─────────────────────────────────────────────
def load_networks(model_dir="."):
    def p(f): return os.path.join(model_dir, f)
    face_net   = cv2.dnn.readNet(p("opencv_face_detector_uint8.pb"), p("opencv_face_detector.pbtxt"))
    gender_net = cv2.dnn.readNet(p("gender_net.caffemodel"),         p("gender_deploy.prototxt"))
    age_net    = cv2.dnn.readNet(p("age_net.caffemodel"),            p("age_deploy.prototxt"))
    return face_net, gender_net, age_net

# ─────────────────────────────────────────────
#  FACE DETECTION
# ─────────────────────────────────────────────
def detect_faces(face_net, frame):
    h, w = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(frame, 1.0, (300, 300), [104, 117, 123], swapRB=False)
    face_net.setInput(blob)
    dets = face_net.forward()
    faces = []
    for i in range(dets.shape[2]):
        conf = dets[0, 0, i, 2]
        if conf > FACE_CONF_THRESHOLD:
            x1 = int(dets[0, 0, i, 3] * w); y1 = int(dets[0, 0, i, 4] * h)
            x2 = int(dets[0, 0, i, 5] * w); y2 = int(dets[0, 0, i, 6] * h)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w-1, x2), min(h-1, y2)
            if x2 > x1 and y2 > y1:
                faces.append((x1, y1, x2, y2, float(conf)))
    return faces

# ─────────────────────────────────────────────
#  PREPROCESSING  — CLAHE lighting fix
# ─────────────────────────────────────────────
def enhance_crop(crop):
    """Apply CLAHE on L-channel to fix dark/uneven lighting."""
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    l = clahe.apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)

# ─────────────────────────────────────────────
#  GENDER & AGE PREDICTION  (single frame)
# ─────────────────────────────────────────────
def predict_gender_age(gender_net, age_net, face_img):
    face_img = enhance_crop(face_img)   # lighting fix

    blob = cv2.dnn.blobFromImage(face_img, 1.0, (227, 227), MODEL_MEAN_VALUES, swapRB=False)

    # Gender
    gender_net.setInput(blob)
    gp     = gender_net.forward()[0]    # shape (2,)
    gi     = int(gp.argmax())
    gender = GENDER_LIST[gi]
    g_conf = float(gp[gi])

    # Age — softmax weighted average for accuracy
    age_net.setInput(blob)
    ap_raw = age_net.forward()[0]       # shape (8,)
    ap     = np.exp(ap_raw - ap_raw.max())
    ap    /= ap.sum()                   # proper softmax
    age_yr = float(np.dot(ap, AGE_MID)) # weighted average age in years
    a_conf = float(ap.max())

    return gender, g_conf, age_yr, a_conf, ap

# ─────────────────────────────────────────────
#  SMOOTHING  — majority vote over last N frames
# ─────────────────────────────────────────────
def smooth_prediction(key, gender, g_conf, age_yr, ap):
    """Push new prediction, return stable (gender, g_conf, age_yr, is_locked)."""
    if key not in _history:
        _history[key] = {
            'g':  deque(maxlen=HISTORY_SIZE),
            'gc': deque(maxlen=HISTORY_SIZE),
            'ap': deque(maxlen=HISTORY_SIZE),
        }
    h = _history[key]
    h['g'].append(gender)
    h['gc'].append(g_conf)
    h['ap'].append(ap)

    # Gender: majority vote
    cnt        = Counter(h['g'])
    best_g     = cnt.most_common(1)[0][0]
    votes      = cnt[best_g]
    # mean confidence only for winning gender
    mean_gc    = float(np.mean([c for g, c in zip(h['g'], h['gc']) if g == best_g]))

    # Age: average softmax probs → weighted age
    mean_ap    = np.mean(list(h['ap']), axis=0)
    stable_age = float(np.dot(mean_ap, AGE_MID))

    is_locked  = (votes >= MIN_VOTES)   # True = FINAL result confirmed
    return best_g, mean_gc, stable_age, is_locked

# ─────────────────────────────────────────────
#  LABEL  — Baby Boy / Girl / Man / Woman
# ─────────────────────────────────────────────
def get_person_label(gender, age_yr):
    if age_yr <= 2:
        label = "Baby Boy"  if gender == "Male" else "Baby Girl"
    elif age_yr <= 7:
        label = "Boy"       if gender == "Male" else "Girl"
    elif age_yr <= 17:
        label = "Boy"       if gender == "Male" else "Girl"
    else:
        label = "Man"       if gender == "Male" else "Woman"
    colour = COLOUR_MALE if gender == "Male" else COLOUR_FEMALE
    return label, colour

def age_stage(age_yr):
    if age_yr <= 1:  return "Infant"
    if age_yr <= 3:  return "Toddler"
    if age_yr <= 7:  return "Child"
    if age_yr <= 12: return "Pre-teen"
    if age_yr <= 17: return "Teenager"
    if age_yr <= 25: return "Young Adult"
    if age_yr <= 40: return "Adult"
    if age_yr <= 55: return "Middle-aged"
    return "Senior"

# ─────────────────────────────────────────────
#  DRAWING
# ─────────────────────────────────────────────
def draw_face_overlay(frame, face, gender, g_conf, age_yr, is_locked):
    x1, y1, x2, y2, face_conf = face
    label, colour = get_person_label(gender, age_yr)
    stage         = age_stage(age_yr)
    age_int       = int(round(age_yr))

    # Use green border when result is CONFIRMED
    box_colour = COLOUR_LOCK if is_locked else colour

    # Corner brackets
    ln = max(14, (x2 - x1) // 5)
    for (px, py, sx, sy) in [(x1,y1,1,1),(x2,y1,-1,1),(x1,y2,1,-1),(x2,y2,-1,-1)]:
        cv2.line(frame, (px,py), (px+sx*ln, py),    (0,0,0),    5)
        cv2.line(frame, (px,py), (px,py+sy*ln),     (0,0,0),    5)
        cv2.line(frame, (px,py), (px+sx*ln, py),    box_colour, 3)
        cv2.line(frame, (px,py), (px,py+sy*ln),     box_colour, 3)
    cv2.rectangle(frame, (x1,y1), (x2,y2), box_colour, 1)

    # ── Build label lines ──
    status = "FINAL" if is_locked else "reading..."
    line1  = f"  {label}  [{status}]"
    line2  = f"  Age: ~{age_int} yrs ({stage})"
    line3  = f"  Gender conf: {g_conf*100:.0f}%"

    sc1, sc2, sc3 = 0.65, 0.52, 0.42
    (w1,h1),_ = cv2.getTextSize(line1, FONTD, sc1, 1)
    (w2,h2),_ = cv2.getTextSize(line2, FONT,  sc2, 1)
    (w3,h3),_ = cv2.getTextSize(line3, FONT,  sc3, 1)

    bar_w = max(w1, w2, w3) + 20
    bar_h = h1 + h2 + h3 + 28

    # Position bar above face if room, else below
    if y1 > bar_h + 6:
        by1, by2 = y1 - bar_h - 6, y1 - 2
    else:
        by1, by2 = y2 + 2, y2 + bar_h + 6

    # Dark background
    ov = frame.copy()
    cv2.rectangle(ov, (x1, by1), (x1+bar_w, by2), (15, 15, 15), cv2.FILLED)
    cv2.addWeighted(ov, 0.80, frame, 0.20, 0, frame)
    cv2.rectangle(frame, (x1, by1), (x1+bar_w, by2), box_colour, 1)

    # Draw text lines
    yc = by1 + h1 + 6
    cv2.putText(frame, line1, (x1, yc), FONTD, sc1, (0,0,0),     3, cv2.LINE_AA)
    cv2.putText(frame, line1, (x1, yc), FONTD, sc1, colour,       1, cv2.LINE_AA)
    yc += h2 + 8
    cv2.putText(frame, line2, (x1, yc), FONT, sc2, (0,0,0),      2, cv2.LINE_AA)
    cv2.putText(frame, line2, (x1, yc), FONT, sc2, (220,220,220), 1, cv2.LINE_AA)
    yc += h3 + 6
    status_col = COLOUR_LOCK if is_locked else (160,160,160)
    cv2.putText(frame, line3, (x1, yc), FONT, sc3, (0,0,0),      2, cv2.LINE_AA)
    cv2.putText(frame, line3, (x1, yc), FONT, sc3, status_col,    1, cv2.LINE_AA)

    # ── Big centred label INSIDE face box ──
    bsc = 0.85
    (bw, bh), _ = cv2.getTextSize(label, FONTD, bsc, 2)
    bx = x1 + (x2 - x1 - bw) // 2
    by = y2 - 10
    cv2.putText(frame, label, (bx, by), FONTD, bsc, (0,0,0),     4, cv2.LINE_AA)
    cv2.putText(frame, label, (bx, by), FONTD, bsc, box_colour,   2, cv2.LINE_AA)


def draw_hud(frame, fps, face_count, total_saved):
    lines = [
        f"FPS   : {fps:.1f}",
        f"Faces : {face_count}",
        f"Saved : {total_saved}",
        "q=quit  s=save",
    ]
    for i, line in enumerate(lines):
        y = 22 + i * 22
        cv2.putText(frame, line, (10, y), FONT, 0.52, (0,0,0),      3, cv2.LINE_AA)
        cv2.putText(frame, line, (10, y), FONT, 0.52, (180,255,180), 1, cv2.LINE_AA)

# ─────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────
def main():
    print("=" * 52)
    print("   FACE  *  GENDER  *  AGE  DETECTION")
    print("   HIGH ACCURACY — Majority Vote + CLAHE")
    print("=" * 52)

    model_dir = os.path.dirname(os.path.abspath(__file__))

    if not download_models(model_dir):
        print("\nERROR: Could not download all model files.")
        print("  - Check your internet connection.")
        print("  - Or manually place the 6 model files next to main.py.")
        sys.exit(1)

    print("Loading networks...")
    try:
        face_net, gender_net, age_net = load_networks(model_dir)
    except Exception as e:
        print(f"ERROR loading networks: {e}")
        sys.exit(1)
    print("Networks loaded OK.\n")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Cannot open webcam (index 0).")
        print("  Try changing VideoCapture(0) to VideoCapture(1).")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT,  720)
    print("Webcam open. Press 'q' to quit, 's' to save screenshot.\n")

    prev_time   = time.time()
    fps         = 0.0
    total_saved = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("WARNING: Cannot read webcam frame.")
            break

        now       = time.time()
        fps       = 0.9 * fps + 0.1 / max(now - prev_time, 1e-6)
        prev_time = now

        faces = detect_faces(face_net, frame)

        active_keys = set()
        for face in faces:
            x1, y1, x2, y2, _ = face

            # Padded crop
            px = int((x2 - x1) * 0.15)
            py = int((y2 - y1) * 0.15)
            crop = frame[
                max(0, y1-py): min(frame.shape[0]-1, y2+py),
                max(0, x1-px): min(frame.shape[1]-1, x2+px)
            ]
            if crop.size == 0:
                continue

            # Raw prediction
            gender, g_conf, age_yr, a_conf, ap = predict_gender_age(gender_net, age_net, crop)

            # Smooth over history
            key = _face_key(x1, y1, x2, y2)
            active_keys.add(key)
            s_gender, s_gconf, s_age, is_locked = smooth_prediction(key, gender, g_conf, age_yr, ap)

            draw_face_overlay(frame, face, s_gender, s_gconf, s_age, is_locked)

        _clean_history(active_keys)
        draw_hud(frame, fps, len(faces), total_saved)
        cv2.imshow("Face * Gender * Age  [q=quit | s=save]", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("Quitting...")
            break
        elif key == ord('s'):
            total_saved += 1
            fname = os.path.join(model_dir, f"screenshot_{total_saved:03d}.png")
            cv2.imwrite(fname, frame)
            print(f"Screenshot saved: {fname}")

    cap.release()
    cv2.destroyAllWindows()
    print(f"\nDone. Total screenshots saved: {total_saved}")


if __name__ == "__main__":
    main()