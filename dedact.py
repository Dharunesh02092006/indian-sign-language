import cv2
import os
from datetime import datetime
import numpy as np
from pathlib import Path
from urllib.request import urlretrieve

# MediaPipe 0.10.35 removed ``mp.solutions``.  Use the supported Tasks API
# instead; the old code silently selected the skin-colour fallback, which is
# why a face was outlined as a hand in the screenshot.
HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)
HAND_MODEL_PATH = Path(__file__).with_name("models") / "hand_landmarker.task"


def create_hand_landmarker():
    """Create MediaPipe's landmark detector, downloading its small model once."""
    try:
        import mediapipe as mp
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision

        if not HAND_MODEL_PATH.exists():
            HAND_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
            print("Downloading MediaPipe hand detector model (first run only)...")
            urlretrieve(HAND_MODEL_URL, HAND_MODEL_PATH)

        options = vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(HAND_MODEL_PATH)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.7,
            min_hand_presence_confidence=0.7,
            min_tracking_confidence=0.7,
        )
        return mp, vision.HandLandmarker.create_from_options(options)
    except Exception as error:
        print(f"MediaPipe Hand Landmarker unavailable: {error}")
        return None, None


# Use contour detection only if the landmark model cannot be used (for
# example, an offline first launch).  It is not reliable enough on its own
# for sign-language hand detection.
try:
    mp, hand_landmarker = create_hand_landmarker()
    use_mediapipe = hand_landmarker is not None
except Exception:
    mp, hand_landmarker, use_mediapipe = None, None, False

face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

def detect_hands_basic(frame):
    """Offline fallback; exclude detected faces before contour filtering."""
    # Convert to HSV
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    
    # Define skin color range in HSV
    lower_skin = np.array([0, 25, 70])
    upper_skin = np.array([25, 180, 255])
    
    # Create mask
    mask = cv2.inRange(hsv, lower_skin, upper_skin)

    # A face is skin-coloured too.  Remove face pixels before finding hand
    # contours so it can never be counted as a hand by the fallback.
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_detector.detectMultiScale(gray, scaleFactor=1.1,
                                           minNeighbors=5, minSize=(60, 60))
    for fx, fy, fw, fh in faces:
        padding = int(max(fw, fh) * 0.12)
        x1, y1 = max(0, fx - padding), max(0, fy - padding)
        x2, y2 = min(mask.shape[1], fx + fw + padding), min(mask.shape[0], fy + fh + padding)
        mask[y1:y2, x1:x2] = 0
    
    # Apply morphological operations to clean up
    kernel = np.ones((4,4), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    
    # Find contours
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    valid_contours = []
    for contour in contours:
        area = cv2.contourArea(contour)
        
        # Filter by area - hands typically in this range
        if not (1000 < area < 25000):
            continue
            
        # Get contour properties
        x, y, w, h = cv2.boundingRect(contour)
        
        # Calculate aspect ratio
        aspect_ratio = float(w) / h
        
        # Calculate extent (contour area / bounding rectangle area)
        rect_area = w * h
        extent = float(area) / rect_area if rect_area > 0 else 0
        
        # Calculate solidity (contour area / convex hull area)
        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        solidity = float(area) / hull_area if hull_area > 0 else 0
        
        # Hand-specific characteristics:
        # - Hands have moderate aspect ratios (not too circular like faces)
        # - Hands have good solidity (not too jagged)
        # - Hands have reasonable extent (not too sparse)
        
        is_hand_like = (0.4 < aspect_ratio < 2.8 and      # Not too circular or elongated
                       0.25 < extent < 0.9 and            # Reasonable fill
                       0.65 < solidity < 1.0)             # Good solidity
        
        if is_hand_like:
            valid_contours.append(contour)
    
    # Draw contours and info
    for i, contour in enumerate(valid_contours):
        # Draw contour
        cv2.drawContours(frame, [contour], -1, (0, 255, 0), 2)
        
        # Draw bounding rectangle
        x, y, w, h = cv2.boundingRect(contour)
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
        
        # Draw center point
        center_x = x + w // 2
        center_y = y + h // 2
        cv2.circle(frame, (center_x, center_y), 5, (0, 0, 255), -1)
        
        # Add hand label
        cv2.putText(frame, f"Hand {i+1}", (x, y-10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    
    return len(valid_contours)

# Open Camera
cap = cv2.VideoCapture(0)

# Video writer
os.makedirs("video_save", exist_ok=True)
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
fps = 30
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
out = cv2.VideoWriter(f"video_save/{timestamp}.mp4", fourcc, fps, (w, h))
frame_timestamp_ms = 0

while True:

    success, frame = cap.read()

    if not success:
        break

    # Mirror effect
    frame = cv2.flip(frame, 1)

    total_hands = 0

    if use_mediapipe:
        # Landmark detection verifies the anatomy of a hand, so faces and
        # other skin-coloured regions are not reported as hands.
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        # Webcam streams often report 0 for CAP_PROP_POS_MSEC.  The Tasks
        # VIDEO mode requires strictly increasing timestamps, so maintain one.
        frame_timestamp_ms += int(1000 / fps)
        result = hand_landmarker.detect_for_video(mp_image, frame_timestamp_ms)

        total_hands = len(result.hand_landmarks)
        for index, landmarks in enumerate(result.hand_landmarks, start=1):
            points = np.array([(int(point.x * w), int(point.y * h)) for point in landmarks])
            cv2.polylines(frame, [points], True, (0, 255, 0), 2)
            x, y, box_w, box_h = cv2.boundingRect(points)
            cv2.rectangle(frame, (x, y), (x + box_w, y + box_h), (255, 0, 0), 2)
            cv2.putText(frame, f"Hand {index}", (x, max(25, y - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    else:
        # Use basic detection
        total_hands = detect_hands_basic(frame)

    # Show number of hands
    cv2.putText(
        frame,
        f"Hands : {total_hands}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0,255,0),
        2
    )

    # Show message
    if total_hands == 2:

        cv2.putText(
            frame,
            "Both Hands Detected",
            (20,80),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0,255,0),
            2
        )

    else:

        cv2.putText(
            frame,
            "Please Show Both Hands",
            (20,80),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0,0,255),
            2
        )


    cv2.imshow("Hand Detection", frame)

    out.write(frame)

    # Press q to exit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


out.release()
cap.release()
if hand_landmarker is not None:
    hand_landmarker.close()
cv2.destroyAllWindows()
print(f"Video saved: video_save/{timestamp}.mp4")
