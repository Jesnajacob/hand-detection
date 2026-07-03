import cv2
import mediapipe as mp
import time
from google.protobuf.json_format import MessageToDict

# ---------- Setup ----------
mpHands = mp.solutions.hands
mpDraw = mp.solutions.drawing_utils
mpStyles = mp.solutions.drawing_styles

hands = mpHands.Hands(
    static_image_mode=False,
    model_complexity=1,
    min_detection_confidence=0.75,
    min_tracking_confidence=0.75,
    max_num_hands=2)

# Landmark IDs for fingertips and their corresponding lower joints
TIP_IDS = [4, 8, 12, 16, 20]

def count_fingers(hand_landmarks, label):
    """Returns number of fingers up (0-5) for a given hand."""
    fingers = []
    lm = hand_landmarks.landmark

    # Thumb: compare x-coords (flips depending on Left/Right hand)
    if label == 'Right':
        fingers.append(1 if lm[TIP_IDS[0]].x < lm[TIP_IDS[0] - 1].x else 0)
    else:
        fingers.append(1 if lm[TIP_IDS[0]].x > lm[TIP_IDS[0] - 1].x else 0)

    # Other 4 fingers: compare y-coords (tip above pip joint = finger up)
    for tip_id in TIP_IDS[1:]:
        fingers.append(1 if lm[tip_id].y < lm[tip_id - 2].y else 0)

    return fingers, sum(fingers)

def recognize_gesture(fingers, total):
    """Simple rule-based gesture classifier from finger states."""
    thumb, index, middle, ring, pinky = fingers

    if total == 0:
        return "Fist"
    if total == 5:
        return "Open Palm"
    if index == 1 and middle == 1 and ring == 0 and pinky == 0 and thumb == 0:
        return "Peace"
    if thumb == 1 and index == 0 and middle == 0 and ring == 0 and pinky == 0:
        return "Thumbs Up"
    return f"{total} Fingers"

# ---------- Main Loop ----------
cap = cv2.VideoCapture(0)
prev_time = 0

while True:
    success, img = cap.read()
    if not success:
        break

    img = cv2.flip(img, 1)
    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(imgRGB)

    h, w, _ = img.shape

    if results.multi_hand_landmarks and results.multi_handedness:
        for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
            label = MessageToDict(handedness)['classification'][0]['label']

            # Draw skeleton
            mpDraw.draw_landmarks(
                img, hand_landmarks, mpHands.HAND_CONNECTIONS,
                mpStyles.get_default_hand_landmarks_style(),
                mpStyles.get_default_hand_connections_style())

            # Finger counting + gesture
            fingers, total = count_fingers(hand_landmarks, label)
            gesture = recognize_gesture(fingers, total)

            # Position label near the wrist
            wrist_x = int(hand_landmarks.landmark[0].x * w)
            wrist_y = int(hand_landmarks.landmark[0].y * h)

            cv2.putText(img, f'{label} Hand', (wrist_x - 20, wrist_y + 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(img, f'{gesture} ({total})', (wrist_x - 20, wrist_y + 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

    # FPS counter
    curr_time = time.time()
    fps = 1 / (curr_time - prev_time) if prev_time else 0
    prev_time = curr_time
    cv2.putText(img, f'FPS: {int(fps)}', (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)

    cv2.imshow('Advanced Hand Detection', img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()