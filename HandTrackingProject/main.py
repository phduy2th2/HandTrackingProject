import cv2
import numpy as np
import time
import random
import math
from cvzone.HandTrackingModule import HandDetector
import mediapipe as mp

cap = cv2.VideoCapture(0)
cap.set(3, 1280)
cap.set(4, 720)

detector = HandDetector(detectionCon=0.8, maxHands=2)

from mediapipe.python.solutions import face_mesh as mp_face_mesh
face_mesh = mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True, min_detection_confidence=0.5)

LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]

is_connected = False
current_effect = 0
hue_val = 0
last_touch_time = 0
stable_start_time = time.time()
prev_centroid = (0, 0)
flash_frames = 0
effect_types = ["rainbow", "blur", "pixel", "invert", "white_glass"]

def get_ear(landmarks, eye_indices, w, h):
    pts = [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in eye_indices]
    v1 = math.dist(pts[1], pts[5])
    v2 = math.dist(pts[2], pts[4])
    h_dist = math.dist(pts[0], pts[3])
    return (v1 + v2) / (2.0 * h_dist)

def apply_effect(img, effect_name, hue):
    eff_img = img.copy()
    if effect_name == "blur":
        eff_img = cv2.GaussianBlur(img, (51, 51), 0)
    elif effect_name == "pixel":
        h_img, w_img = img.shape[:2]
        small = cv2.resize(img, (w_img // 20, h_img // 20), interpolation=cv2.INTER_LINEAR)
        eff_img = cv2.resize(small, (w_img, h_img), interpolation=cv2.INTER_NEAREST)
    elif effect_name == "invert":
        eff_img = cv2.bitwise_not(img)
    elif effect_name == "white_glass":
        white = np.full_like(img, (255, 255, 255))
        eff_img = cv2.addWeighted(img, 0.4, white, 0.6, 0)
    elif effect_name == "rainbow":
        hsv = np.uint8([[[hue, 255, 255]]])
        bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0][0]
        color_layer = np.full_like(img, bgr, dtype=np.uint8)
        eff_img = cv2.addWeighted(img, 0.5, color_layer, 0.5, 0)
    return eff_img

while True:
    success, img = cap.read()
    if not success: break
    img = cv2.flip(img, 1)
    h, w, _ = img.shape

    rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb_img)
    
    if results.multi_face_landmarks:
        mesh_points = results.multi_face_landmarks[0].landmark
        left_ear = get_ear(mesh_points, LEFT_EYE, w, h)
        right_ear = get_ear(mesh_points, RIGHT_EYE, w, h)
        if (left_ear + right_ear) / 2.0 < 0.2:
            is_connected = False

    hands, img = detector.findHands(img, draw=False)

    if flash_frames > 0:
        cv2.rectangle(img, (0, 0), (w, h), (255, 255, 255), -1)
        flash_frames -= 1
    else:
        if len(hands) == 2:
            h1, h2 = hands[0], hands[1]
            lm1, lm2 = h1["lmList"], h2["lmList"]
            
            tips = [4, 8, 12, 16, 20]
            pts1 = [lm1[i][:2] for i in tips]
            pts2 = [lm2[i][:2] for i in tips]
            
            for p1, p2 in zip(pts1, reversed(pts2)):
                if math.dist(p1, p2) < 40 and time.time() - last_touch_time > 1.0:
                    is_connected = True
                    current_effect = random.randint(0, len(effect_types) - 1)
                    last_touch_time = time.time()
                    stable_start_time = time.time()
                    break

            if is_connected:
                poly_points = np.array(pts1 + pts2, dtype=np.int32)
                
                cx = int(np.mean(poly_points[:, 0]))
                cy = int(np.mean(poly_points[:, 1]))
                
                if math.dist((cx, cy), prev_centroid) > 20:
                    stable_start_time = time.time()
                prev_centroid = (cx, cy)
                
                hold_duration = time.time() - stable_start_time
                if hold_duration >= 3.0:
                    flash_frames = 15
                    is_connected = False
                    continue

                hue_val = (hue_val + 5) % 180
                eff_name = effect_types[current_effect]
                
                mask = np.zeros((h, w), dtype=np.uint8)
                cv2.fillPoly(mask, [poly_points], 255)
                
                effect_img = apply_effect(img, eff_name, hue_val)
                img_bg = cv2.bitwise_and(img, img, mask=cv2.bitwise_not(mask))
                img_fg = cv2.bitwise_and(effect_img, effect_img, mask=mask)
                img = cv2.add(img_bg, img_fg)
                
                cv2.polylines(img, [poly_points], True, (0, 255, 255), 2)
                for pt in pts1 + pts2:
                    cv2.circle(img, pt, 6, (0, 0, 255), cv2.FILLED)
                
                cv2.putText(img, f"GIU YEN: {int(hold_duration)}/3s", (cx - 50, cy), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)

    cv2.imshow("Advanced Gesture AI", img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()