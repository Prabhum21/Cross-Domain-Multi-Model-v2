from flask import Flask, render_template, Response, jsonify, request, url_for
import cv2
import mediapipe as mp
import pyautogui
import numpy as np
import time
import metrics_store
import settings_store


# Import core scripts
from core_scripts import face_mesh as cm_face_mesh
from core_scripts import body_posture as cm_body_posture
from core_scripts import hand_tracking as cm_hand_tracking
from core_scripts import iris_tracking as cm_iris_tracking
from core_scripts import object_detection as cm_object_detection
from core_scripts import background_removal as cm_background_removal
from core_scripts import multi_model as cm_multi_model

app = Flask(__name__)

# Global variables
fitness_counter = 0
fitness_position = None
selected_exercise = "squat"

prev_x, prev_y = 0, 0
blink_time = 0
blink_counter = 0

action_time = 0
prev_hand_x, prev_hand_y = 0, 0

alpha = 0.3
prev_mouse_x, prev_mouse_y = 0, 0
click_time = 0
drag_active = False

gesture_text = "Waiting for gesture..."
latest_emotion = "Neutral"

screen_width, screen_height = pyautogui.size()

# ======================== Interactive Showcases Generators ========================

def detect_fitness():
    global fitness_counter, fitness_position, selected_exercise
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
    base_options = python.BaseOptions(model_asset_path='models/pose_landmarker.task')
    options = vision.PoseLandmarkerOptions(base_options=base_options)
    detector = vision.PoseLandmarker.create_from_options(options)
    cap = cv2.VideoCapture(0)
    frame_count = 0
    start_time_fps = time.time()
    
    while cap.isOpened():
        success, frame = cap.read()
        if not success: break

        frame = cv2.flip(frame, 1)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        
        t1 = time.time()
        results = detector.detect(mp_image)
        t2 = time.time()
        
        frame_count += 1
        elapsed = time.time() - start_time_fps
        metrics_store.data["inference_time_ms"] = (t2 - t1) * 1000
        metrics_store.data["fps"] = frame_count / elapsed if elapsed > 0 else 0

        h, w, _ = frame.shape
        if results.pose_landmarks:
            landmarks = results.pose_landmarks[0]
            for lm in landmarks:
                cv2.circle(frame, (int(lm.x*w), int(lm.y*h)), 4, (0,255,0), -1)
                
            if selected_exercise == "squat":
                knee_angle = np.abs(landmarks[24].y - landmarks[26].y)
                if knee_angle < 0.1 and fitness_position != "down": fitness_position = "down"
                elif knee_angle > 0.2 and fitness_position == "down": 
                    fitness_counter += 1; fitness_position = "up"
            elif selected_exercise == "pushup":
                elbow_angle = np.abs(landmarks[12].y - landmarks[14].y)
                if elbow_angle < 0.1 and fitness_position != "down": fitness_position = "down"
                elif elbow_angle > 0.2 and fitness_position == "down": 
                    fitness_counter += 1; fitness_position = "up"
            elif selected_exercise == "jumping_jack":
                hand_distance = np.abs(landmarks[16].x - landmarks[15].x)
                if hand_distance > 0.4 and fitness_position != "up": fitness_position = "up"
                elif hand_distance < 0.2 and fitness_position == "up": 
                    fitness_counter += 1; fitness_position = "down"

        cv2.putText(frame, f"Exercise: {selected_exercise.capitalize()}", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(frame, f"Reps: {fitness_counter}", (30, 90), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
        _, buffer = cv2.imencode('.jpg', frame)
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
    cap.release()

def detect_gaze():
    global prev_x, prev_y, blink_time, blink_counter
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
    base_options = python.BaseOptions(model_asset_path='models/face_landmarker.task')
    options = vision.FaceLandmarkerOptions(base_options=base_options, num_faces=1)
    detector = vision.FaceLandmarker.create_from_options(options)
    cap = cv2.VideoCapture(0)
    frame_count = 0
    start_time_fps = time.time()
    
    while cap.isOpened():
        success, frame = cap.read()
        if not success: break
        frame = cv2.flip(frame, 1)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        
        t1 = time.time()
        results = detector.detect(mp_image)
        t2 = time.time()
        
        frame_count += 1
        elapsed = time.time() - start_time_fps
        metrics_store.data["inference_time_ms"] = (t2 - t1) * 1000
        metrics_store.data["fps"] = frame_count / elapsed if elapsed > 0 else 0

        if results.face_landmarks:
            landmarks = results.face_landmarks[0]
            left_eye = landmarks[159]
            right_eye = landmarks[386]
            eye_center_x = (left_eye.x + right_eye.x) / 2
            eye_center_y = (left_eye.y + right_eye.y) / 2

            movement_x, movement_y = eye_center_x - prev_x, eye_center_y - prev_y
            prev_x, prev_y = eye_center_x, eye_center_y

            if movement_x > 0.02: pyautogui.hotkey("ctrl", "tab")
            elif movement_x < -0.02: pyautogui.hotkey("ctrl", "shift", "tab")
            if movement_y < -0.02: pyautogui.scroll(2)
            elif movement_y > 0.02: pyautogui.scroll(-2)

            eye_distance = abs(left_eye.y - right_eye.y)
            if eye_distance < 0.01 and time.time() - blink_time > 1:
                pyautogui.click()
                blink_counter += 1
                blink_time = time.time()
        _, buffer = cv2.imencode('.jpg', frame)
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
    cap.release()

def perform_action(gesture):
    global action_time
    if time.time() - action_time > 1:
        if gesture == "swipe_right": pyautogui.hotkey('alt', 'tab')
        elif gesture == "swipe_left": pyautogui.hotkey('alt', 'shift', 'tab')
        elif gesture == "swipe_up": pyautogui.press('volumeup')
        elif gesture == "swipe_down": pyautogui.press('volumedown')
        elif gesture == "thumbs_up": pyautogui.press('playpause')
        elif gesture == "thumbs_down": pyautogui.press('volumemute')
        elif gesture == "open_hand": pyautogui.screenshot("gesture_screenshot.png")
        elif gesture == "pinch": pyautogui.hotkey('f11')
        action_time = time.time()

def detect_gestures():
    global prev_hand_x, prev_hand_y
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
    base_options = python.BaseOptions(model_asset_path='models/hand_landmarker.task')
    options = vision.HandLandmarkerOptions(base_options=base_options, num_hands=1)
    detector = vision.HandLandmarker.create_from_options(options)
    cap = cv2.VideoCapture(0)
    frame_count = 0
    start_time_fps = time.time()
    
    while cap.isOpened():
        success, frame = cap.read()
        if not success: break
        frame = cv2.flip(frame, 1)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        
        t1 = time.time()
        results = detector.detect(mp_image)
        t2 = time.time()
        
        frame_count += 1
        elapsed = time.time() - start_time_fps
        metrics_store.data["inference_time_ms"] = (t2 - t1) * 1000
        metrics_store.data["fps"] = frame_count / elapsed if elapsed > 0 else 0
        
        h, w, _ = frame.shape
        if results.hand_landmarks:
            landmarks = results.hand_landmarks[0]
            for lm in landmarks: cv2.circle(frame, (int(lm.x*w), int(lm.y*h)), 4, (0,255,0), -1)
            
            index_finger = landmarks[8]
            thumb_tip = landmarks[4]
            palm_base = landmarks[0]

            current_x, current_y = index_finger.x, index_finger.y
            movement_x, movement_y = current_x - prev_hand_x, current_y - prev_hand_y
            prev_hand_x, prev_hand_y = current_x, current_y

            if movement_x > 0.1: perform_action("swipe_right")
            elif movement_x < -0.1: perform_action("swipe_left")
            if movement_y < -0.1: perform_action("swipe_up")
            elif movement_y > 0.1: perform_action("swipe_down")

            if thumb_tip.y < palm_base.y - 0.1: perform_action("thumbs_up")
            elif thumb_tip.y > palm_base.y + 0.1: perform_action("thumbs_down")

            spread_fingers = sum(1 for i in range(5, 20) if landmarks[i].y < palm_base.y)
            if spread_fingers >= 4: perform_action("open_hand")
            if abs(index_finger.x - thumb_tip.x) < 0.03 and abs(index_finger.y - thumb_tip.y) < 0.03:
                perform_action("pinch")
        _, buffer = cv2.imencode('.jpg', frame)
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
    cap.release()

def virtual_mouse():
    global prev_mouse_x, prev_mouse_y, click_time, drag_active
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
    base_options = python.BaseOptions(model_asset_path='models/hand_landmarker.task')
    options = vision.HandLandmarkerOptions(base_options=base_options, num_hands=1)
    detector = vision.HandLandmarker.create_from_options(options)
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FPS, 30)
    frame_count = 0
    start_time_fps = time.time()
    
    while cap.isOpened():
        success, frame = cap.read()
        if not success: break
        frame = cv2.flip(frame, 1)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        
        t1 = time.time()
        results = detector.detect(mp_image)
        t2 = time.time()
        
        frame_count += 1
        elapsed = time.time() - start_time_fps
        metrics_store.data["inference_time_ms"] = (t2 - t1) * 1000
        metrics_store.data["fps"] = frame_count / elapsed if elapsed > 0 else 0

        h, w, _ = frame.shape
        if results.hand_landmarks:
            landmarks = results.hand_landmarks[0]
            for lm in landmarks: cv2.circle(frame, (int(lm.x*w), int(lm.y*h)), 4, (255,0,0), -1)
            
            index_finger = landmarks[8]
            thumb_tip = landmarks[4]

            x, y = int(index_finger.x * screen_width), int(index_finger.y * screen_height)
            prev_mouse_x = int(alpha * x + (1 - alpha) * prev_mouse_x)
            prev_mouse_y = int(alpha * y + (1 - alpha) * prev_mouse_y)

            pyautogui.moveTo(prev_mouse_x, prev_mouse_y, duration=0.03)

            if abs(index_finger.x - thumb_tip.x) < 0.03 and abs(index_finger.y - thumb_tip.y) < 0.03:
                if time.time() - click_time > 0.2:
                    pyautogui.click()
                    click_time = time.time()
            
            if abs(index_finger.x - thumb_tip.x) < 0.02:
                if not drag_active: pyautogui.mouseDown(); drag_active = True
            else:
                if drag_active: pyautogui.mouseUp(); drag_active = False
        _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
    cap.release()

def get_gesture_name(landmarks_list):
    if len(landmarks_list) == 1:
        landmarks = landmarks_list[0]
        thumb_tip, index_tip, middle_tip, ring_tip, pinky_tip, wrist = landmarks[4], landmarks[8], landmarks[12], landmarks[16], landmarks[20], landmarks[0]
        dist_thumb_index = np.linalg.norm(np.array([thumb_tip.x, thumb_tip.y]) - np.array([index_tip.x, index_tip.y]))
        dist_pinky_wrist = np.linalg.norm(np.array([pinky_tip.x, pinky_tip.y]) - np.array([wrist.x, wrist.y]))

        if dist_thumb_index < 0.05: return "Fist ✊"
        elif dist_pinky_wrist > 0.25: return "Open Hand 🖐"
        elif thumb_tip.y < index_tip.y and thumb_tip.y < middle_tip.y: return "Thumbs Up 👍"
        elif index_tip.y < middle_tip.y < ring_tip.y and pinky_tip.y > ring_tip.y: return "Victory ✌"
        elif index_tip.y < middle_tip.y and thumb_tip.y > index_tip.y: return "Pointing ☝"
        elif abs(thumb_tip.x - index_tip.x) < 0.02 and abs(thumb_tip.y - index_tip.y) < 0.02: return "OK Sign 👌"
        elif index_tip.y < middle_tip.y and pinky_tip.y < ring_tip.y: return "Rock Sign 🤘"
    elif len(landmarks_list) == 2:
        left_palm, right_palm, left_index_tip, right_index_tip = landmarks_list[0][0], landmarks_list[1][0], landmarks_list[0][8], landmarks_list[1][8]
        dist_hands = np.linalg.norm(np.array([left_palm.x, left_palm.y]) - np.array([right_palm.x, right_palm.y]))
        dist_fingers = np.linalg.norm(np.array([left_index_tip.x, left_index_tip.y]) - np.array([right_index_tip.x, right_index_tip.y]))

        if dist_fingers < 0.05: return "Heart Sign ❤️"
        elif dist_hands < 0.15: return "Clap 👏"
        elif left_palm.y < right_palm.y and right_palm.y < left_palm.y: return "Cross Hands ❌"
        elif left_index_tip.y < left_palm.y and right_index_tip.y < right_palm.y: return "Stop ✋✋"
    return "Unknown"

def detect_sign_language():
    global gesture_text
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
    base_options = python.BaseOptions(model_asset_path='models/hand_landmarker.task')
    options = vision.HandLandmarkerOptions(base_options=base_options, num_hands=2)
    detector = vision.HandLandmarker.create_from_options(options)
    cap = cv2.VideoCapture(0)
    frame_count = 0
    start_time_fps = time.time()
    
    while cap.isOpened():
        success, frame = cap.read()
        if not success: break
        frame = cv2.flip(frame, 1)
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
        
        t1 = time.time()
        results = detector.detect(mp_image)
        t2 = time.time()
        
        frame_count += 1
        elapsed = time.time() - start_time_fps
        metrics_store.data["inference_time_ms"] = (t2 - t1) * 1000
        metrics_store.data["fps"] = frame_count / elapsed if elapsed > 0 else 0
        
        h, w, _ = frame.shape
        if results.hand_landmarks:
            gesture_text = get_gesture_name(results.hand_landmarks)
            for hl in results.hand_landmarks:
                for lm in hl: cv2.circle(frame, (int(lm.x*w), int(lm.y*h)), 4, (0,255,255), -1)
                
        cv2.putText(frame, f"Gesture: {gesture_text}", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        _, buffer = cv2.imencode('.jpg', frame)
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
    cap.release()

def detect_mental_health():
    global latest_emotion
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
    base_options = python.BaseOptions(model_asset_path='models/face_landmarker.task')
    options = vision.FaceLandmarkerOptions(base_options=base_options, num_faces=1)
    detector = vision.FaceLandmarker.create_from_options(options)
    cap = cv2.VideoCapture(0)
    frame_count = 0
    start_time_fps = time.time()
    
    while cap.isOpened():
        success, frame = cap.read()
        if not success: break
        frame = cv2.flip(frame, 1)
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
        
        t1 = time.time()
        results = detector.detect(mp_image)
        t2 = time.time()
        
        frame_count += 1
        elapsed = time.time() - start_time_fps
        metrics_store.data["inference_time_ms"] = (t2 - t1) * 1000
        metrics_store.data["fps"] = frame_count / elapsed if elapsed > 0 else 0
        
        h, w, _ = frame.shape
        if results.face_landmarks:
            lm = results.face_landmarks[0]
            for idx, pt in enumerate(lm):
                if idx % 10 == 0: cv2.circle(frame, (int(pt.x*w), int(pt.y*h)), 1, (200,200,200), -1)
            
            mouth_width = abs(lm[61].x - lm[291].x)
            mouth_height = abs(lm[13].y - lm[14].y)
            mar = mouth_height / mouth_width if mouth_width != 0 else 0
            
            eye_width = abs(lm[33].x - lm[263].x)
            eye_height = abs(lm[33].y - lm[263].y)
            ear = eye_height / eye_width if eye_width != 0 else 0
            
            if mar > 0.2: latest_emotion = "Happy 😊"
            elif mar < 0.1: latest_emotion = "Sad 😔"
            elif ear > 0.3: latest_emotion = "Surprised 😲"
            elif mar > 0.15 and ear < 0.2: latest_emotion = "Angry 😠"
            else: latest_emotion = "Neutral 😐"
        
        cv2.putText(frame, f"Emotion: {latest_emotion}", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        _, buffer = cv2.imencode('.jpg', frame)
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
    cap.release()

# ======================== Flask Routes ========================

models_config = {
    "face_mesh": {"title": "Face Mesh Tracking", "desc": "Detects 468 3D face landmarks in real-time.", "generator": cm_face_mesh.generate_frames},
    "body_posture": {"title": "Body Posture", "desc": "Uses BlazePose for comprehensive full-body tracking.", "generator": cm_body_posture.generate_frames},
    "hand_tracking": {"title": "Hand Tracking", "desc": "Tracks 21 hand landmarks to detect finger status.", "generator": cm_hand_tracking.generate_frames},
    "iris_tracking": {"title": "Iris Tracking", "desc": "Precise eye tracking with blink detection.", "generator": cm_iris_tracking.generate_frames},
    "object_detection": {"title": "Object Detection", "desc": "Real-time detection and boxing of 80+ common objects.", "generator": cm_object_detection.generate_frames},
    "background_removal": {"title": "Background Removal", "desc": "Pixel-perfect AI selfie segmentation with background blur.", "generator": cm_background_removal.generate_frames},
    "ai_fitness": {"title": "AI Fitness Coach", "desc": "Automatically counts reps for squats, pushups, and jumping jacks.", "generator": detect_fitness, "extra": "fitness_controls"},
    "gaze_control": {"title": "Gaze Control", "desc": "Navigate tabs and scroll using eye movements.", "generator": detect_gaze},
    "gesture_control": {"title": "Gesture System Control", "desc": "Swipe, pinch, and control volume with gestures.", "generator": detect_gestures},
    "virtual_mouse": {"title": "Virtual Mouse", "desc": "Move the cursor and click without a physical mouse.", "generator": virtual_mouse},
    "sign_language": {"title": "Sign Language", "desc": "Real-time recognition of single and double hand signs.", "generator": detect_sign_language, "extra": "sign_language_status"},
    "mental_health": {
        "title": "Mental Health Assistant",
        "desc": "Live emotion and expression tracking to determine user well-being.",
        "generator": cm_face_mesh.generate_frames,
        "extra": "emotion_status"
    },
    "multi_model": {
        "title": "Multi-Model Matrix 🚀",
        "desc": "Runs Background Removal, Face Mesh, and Hand Tracking simultaneously to showcase maximum cross-domain capabilities.",
        "generator": cm_multi_model.generate_frames
    }
}

settings_schema = {
    "object_detection": [
        {
            "type": "select", "id": "model_selection", "label": "Model",
            "options": [
                {"value": "efficientdet_lite0.tflite", "text": "EfficientDet-Lite0"},
                {"value": "efficientdet_lite2.tflite", "text": "EfficientDet-Lite2"}
            ]
        },
        {
            "type": "slider", "id": "max_results", "label": "Max Results",
            "min": 1, "max": 10, "step": 1
        },
        {
            "type": "slider", "id": "score_threshold", "label": "Score Threshold",
            "min": 0.1, "max": 1.0, "step": 0.05
        },
        {
            "type": "select", "id": "delegate", "label": "Delegate",
            "options": [{"value": "CPU", "text": "CPU"}, {"value": "GPU", "text": "GPU"}]
        }
    ],
    "hand_tracking": [
        {
            "type": "slider", "id": "num_hands", "label": "Num Hands",
            "min": 1, "max": 4, "step": 1
        },
        {
            "type": "slider", "id": "min_hand_detection_confidence", "label": "Min Detection Confidence",
            "min": 0.1, "max": 1.0, "step": 0.05
        },
        {
            "type": "slider", "id": "min_hand_presence_confidence", "label": "Min Presence Confidence",
            "min": 0.1, "max": 1.0, "step": 0.05
        },
        {
            "type": "slider", "id": "min_tracking_confidence", "label": "Min Tracking Confidence",
            "min": 0.1, "max": 1.0, "step": 0.05
        },
        {
            "type": "select", "id": "delegate", "label": "Delegate",
            "options": [{"value": "CPU", "text": "CPU"}, {"value": "GPU", "text": "GPU"}]
        }
    ],
    "face_mesh": [
        {
            "type": "slider", "id": "num_faces", "label": "Num Faces",
            "min": 1, "max": 4, "step": 1
        },
        {
            "type": "slider", "id": "min_face_detection_confidence", "label": "Min Detection Confidence",
            "min": 0.1, "max": 1.0, "step": 0.05
        },
        {
            "type": "slider", "id": "min_face_presence_confidence", "label": "Min Presence Confidence",
            "min": 0.1, "max": 1.0, "step": 0.05
        },
        {
            "type": "slider", "id": "min_tracking_confidence", "label": "Min Tracking Confidence",
            "min": 0.1, "max": 1.0, "step": 0.05
        },
        {
            "type": "select", "id": "delegate", "label": "Delegate",
            "options": [{"value": "CPU", "text": "CPU"}, {"value": "GPU", "text": "GPU"}]
        }
    ],
    "background_removal": [
        {
            "type": "select", "id": "blur_target", "label": "Blur Target",
            "options": [
                {"value": "background", "text": "Background"}, 
                {"value": "subject", "text": "Subject (Privacy Mode)"}
            ]
        },
        {
            "type": "slider", "id": "blur_intensity", "label": "Blur Intensity",
            "min": 1, "max": 99, "step": 2
        }
    ],
    "multi_model": [
        {
            "type": "checkbox", "id": "enable_background_removal", "label": "Background Removal"
        },
        {
            "type": "checkbox", "id": "enable_face_mesh", "label": "Face Mesh"
        },
        {
            "type": "checkbox", "id": "enable_hand_tracking", "label": "Hand Tracking"
        }
    ]
}

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/model/<model_name>')
def model_view(model_name):
    if model_name not in models_config:
        return "Model not found", 404
        
    config = models_config[model_name]
    schema = settings_schema.get(model_name, [])
    return render_template('model_view.html', 
                           model=config,
                           all_models=models_config,
                           model_id=model_name,
                           schema=schema)

@app.route('/video_feed/<model_name>')
def video_feed(model_name):
    if model_name in models_config:
        return Response(models_config[model_name]["generator"](), mimetype='multipart/x-mixed-replace; boundary=frame')
    return "Not Found", 404

@app.route('/api/settings/<model_name>', methods=['GET', 'POST'])
def handle_settings(model_name):
    if request.method == 'GET':
        return jsonify(settings_store.data.get(model_name, {}))
    else:
        if model_name not in settings_store.data:
            settings_store.data[model_name] = {}
        
        req_data = request.json
        with settings_store.lock:
            for key, val in req_data.items():
                # Try to cast strings to floats/ints if needed, or rely on frontend
                settings_store.data[model_name][key] = val
        return jsonify({"status": "success", "settings": settings_store.data[model_name]})

@app.route('/metrics')
def get_metrics():
    return jsonify(metrics_store.data)

# Extra API endpoints for interactive models
@app.route('/set_exercise', methods=['POST'])
def set_exercise():
    global selected_exercise, fitness_counter
    selected_exercise = request.form.get('exercise')
    fitness_counter = 0
    return '', 204

@app.route('/get_emotion')
def get_emotion():
    return jsonify({"emotion": latest_emotion})

@app.route('/get_gesture')
def get_gesture():
    return jsonify({"gesture": gesture_text})


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
