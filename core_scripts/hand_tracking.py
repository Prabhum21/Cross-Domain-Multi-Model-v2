import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import time
import metrics_store
import settings_store
from core_scripts.camera_stream import camera_stream

# Hand Connections
HAND_CONNECTIONS = frozenset([
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
])

def create_detector(num_hands, min_detection_conf, min_presence_conf, min_tracking_conf):
    base_options = python.BaseOptions(model_asset_path='models/hand_landmarker.task')
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=int(num_hands),
        min_hand_detection_confidence=float(min_detection_conf),
        min_hand_presence_confidence=float(min_presence_conf),
        min_tracking_confidence=float(min_tracking_conf))
    return vision.HandLandmarker.create_from_options(options)

def generate_frames():
    current_settings = dict(settings_store.data.get("hand_tracking", {
        "num_hands": 2,
        "min_hand_detection_confidence": 0.5,
        "min_hand_presence_confidence": 0.5,
        "min_tracking_confidence": 0.5
    }))
    
    detector = create_detector(
        current_settings["num_hands"], 
        current_settings["min_hand_detection_confidence"],
        current_settings["min_hand_presence_confidence"],
        current_settings["min_tracking_confidence"]
    )

    frame_count = 0
    start_time_fps = time.time()
    
    while True:
        new_settings = settings_store.data.get("hand_tracking", {})
        if (new_settings.get("num_hands") != current_settings["num_hands"] or
            new_settings.get("min_hand_detection_confidence") != current_settings["min_hand_detection_confidence"] or
            new_settings.get("min_hand_presence_confidence") != current_settings["min_hand_presence_confidence"] or
            new_settings.get("min_tracking_confidence") != current_settings["min_tracking_confidence"]):
            
            current_settings = dict(new_settings)
            try:
                detector = create_detector(
                    current_settings["num_hands"], 
                    current_settings["min_hand_detection_confidence"],
                    current_settings["min_hand_presence_confidence"],
                    current_settings["min_tracking_confidence"]
                )
            except Exception as e:
                print(f"Failed to reload hand detector: {e}")

        success, frame = camera_stream.read()
        if not success or frame is None:
            time.sleep(0.01)
            continue
        
        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        
        t1 = time.time()
        result = detector.detect(mp_image)
        t2 = time.time()
        
        frame_count += 1
        elapsed = time.time() - start_time_fps
        metrics_store.data["inference_time_ms"] = (t2 - t1) * 1000
        metrics_store.data["fps"] = frame_count / elapsed if elapsed > 0 else 0
        
        if result.hand_landmarks:
            for hand_landmarks in result.hand_landmarks:
                height, width, _ = frame.shape
                # Draw connections
                for connection in HAND_CONNECTIONS:
                    start_idx, end_idx = connection
                    start_point = (int(hand_landmarks[start_idx].x * width), int(hand_landmarks[start_idx].y * height))
                    end_point = (int(hand_landmarks[end_idx].x * width), int(hand_landmarks[end_idx].y * height))
                    cv2.line(frame, start_point, end_point, (255, 255, 255), 2)
                
                # Draw landmarks
                for landmark in hand_landmarks:
                    x = int(landmark.x * width)
                    y = int(landmark.y * height)
                    cv2.circle(frame, (x, y), 5, (0, 121, 107), -1)

        ret, buffer = cv2.imencode('.jpg', frame)
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
