import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import time
import metrics_store
import settings_store
from core_scripts.camera_stream import camera_stream

def create_detector(num_faces, min_det, min_pres, min_track):
    base_options = python.BaseOptions(model_asset_path='models/face_landmarker.task')
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        num_faces=int(num_faces),
        min_face_detection_confidence=float(min_det),
        min_face_presence_confidence=float(min_pres),
        min_tracking_confidence=float(min_track),
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True)
    return vision.FaceLandmarker.create_from_options(options)

def generate_frames():
    current_settings = dict(settings_store.data.get("face_mesh", {
        "num_faces": 1,
        "min_face_detection_confidence": 0.5,
        "min_face_presence_confidence": 0.5,
        "min_tracking_confidence": 0.5
    }))
    
    detector = create_detector(
        current_settings["num_faces"],
        current_settings["min_face_detection_confidence"],
        current_settings["min_face_presence_confidence"],
        current_settings["min_tracking_confidence"]
    )

    frame_count = 0
    start_time_fps = time.time()
    
    while True:
        new_settings = settings_store.data.get("face_mesh", {})
        if (new_settings.get("num_faces") != current_settings["num_faces"] or
            new_settings.get("min_face_detection_confidence") != current_settings["min_face_detection_confidence"] or
            new_settings.get("min_face_presence_confidence") != current_settings["min_face_presence_confidence"] or
            new_settings.get("min_tracking_confidence") != current_settings["min_tracking_confidence"]):
            
            current_settings = dict(new_settings)
            try:
                detector = create_detector(
                    current_settings["num_faces"],
                    current_settings["min_face_detection_confidence"],
                    current_settings["min_face_presence_confidence"],
                    current_settings["min_tracking_confidence"]
                )
            except Exception as e:
                print(f"Failed to reload face detector: {e}")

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
        
        if result.face_landmarks:
            for face_landmarks in result.face_landmarks:
                height, width, _ = frame.shape
                # Draw dots for landmarks instead of lines to avoid broken API connections
                for landmark in face_landmarks:
                    x = int(landmark.x * width)
                    y = int(landmark.y * height)
                    cv2.circle(frame, (x, y), 1, (0, 255, 0), -1)

        ret, buffer = cv2.imencode('.jpg', frame)
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
