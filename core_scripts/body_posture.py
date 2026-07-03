import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import time
import metrics_store
from core_scripts.camera_stream import camera_stream

def generate_frames():
    base_options = python.BaseOptions(model_asset_path='models/pose_landmarker.task')
    options = vision.PoseLandmarkerOptions(base_options=base_options,
                                           output_segmentation_masks=False)
    detector = vision.PoseLandmarker.create_from_options(options)

    frame_count = 0
    start_time_fps = time.time()
    
    while True:
        success, frame = camera_stream.read()
        if not success or frame is None:
            time.sleep(0.01)
            continue
        
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        
        t1 = time.time()
        detection_result = detector.detect(mp_image)
        t2 = time.time()
        
        frame_count += 1
        elapsed = time.time() - start_time_fps
        metrics_store.data["inference_time_ms"] = (t2 - t1) * 1000
        metrics_store.data["fps"] = frame_count / elapsed if elapsed > 0 else 0
        
        h, w, _ = frame.shape
        if detection_result.pose_landmarks:
            for pose_landmarks in detection_result.pose_landmarks:
                for landmark in pose_landmarks:
                    x = int(landmark.x * w)
                    y = int(landmark.y * h)
                    cv2.circle(frame, (x, y), 4, (255, 0, 0), -1)

        ret, buffer = cv2.imencode('.jpg', frame)
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
