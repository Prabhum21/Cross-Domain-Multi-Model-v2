import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import time
import numpy as np
import metrics_store
import settings_store
from core_scripts.camera_stream import camera_stream

HAND_CONNECTIONS = frozenset([
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
])

def generate_frames():
    # Initialize 3 heavy models
    segmenter_options = vision.ImageSegmenterOptions(
        base_options=python.BaseOptions(model_asset_path='models/selfie_segmenter.tflite'),
        output_category_mask=True)
    segmenter = vision.ImageSegmenter.create_from_options(segmenter_options)

    face_options = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path='models/face_landmarker.task'),
        num_faces=1, min_face_detection_confidence=0.5)
    face_detector = vision.FaceLandmarker.create_from_options(face_options)

    hand_options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path='models/hand_landmarker.task'),
        num_hands=2, min_hand_detection_confidence=0.5)
    hand_detector = vision.HandLandmarker.create_from_options(hand_options)

    frame_count = 0
    start_time_fps = time.time()
    
    while True:
        success, frame = camera_stream.read()
        if not success or frame is None:
            time.sleep(0.01)
            continue
        
        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        
        t1 = time.time()
        
        # Fetch Dynamic Settings
        settings = settings_store.data.get("multi_model", {
            "enable_background_removal": True,
            "enable_face_mesh": True,
            "enable_hand_tracking": True
        })
        
        # Run all 3 models in the same loop if enabled
        seg_res = segmenter.segment(mp_image) if settings.get("enable_background_removal") else None
        face_res = face_detector.detect(mp_image) if settings.get("enable_face_mesh") else None
        hand_res = hand_detector.detect(mp_image) if settings.get("enable_hand_tracking") else None
        
        t2 = time.time()
        
        frame_count += 1
        elapsed = time.time() - start_time_fps
        metrics_store.data["inference_time_ms"] = (t2 - t1) * 1000
        metrics_store.data["fps"] = frame_count / elapsed if elapsed > 0 else 0
        
        # Blend Background Blur
        mask_np = None
        if seg_res and hasattr(seg_res, 'category_mask') and seg_res.category_mask:
            category_mask = seg_res.category_mask
            if isinstance(category_mask, list): category_mask = category_mask[0]
            mask_np = np.squeeze(category_mask.numpy_view())
        
        if mask_np is not None:
            subject_val = np.max(mask_np)
            condition = np.stack((mask_np != subject_val,) * 3, axis=-1)
            blurred = cv2.GaussianBlur(frame, (55, 55), 0)
            output_frame = np.where(condition, blurred, frame)
        else:
            output_frame = frame
            
        height, width, _ = output_frame.shape

        # Draw Face Mesh
        if face_res and face_res.face_landmarks:
            for face_landmarks in face_res.face_landmarks:
                for landmark in face_landmarks:
                    x = int(landmark.x * width)
                    y = int(landmark.y * height)
                    cv2.circle(output_frame, (x, y), 1, (0, 255, 0), -1)

        # Draw Hand Tracking
        if hand_res and hand_res.hand_landmarks:
            for hand_landmarks in hand_res.hand_landmarks:
                for connection in HAND_CONNECTIONS:
                    start_idx, end_idx = connection
                    start_point = (int(hand_landmarks[start_idx].x * width), int(hand_landmarks[start_idx].y * height))
                    end_point = (int(hand_landmarks[end_idx].x * width), int(hand_landmarks[end_idx].y * height))
                    cv2.line(output_frame, start_point, end_point, (255, 255, 255), 2)
                for landmark in hand_landmarks:
                    x = int(landmark.x * width)
                    y = int(landmark.y * height)
                    cv2.circle(output_frame, (x, y), 5, (0, 121, 107), -1)

        ret, buffer = cv2.imencode('.jpg', output_frame)
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
