import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import time
import numpy as np
import metrics_store
import settings_store
from core_scripts.camera_stream import camera_stream

def create_detector(model_selection, max_results, score_threshold):
    base_options = python.BaseOptions(model_asset_path=f'models/{model_selection}')
    options = vision.ObjectDetectorOptions(base_options=base_options,
                                           max_results=int(max_results),
                                           score_threshold=float(score_threshold))
    return vision.ObjectDetector.create_from_options(options)

def generate_frames():
    # Fetch initial settings
    current_settings = dict(settings_store.data.get("object_detection", {
        "model_selection": "efficientdet_lite0.tflite",
        "max_results": 5,
        "score_threshold": 0.3
    }))
    
    detector = create_detector(current_settings["model_selection"], 
                               current_settings["max_results"], 
                               current_settings["score_threshold"])

    frame_count = 0
    start_time_fps = time.time()
    
    while True:
        # Check if settings changed
        new_settings = settings_store.data.get("object_detection", {})
        if (new_settings.get("model_selection") != current_settings["model_selection"] or
            new_settings.get("max_results") != current_settings["max_results"] or
            new_settings.get("score_threshold") != current_settings["score_threshold"]):
            
            # Update and rebuild detector
            current_settings = dict(new_settings)
            try:
                detector = create_detector(current_settings["model_selection"], 
                                           current_settings["max_results"], 
                                           current_settings["score_threshold"])
            except Exception as e:
                print(f"Failed to reload detector: {e}")
        
        success, frame = camera_stream.read()
        if not success or frame is None:
            time.sleep(0.01)
            continue
        
        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        
        t1 = time.time()
        detection_result = detector.detect(mp_image)
        t2 = time.time()
        
        frame_count += 1
        elapsed = time.time() - start_time_fps
        metrics_store.data["inference_time_ms"] = (t2 - t1) * 1000
        metrics_store.data["fps"] = frame_count / elapsed if elapsed > 0 else 0
        
        for detection in detection_result.detections:
            bbox = detection.bounding_box
            start_point = int(bbox.origin_x), int(bbox.origin_y)
            end_point = int(bbox.origin_x + bbox.width), int(bbox.origin_y + bbox.height)
            
            # Draw bounding box
            cv2.rectangle(frame, start_point, end_point, (0, 255, 0), 2)
            
            # Draw label and score
            if detection.categories:
                category = detection.categories[0]
                category_name = category.category_name
                probability = round(category.score * 100, 1)
                result_text = f'{category_name} ({probability}%)'
                
                text_location = (int(bbox.origin_x), int(bbox.origin_y) - 10)
                # Keep text on screen
                if text_location[1] < 10:
                    text_location = (int(bbox.origin_x), int(bbox.origin_y) + 20)

                cv2.putText(frame, result_text, text_location, cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (0, 255, 0), 2)

        ret, buffer = cv2.imencode('.jpg', frame)
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
