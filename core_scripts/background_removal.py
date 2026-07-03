import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import time
import numpy as np
import metrics_store
import settings_store
from core_scripts.camera_stream import camera_stream

def generate_frames():
    base_options = python.BaseOptions(model_asset_path='models/selfie_segmenter.tflite')
    options = vision.ImageSegmenterOptions(base_options=base_options,
                                           output_category_mask=True)
    segmenter = vision.ImageSegmenter.create_from_options(options)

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
        segmentation_result = segmenter.segment(mp_image)
        t2 = time.time()
        
        frame_count += 1
        elapsed = time.time() - start_time_fps
        metrics_store.data["inference_time_ms"] = (t2 - t1) * 1000
        metrics_store.data["fps"] = frame_count / elapsed if elapsed > 0 else 0
        
        mask_np = None
        
        # Check category_mask first
        if hasattr(segmentation_result, 'category_mask') and segmentation_result.category_mask:
            category_mask = segmentation_result.category_mask
            if isinstance(category_mask, list):
                category_mask = category_mask[0]
            mask_np = category_mask.numpy_view()
            mask_np = np.squeeze(mask_np)
            
        elif hasattr(segmentation_result, 'confidence_masks') and segmentation_result.confidence_masks:
            confidence_masks = segmentation_result.confidence_masks
            person_mask = confidence_masks[1] if len(confidence_masks) > 1 else confidence_masks[0]
            mask_np = person_mask.numpy_view()
            mask_np = np.squeeze(mask_np)
            mask_np = (mask_np > 0.5).astype(np.uint8)
        
        if mask_np is not None:
            # Fetch dynamic settings
            settings = settings_store.data.get("background_removal", {
                "blur_target": "background",
                "blur_intensity": 55
            })
            
            blur_target = settings.get("blur_target", "background")
            blur_val = int(settings.get("blur_intensity", 55))
            if blur_val % 2 == 0: blur_val += 1 # Ensure odd kernel size
            
            # The model outputs 255 for subject and 0 for background in most cases, 
            # OR 1 for subject and 0 for background.
            # Let's check max value to be safe.
            subject_val = np.max(mask_np)
            
            if blur_target == "background":
                # Blur where mask is NOT subject
                condition = np.stack((mask_np != subject_val,) * 3, axis=-1)
            else:
                # Privacy mode: Blur the subject
                condition = np.stack((mask_np == subject_val,) * 3, axis=-1)
                
            blurred = cv2.GaussianBlur(frame, (blur_val, blur_val), 0)
            output_frame = np.where(condition, blurred, frame)
        else:
            output_frame = frame

        ret, buffer = cv2.imencode('.jpg', output_frame)
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
