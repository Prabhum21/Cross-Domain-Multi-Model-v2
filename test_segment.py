import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np

try:
    base_options = python.BaseOptions(model_asset_path='models/selfie_segmenter.tflite')
    options = vision.ImageSegmenterOptions(base_options=base_options, output_category_mask=True)
    segmenter = vision.ImageSegmenter.create_from_options(options)

    # Create dummy image
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    
    segmentation_result = segmenter.segment(mp_image)
    print("Segmented successfully.")
    
    if hasattr(segmentation_result, 'category_mask') and segmentation_result.category_mask is not None:
        mask_np = segmentation_result.category_mask.numpy_view()
        print("Mask shape:", mask_np.shape)
        
        bg_condition = np.stack((mask_np == 0,) * 3, axis=-1)
        print("Condition shape:", bg_condition.shape)
        
        blurred_background = cv2.GaussianBlur(frame, (55, 55), 0)
        output_frame = np.where(bg_condition, blurred_background, frame)
        print("Output shape:", output_frame.shape)
    elif hasattr(segmentation_result, 'confidence_masks'):
        print("Confidence masks found instead.")
    else:
        print("No mask found in result:", dir(segmentation_result))
except Exception as e:
    import traceback
    traceback.print_exc()
