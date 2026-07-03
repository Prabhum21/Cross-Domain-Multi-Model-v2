import threading

# Thread lock for safely updating settings while generators are reading them
lock = threading.Lock()

# Central store for all model settings
data = {
    "object_detection": {
        "model_selection": "efficientdet_lite0.tflite",
        "max_results": 5,
        "score_threshold": 0.3,
        "delegate": "CPU"
    },
    "hand_tracking": {
        "num_hands": 2,
        "min_hand_detection_confidence": 0.5,
        "min_hand_presence_confidence": 0.5,
        "min_tracking_confidence": 0.5,
        "delegate": "CPU"
    },
    "face_mesh": {
        "num_faces": 1,
        "min_face_detection_confidence": 0.5,
        "min_face_presence_confidence": 0.5,
        "min_tracking_confidence": 0.5,
        "delegate": "CPU"
    },
    "background_removal": {
        "blur_target": "background",
        "blur_intensity": 55
    },
    "multi_model": {
        "enable_background_removal": True,
        "enable_face_mesh": True,
        "enable_hand_tracking": True
    }
}
