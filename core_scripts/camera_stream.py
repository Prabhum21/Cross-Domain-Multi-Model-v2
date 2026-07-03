import cv2
import threading
import time

class CameraStream:
    def __init__(self, src=0):
        self.src = src
        self.stream = None
        self.stopped = False
        self.condition = threading.Condition()
        self.thread = None
        self.grabbed = False
        self.frame = None
        
    def start(self):
        # Start the background thread
        # We must initialize cv2.VideoCapture INSIDE the background thread on Windows!
        self.thread = threading.Thread(target=self.update, args=())
        self.thread.daemon = True
        self.thread.start()

    def update(self):
        # Initialize in the exact same thread that will read from it
        self.stream = cv2.VideoCapture(self.src)
        while not self.stopped:
            if not self.stream.isOpened():
                break
            # cv2.read() is a blocking call, it waits for the next hardware frame.
            # Running this in a background thread prevents it from blocking the main Flask/AI thread.
            grabbed, frame = self.stream.read()
            if grabbed:
                with self.condition:
                    self.grabbed, self.frame = grabbed, frame
                    self.condition.notify_all()
            else:
                time.sleep(0.1)

    def read(self):
        if self.thread is None:
            self.start()
            
        # Wait for a new frame with a timeout so we don't hang if the camera crashes
        with self.condition:
            self.condition.wait(timeout=1.0)
            if self.frame is not None:
                return self.grabbed, self.frame.copy()
            return self.grabbed, self.frame

    def stop(self):
        self.stopped = True
        self.thread.join()
        self.stream.release()

# Initialize global singleton immediately
camera_stream = CameraStream()
