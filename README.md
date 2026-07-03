# Vision AI Platform 🚀

A high-performance, cross-domain multi-model artificial intelligence platform built for on-device machine learning. Powered by **MediaPipe**, **OpenCV**, and a lightning-fast **Flask** backend with a premium Futuristic Dark Mode UI.

![Vision AI Banner](https://img.shields.io/badge/Vision%20AI-Platform-10b981?style=for-the-badge)
![Python](https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54)
![OpenCV](https://img.shields.io/badge/opencv-%23white.svg?style=for-the-badge&logo=opencv&logoColor=white)
![Flask](https://img.shields.io/badge/flask-%23000.svg?style=for-the-badge&logo=flask&logoColor=white)

## ✨ Features

The Vision AI Platform hosts a variety of foundational models and interactive showcases:

### 🌟 The Multi-Model Matrix
Experience the true power of async multi-threading. The matrix runs **Background Removal**, **Face Mesh**, and **Hand Tracking** simultaneously on a single high-FPS video feed. Fully customizable with dynamic toggles in the UI!

### 🤖 Foundational Models
- **Face Mesh Tracking:** Detects 468 3D face landmarks in real-time.
- **Body Posture:** Uses BlazePose for comprehensive full-body tracking.
- **Hand Tracking:** Tracks 21 hand landmarks to detect finger status.
- **Iris Tracking:** Precise eye tracking with blink detection.
- **Object Detection:** Real-time detection and boxing of 80+ common objects.
- **Background Removal:** Pixel-perfect AI selfie segmentation with background blur.

### 🎮 Interactive Showcases
- **AI Fitness Coach:** Automatically counts reps for squats, pushups, and jumping jacks.
- **Gaze Control:** Navigate tabs and scroll using eye movements.
- **Gesture System Control:** Swipe, pinch, and control volume with hand gestures.
- **Virtual Mouse:** Move the cursor and click without a physical mouse.
- **Sign Language:** Real-time recognition of single and double hand signs.
- **Mental Health Assistant:** Live emotion and expression tracking.

---

## 🛠️ Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/yourusername/Cross-Domain-Multi-Model.git
   cd Cross-Domain-Multi-Model
   ```

2. **Create a virtual environment (optional but recommended):**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use `venv\Scripts\activate`
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
   *(Ensure you have `opencv-python`, `mediapipe`, and `flask` installed).*

4. **Run the application:**
   ```bash
   python app.py
   ```

5. **Open the platform:**
   Navigate to `http://localhost:5000` in your web browser.

---

## 🏗️ Architecture

- **`app.py`**: The main Flask router. Handles HTTP requests, configuration, and dynamic UI rendering.
- **`core_scripts/camera_stream.py`**: A robust, thread-safe Singleton video stream that lazy-loads the webcam to prevent thread locking on Windows.
- **`core_scripts/multi_model.py`**: The multi-threaded execution engine that safely queries the `settings_store` and executes models asynchronously.
- **`settings_store.py`**: A thread-safe dictionary used to dynamically hot-swap models without restarting the camera feed.
- **UI/UX:** Built with a premium "Futuristic Dark Mode" design system utilizing CSS variables, glassmorphism, and responsive CSS Grid logic.

---

## 🚀 Future Upgrades & Enhancements

As the Vision AI Platform evolves, the following enhancements are planned for the roadmap:

### 1. WebRTC & Cloud Streaming
Migrating from Flask's `multipart/x-mixed-replace` JPEG streaming to WebRTC will drastically reduce bandwidth and latency, allowing the platform to be hosted on remote servers while clients stream their local webcams effortlessly.

### 2. Hardware Acceleration (GPU/NPU)
Implementing **TensorRT** or **ONNX Runtime** integrations to offload MediaPipe inference directly to dedicated GPUs (NVIDIA) or Neural Processing Units (NPUs) for massively improved FPS on lower-end devices.

### 3. Voice AI Integration
Adding a local whisper model (e.g., `openai-whisper`) to allow users to toggle models, take snapshots, and control the UI purely through voice commands (e.g., *"Hey Vision, enable Background Removal"*).

### 4. Custom Model Fine-Tuning
A dashboard module allowing users to upload datasets and fine-tune the Object Detection or Sign Language models using Transfer Learning directly within the browser.

### 5. Dockerization & K8s
Providing comprehensive `Dockerfile` and `docker-compose.yml` configurations for seamless deployment on cloud providers (AWS, GCP, Azure) and scalable orchestration via Kubernetes.

---

## 📄 License
This project is licensed under the MIT License. Feel free to fork, modify, and build upon it!

---
*Designed with 💚 for developers and AI enthusiasts.*
