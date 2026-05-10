# Face Detection + Gender + Age Detection (OpenCV DNN)

Real-time AI system for **Face Detection**, **Gender Prediction**, and **Age Estimation** using OpenCV DNN models.

This project automatically downloads required models and runs directly with a webcam.

---

## 🚀 Features

- Real-time face detection
- Gender prediction (Male / Female)
- Age estimation (8 age groups)
- Automatic model downloader
- Majority vote smoothing (stable output)
- CLAHE image enhancement (low light fix)
- Face tracking stability system
- Screenshot saving feature
- FPS counter
- No dlib or mediapipe required

---

## 🧠 Technologies Used

- Python
- OpenCV (DNN Module)
- NumPy
- Pretrained Caffe & TensorFlow models

---

## 📊 Age Groups

- 0-2
- 4-6
- 8-12
- 15-20
- 25-32
- 38-43
- 48-53
- 60-100

---

## 🎮 Controls

| Key | Action |
|-----|--------|
| Q | Quit program |
| S | Save screenshot |

---

## ⚙️ Installation

```bash
git clone https://github.com/MuhammadHaseeb24/face-age-gender-detection.git
cd face-age-gender-detection
pip install opencv-python numpy
python main.py

📁 Project Structure

main.py
opencv_face_detector_uint8.pb
opencv_face_detector.pbtxt
gender_net.caffemodel
gender_deploy.prototxt
age_net.caffemodel
age_deploy.prototxt

📌 How It Works

Detects face using DNN model
Extracts face region
Enhances image using CLAHE
Predicts gender + age
Applies smoothing over multiple frames
Displays stable result on screen

📷 Output Features

Bounding box with labels
Age + gender overlay
Confidence score
Stable predictions (no flicker)

🔮 Future Improvements

Emotion detection
Face recognition
Multi-face tracking IDs
GPU acceleration
Video file processing

👨‍💻 Author

Muhammad Haseeb