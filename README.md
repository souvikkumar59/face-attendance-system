# Smart Face Recognition Attendance System

A real-time, contactless student attendance system built using Python, deep learning, and computer vision. The system captures live video feeds via a webcam, detects human faces, recognizes their identities using a Convolutional Neural Network (CNN), and logs their attendance instantly with precise timestamps into a structured CSV database.

## 🚀 Key Features

*   **Real-Time Processing:** Low-latency face detection and recognition using optimized computer vision pipelines.
*   **Deep Learning Engine:** Powered by the robust **VGG-Face** neural network architecture via the `DeepFace` framework.
*   **Anti-Duplication System:** Implements an internal validation mechanism preventing duplicate entries for the same student during a session.
*   **Automated Database Logging:** Generates and appends records directly to a `attendance.csv` file file-system spreadsheet using `pandas`.
*   **Visual Feedback:** Draws dynamic bounding boxes and clean name tags around identified users on screen.

---

## 🛠️ Tech Stack & Dependencies

*   **Language:** Python 3.11 (Chosen for optimal, stable pre-built TensorFlow binary support)
*   **Computer Vision:** `opencv-python` (Face localization and video stream control)
*   **Deep Learning Framework:** `deepface` + `tf-keras` (Feature extraction and embedding similarity calculation)
*   **Data Management:** `pandas` (Structured CSV storage handling)

---

## 📁 Project Structure

```text
face-attendance-system/
│
├── known_faces/                  # Database folder containing student reference photos
│   ├── souvik_baguli.jpg         # Example: Image filename must match the student's name
│   └── john_doe.jpg
│
├── main.py                       # Core application script handling webcam stream & AI matching
├── attendance.csv                # Generated database spreadsheet tracking logs (Auto-created)
└── README.md                     # Documentation file
