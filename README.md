# Webcam Face Recognition Simulator (A Student Project)

Hey there! This project started as part of our Group 4 coursework for the **Hardware-Software Co-Design** class at DTU (Technical University of Denmark). 

The original goal was to build a smart face recognizer that runs on a tiny **ESP32-CAM** edge device. But since we don't have the physical hardware anymore to show it off, I re-engineered it into this **PC Webcam Simulator**. It runs the exact same machine learning models (MobileFaceNet backbone and a ResNet SSD face detector) inside a local web app with a space-age, dark-themed dashboard.

---

## 📖 The Backstory & How We Got Here

In our class, we were working on low-latency face recognition at the edge. But edge boards can be tricky to debug, especially when you are trying to test how a model behaves under different room lighting or when someone puts on glasses. 

To solve this, I built this simulator! It emulates the whole camera capture, cropping, and model matching pipeline on a standard PC webcam. It even includes a **local model optimizer** panel that lets you capture a few photos of your face and retrain the classifier right in the browser in under 45 seconds—no GPU needed!

---

## 📁 What's Inside the Project

Here is the folder structure:

```text
├── src/                                    # All the source code and files
│   ├── core/                               # MobileFaceNet & ArcMargin PyTorch architectures
│   │   ├── model.py
│   │   └── utils.py
│   ├── templates/                          # Front-end dashboard
│   │   └── index.html                      # Glassmorphic Space-Age Dashboard (HTML/CSS/JS)
│   ├── model/                              # Model checkpoints
│   │   └── best/
│   │       └── 050.ckpt                    # Pre-trained base weights
│   ├── app.py                              # Flask server & webcam frame stream handler
│   ├── augment_and_train.py                # CPU dataset augmentation & transfer learning pipeline
│   ├── config.py                           # Thresholds & training configurations
│   ├── deploy.prototxt                     # Caffe SSD face detector configuration
│   ├── res10_300x300_ssd_iter_140000.caffemodel # Caffe SSD weights
│   └── requirements.txt                    # Python packages
├── .gitignore                              # Git exclusion rules (ignores your face photos!)
└── README.md                               # This documentation file
```

---

## 🧠 What I Learnt & Applied

Doing this project was a huge learning experience. Here are the main things I picked up:

* **Edge to Host Simulation**: I learned how to mimic constrained hardware behavior (like the ESP32-CAM) on a PC. Designing the thread-safe camera acquisition and the local Flask server taught me a lot about concurrent Python and web frameworks.
* **Transfer Learning & Backbone Freezing**: I got to see how to fine-tune a deep neural network without breaking what it already knows (preventing *catastrophic forgetting*). By freezing the MobileFaceNet backbone and only training the classifier layers, I managed to run backpropagation on a standard CPU in just 1.5 seconds per epoch!
* **Metric Learning (ArcFace & Cosine Similarity)**: I figured out how metric learning maps faces to numbers (embeddings) and how to compare them. Tuning the cosine similarity thresholds manually using the dashboard sliders gave me a real feel for classification margins and trade-offs.
* **Data Augmentation**: Since we only take a few webcam crops to calibrate the model, I wrote scripts to automatically multiply those images (flipping, changing brightness, adding blurs) so the model learns to recognize you even in dark rooms or different angles.

---

## 🚀 How to Run It

### 📋 Prerequisites
Make sure you have:
* Python 3.8 or higher installed.
* A working PC webcam.

### 🔧 Installation
1. Clone this folder:
   ```bash
   git clone <your-repository-url>
   cd Webcam-Face-Recognition-Simulator
   ```
2. Install the Python packages:
   ```bash
   pip install -r src/requirements.txt
   ```
3. Make sure the base checkpoint weights are present in:
   * `src/model/best/050.ckpt`

### 💻 Running the App
1. Go into the `src` folder:
   ```bash
   cd src
   ```
2. Start the server:
   ```bash
   python app.py
   ```
3. Open your browser and go to:
   * **`http://127.0.0.1:5000`**
4. Press **`Ctrl + C`** in your terminal when you want to stop the server and release the webcam.

---

## 🎯 How to Calibrate the Model to Your Face

1. Open the dashboard. If the camera doesn't recognize you instantly under your current lighting, go to the **Model Optimizer** card.
2. Type your name (e.g., `Lorenzo`) in the label input and click **Auto Crop (50)**.
3. Move your head slowly, tilting it and trying different angles so the webcam captures 50 crops.
4. Click **Optimize Model**. You'll see the training logs and a progress bar update live in the dashboard's built-in console.
5. Once it finishes, the simulator automatically swaps to your new fine-tuned checkpoint (`best/050_finetuned.ckpt`).
6. Try standing in front of the camera again—you should see a huge boost in matching stability!
