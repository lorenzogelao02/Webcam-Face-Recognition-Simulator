import os
# Set OpenMP environment variable to prevent conflicts
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
from core import model
import time
from flask import Flask, render_template, Response, jsonify, request
import threading
import subprocess

# Flask App
app = Flask(__name__, template_folder='templates')

# Device
device = torch.device("cpu")

# Load configuration threshold values
try:
    from config import ID_THRESHOLD, DET_THRESHOLD
except ImportError:
    ID_THRESHOLD = 0.21
    DET_THRESHOLD = 0.05

current_id_threshold = ID_THRESHOLD
current_det_threshold = DET_THRESHOLD

# Model variables
net = None
classifier = None
current_checkpoint_name = None
target_people = ['Daniel', 'Francisco', 'Lorenzo']

# Performance metrics
current_fps = 0.0
avg_latency = 0.0

# Frame buffer & thread variables
latest_annotated_frame = None
frame_lock = threading.Lock()
camera_running = True

# Capture & training variables
capture_requested = False
capture_label = "Lorenzo"
capture_success = False
capture_error_msg = ""
training_process = None

# Recognition logs and statistics
logs = []
session_stats = {"Daniel": 0, "Francisco": 0, "Lorenzo": 0, "Unknown": 0}
last_logged = {}
stats_lock = threading.Lock()
logs_lock = threading.Lock()

def get_available_checkpoints():
    """Scan the local ./model directory for *.ckpt files (including subdirectories)."""
    ckpts = []
    model_root = './model'
    if not os.path.exists(model_root):
        return ckpts
        
    for root, dirs, files in os.walk(model_root):
        for file in files:
            if file.endswith('.ckpt'):
                full_path = os.path.join(root, file)
                rel_path = os.path.relpath(full_path, start=model_root)
                ckpts.append({
                    'name': rel_path.replace('\\', '/'),
                    'full_path': os.path.abspath(full_path)
                })
    ckpts.sort(key=lambda x: x['name'])
    return ckpts

def load_model_from_checkpoint(ckpt_path):
    """Dynamically load the network and classifier weights from a checkpoint path."""
    global net, classifier, current_checkpoint_name
    try:
        print(f"Loading checkpoint from: {ckpt_path}...")
        checkpoint = torch.load(ckpt_path, map_location=device, weights_only=True)
        
        # Initialize net
        temp_net = model.MobileFacenet().to(device)
        temp_net.load_state_dict(checkpoint['net_state_dict'])
        temp_net.eval()
        
        # Initialize classifier (matching the 3 training classes)
        temp_classifier = model.ArcMarginProduct(128, len(target_people)).to(device)
        if 'classifier_state_dict' in checkpoint:
            temp_classifier.load_state_dict(checkpoint['classifier_state_dict'])
        else:
            print("Warning: classifier_state_dict not found. Using random classifier weights.")
            
        net = temp_net
        classifier = temp_classifier
        current_checkpoint_name = os.path.relpath(ckpt_path, start=os.path.abspath('./model')).replace('\\', '/')
        print(f"Loaded checkpoint successfully: {current_checkpoint_name}")
        return True
    except Exception as e:
        print(f"Error loading checkpoint {ckpt_path}: {e}")
        return False

# Initialize the model with the best checkpoint on startup
best_checkpoint = os.path.abspath('./model/best/050.ckpt')
if os.path.exists(best_checkpoint):
    load_model_from_checkpoint(best_checkpoint)
else:
    available_ckpts = get_available_checkpoints()
    if available_ckpts:
        load_model_from_checkpoint(available_ckpts[0]['full_path'])
    else:
        print("Warning: No .ckpt files found in './model'.")

# Load the Caffe SSD Face Detector
p_path = "deploy.prototxt"
m_path = "res10_300x300_ssd_iter_140000.caffemodel"
detector_net = cv2.dnn.readNetFromCaffe(p_path, m_path)

# Alignment preprocessing settings
transform = transforms.Compose([
    transforms.Resize((112, 96)),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])

def get_cascade_style_square(img, x1, y1, x2, y2):
    """Applies a square crop with 10% padding (matches the data_augmentation.py logic)."""
    h, w = img.shape[:2]
    box_w = x2 - x1
    box_h = y2 - y1
    side = max(box_w, box_h)
    pad = int(side * 0.1)
    side_padded = side + (2 * pad)
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    nx1 = max(0, cx - side_padded // 2)
    ny1 = max(0, cy - side_padded // 2)
    nx2 = min(w, nx1 + side_padded)
    ny2 = min(h, ny1 + side_padded)
    final_side = min(nx2 - nx1, ny2 - ny1)
    return img[ny1:ny1+final_side, nx1:nx1+final_side]

def add_log(name, score):
    """Add a detection event to our logs with a 3-second throttle per person."""
    now = time.time()
    last_t = last_logged.get(name, 0)
    if now - last_t > 3.0:
        timestamp_str = time.strftime("%H:%M:%S")
        with logs_lock:
            logs.append({
                "timestamp": timestamp_str,
                "name": name,
                "confidence": f"{score*100:.1f}%"
            })
            if len(logs) > 50:
                logs.pop(0)
        with stats_lock:
            if name in session_stats:
                session_stats[name] += 1
            else:
                session_stats["Unknown"] += 1
        last_logged[name] = now

def video_capture_thread():
    """Background thread that captures frames from the webcam, runs face detection + recognition, and annotations."""
    global latest_annotated_frame, current_fps, avg_latency, camera_running
    
    print("Opening webcam...")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam device.")
        camera_running = False
        return
        
    prev_frame_time = time.time()
    
    while camera_running:
        success, frame = cap.read()
        if not success:
            time.sleep(0.01)
            continue
            
        start_time = time.time()
        
        # Mirror frame horizontally for standard webcam experience
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        
        # 1. Face Detection
        blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)), 1.0, (300, 300), (104.0, 177.0, 123.0))
        detector_net.setInput(blob)
        detections = detector_net.forward()
        
        # 2. Process Detected Faces
        for i in range(detections.shape[2]):
            confidence = detections[0, 0, i, 2]
            if confidence > 0.5:  # Use a 50% threshold for detection
                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                x1, y1, x2, y2 = box.astype("int")
                
                # Crop face using aligned square crop
                face_img = get_cascade_style_square(frame, x1, y1, x2, y2)
                
                if face_img.size > 0:
                    # Check if webcam image capture is requested
                    global capture_requested, capture_label, capture_success, capture_error_msg
                    if capture_requested:
                        try:
                            save_dir = os.path.join("dataset_raw", capture_label)
                            os.makedirs(save_dir, exist_ok=True)
                            timestamp = int(time.time() * 1000)
                            img_name = f"webcam_{timestamp}.jpg"
                            save_path = os.path.join(save_dir, img_name)
                            
                            face_resized = cv2.resize(face_img, (96, 112))
                            cv2.imwrite(save_path, face_resized)
                            
                            capture_success = True
                            capture_requested = False
                        except Exception as e:
                            capture_error_msg = str(e)
                            capture_success = False
                            capture_requested = False

                if face_img.size > 0 and net is not None:
                    try:
                        face_pil = Image.fromarray(cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB))
                        img_tensor = transform(face_pil).unsqueeze(0).to(device)
                        
                        with torch.no_grad():
                            embedding = net(img_tensor)
                            weights = F.normalize(classifier.weight)
                            features = F.normalize(embedding)
                            logits = F.linear(features, weights)
                            score, predicted = torch.max(logits, 1)
                            score_val = score.item()
                        
                        # Apply identification and detection thresholds
                        if score_val >= current_id_threshold:
                            name = target_people[predicted.item()]
                            color = (46, 204, 113)  # Bright Green (RGB/BGR: 113, 204, 46)
                            add_log(name, score_val)
                        elif score_val >= current_det_threshold:
                            name = "Unknown Face"
                            color = (241, 196, 15)  # Bright Yellow (RGB/BGR: 15, 196, 241)
                            add_log("Unknown", score_val)
                        else:
                            name = "Noise"
                            color = (231, 76, 60)  # Bright Red
                            
                        label = f"{name} ({score_val:.2f})"
                    except Exception as e:
                        label = "Inference Error"
                        color = (127, 127, 127)
                else:
                    label = "Face"
                    color = (149, 165, 166)
                
                # Draw bounding box and label overlay on frame
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                # Bounding label background box
                cv2.rectangle(frame, (x1, y1 - 25), (x2, y1), color, -1)
                cv2.putText(frame, label, (x1 + 5, y1 - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        
        # Calculate latency
        end_time = time.time()
        latency = (end_time - start_time) * 1000.0  # ms
        avg_latency = 0.9 * avg_latency + 0.1 * latency if avg_latency > 0 else latency
        
        # Calculate FPS
        now = time.time()
        fps = 1.0 / (now - prev_frame_time)
        prev_frame_time = now
        current_fps = 0.9 * current_fps + 0.1 * fps if current_fps > 0 else fps
        
        # Encode to JPEG bytes
        ret, buffer = cv2.imencode('.jpg', frame)
        if ret:
            with frame_lock:
                latest_annotated_frame = buffer.tobytes()
                
        # Limit frame reader loop to ~60hz max to conserve CPU
        time.sleep(0.01)
        
    cap.release()

@app.route('/')
def index():
    """Main route serving the HTML dashboard."""
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    """MJPEG stream endpoint for display in the img tag."""
    def generate():
        while True:
            with frame_lock:
                frame = latest_annotated_frame
            if frame is not None:
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
            time.sleep(0.03)  # Stream at ~30 FPS
    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/get_config')
def get_config():
    """API endpoint to get current thresholds and available model checkpoints."""
    checkpoints = get_available_checkpoints()
    return jsonify({
        "id_threshold": round(current_id_threshold, 3),
        "det_threshold": round(current_det_threshold, 3),
        "checkpoints": [c['name'] for c in checkpoints],
        "current_checkpoint": current_checkpoint_name,
        "classes": target_people
    })

@app.route('/update_config', methods=['POST'])
def update_config():
    """API endpoint to dynamically change thresholds or load a different model checkpoint."""
    global current_id_threshold, current_det_threshold
    data = request.get_json() or {}
    
    if 'id_threshold' in data:
        current_id_threshold = float(data['id_threshold'])
    if 'det_threshold' in data:
        current_det_threshold = float(data['det_threshold'])
        
    if 'checkpoint' in data:
        ckpt_name = data['checkpoint']
        available = get_available_checkpoints()
        found = False
        for c in available:
            if c['name'] == ckpt_name:
                found = True
                success = load_model_from_checkpoint(c['full_path'])
                if not success:
                    return jsonify({"status": "error", "message": "Failed to load model weights."}), 500
                break
        if not found:
            return jsonify({"status": "error", "message": "Checkpoint not found."}), 400
            
    return jsonify({"status": "success"})

@app.route('/get_stats')
def get_stats():
    """API endpoint to retrieve the live recognition stats and recent logs."""
    with logs_lock:
        current_logs = list(logs)
    with stats_lock:
        current_stats = dict(session_stats)
    return jsonify({
        "fps": round(current_fps, 1),
        "latency": round(avg_latency, 1),
        "logs": current_logs,
        "stats": current_stats
    })

@app.route('/capture_frame', methods=['POST'])
def capture_frame():
    """API endpoint to trigger capturing and cropping of the next detected face."""
    global capture_requested, capture_label, capture_success, capture_error_msg
    data = request.get_json() or {}
    label = data.get('label', 'Lorenzo')
    
    capture_label = label
    capture_success = False
    capture_error_msg = ""
    capture_requested = True
    
    # Wait for background thread to capture (max 2 seconds)
    start_wait = time.time()
    while capture_requested and (time.time() - start_wait < 2.0):
        time.sleep(0.05)
        
    if capture_requested:
        capture_requested = False
        return jsonify({"status": "error", "message": "No face detected in webcam stream."}), 400
        
    if capture_success:
        return jsonify({"status": "success", "message": f"Cropped face saved for {label}."})
    else:
        return jsonify({"status": "error", "message": f"Failed to capture frame: {capture_error_msg}"}), 500

@app.route('/get_dataset_info')
def get_dataset_info():
    """API endpoint to check how many raw frames have been captured for a label."""
    label = request.args.get('label', 'Lorenzo')
    save_dir = os.path.join("dataset_raw", label)
    count = 0
    if os.path.exists(save_dir):
        count = len([f for f in os.listdir(save_dir) if f.endswith('.jpg')])
    return jsonify({"count": count})

@app.route('/start_training', methods=['POST'])
def start_training():
    """API endpoint to spawn the training process in the background."""
    global training_process
    if training_process is not None and training_process.poll() is None:
        return jsonify({"status": "error", "message": "Optimization is already in progress."}), 400
        
    log_path = "retrain.log"
    if os.path.exists(log_path):
        try:
            os.remove(log_path)
        except Exception:
            pass
            
    try:
        # Start retraining script in background, unbuffered python output
        with open(log_path, "w") as log_file:
            training_process = subprocess.Popen(
                ["python", "-u", "augment_and_train.py"],
                stdout=log_file,
                stderr=subprocess.STDOUT
            )
        return jsonify({"status": "success", "message": "Model optimization pipeline started."})
    except Exception as e:
        return jsonify({"status": "error", "message": f"Failed to start optimizer: {e}"}), 500

@app.route('/get_training_status')
def get_training_status():
    """API endpoint to poll the retraining status and log file output."""
    global training_process
    status = "idle"
    exit_code = None
    
    if training_process is not None:
        poll_val = training_process.poll()
        if poll_val is None:
            status = "running"
        else:
            status = "finished"
            exit_code = poll_val
            
    log_content = ""
    log_path = "retrain.log"
    if os.path.exists(log_path):
        try:
            with open(log_path, "r") as f:
                log_content = f.read()
        except Exception:
            log_content = "Failed to load log file."
            
    return jsonify({
        "status": status,
        "exit_code": exit_code,
        "logs": log_content
    })

if __name__ == '__main__':
    # Start the webcam capture and inference thread
    cap_thread = threading.Thread(target=video_capture_thread, daemon=True)
    cap_thread.start()
    
    try:
        # Run Flask server locally
        app.run(host='127.0.0.1', port=5000, debug=False)
    finally:
        camera_running = False
