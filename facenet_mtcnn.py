import cv2
import os
import numpy as np
import torch
from torchvision import transforms
from PIL import Image, ImageTk
import tkinter as tk
from datetime import datetime
from facenet_pytorch import MTCNN, InceptionResnetV1
from numpy.linalg import norm
import threading
import time

# -------------------------
# Global State & Setup
# -------------------------
APP_RUNNING = False
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

facenet_model = InceptionResnetV1(pretrained='vggface2').eval().to(device)
detector = MTCNN(device=device) 
known_dir = "known_faces"

preprocess_transform = transforms.Compose([
    transforms.Resize((160, 160)),
    transforms.ToTensor()
])

def cosine_similarity(a, b):
    return np.dot(a, b) / (norm(a) * norm(b))

# -------------------------
# Load Known Embeddings (GPU Integrated)
# -------------------------
def build_known_embeddings():
    known_embeddings, known_names = [], []
    if not os.path.exists(known_dir): return np.array([]), []
        
    for person_name in os.listdir(known_dir):
        person_path = os.path.join(known_dir, person_name)
        if not os.path.isdir(person_path): continue
        for filename in os.listdir(person_path):
            try:
                img = Image.open(os.path.join(person_path, filename)).convert('RGB')
                img_tensor = preprocess_transform(img).unsqueeze(0).to(device)
                with torch.no_grad():
                    emb = facenet_model(img_tensor).cpu().numpy().flatten()
                known_embeddings.append(emb)
                known_names.append(person_name)
            except Exception:
                continue
                
    if known_embeddings:
        return np.vstack(known_embeddings), known_names
    return np.array([]), []

known_embeddings, known_names = build_known_embeddings()
last_seen = {} # Tracks the last camera a person was spotted in (for movement tracking)
currently_seen = {} # {person_name: {cam_name: timestamp, ...}} for simultaneous tracking

# -------------------------
# Tkinter UI Initialization
# -------------------------
root = tk.Tk()
root.title("Smart CCTV Room - 3 Cameras (Threaded & GPU)")
root.geometry("1300x650")

frame1 = tk.Frame(root, width=400, height=300, bg="black"); frame1.grid(row=0, column=0, padx=5, pady=5); label1 = tk.Label(frame1, text="Camera 1: Starting...", fg="white", bg="black"); label1.pack(expand=True)
frame2 = tk.Frame(root, width=400, height=300, bg="black"); frame2.grid(row=0, column=1, padx=5, pady=5); label2 = tk.Label(frame2, text="Camera 2: Starting...", fg="white", bg="black"); label2.pack(expand=True)
frame3 = tk.Frame(root, width=400, height=300, bg="black"); frame3.grid(row=0, column=2, padx=5, pady=5); label3 = tk.Label(frame3, text="Camera 3: Starting...", fg="white", bg="black"); label3.pack(expand=True)

log_frame = tk.Frame(root); log_frame.grid(row=1, column=0, columnspan=3, padx=5, pady=10, sticky="nsew")
scrollbar = tk.Scrollbar(log_frame); scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
log_box = tk.Text(log_frame, height=10, width=130, bg="white", yscrollcommand=scrollbar.set); log_box.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
scrollbar.config(command=log_box.yview)

# -------------------------
# Global Log Function (Thread-Safe)
# -------------------------
def log_event(msg):
    """Schedules a log update safely in the main Tkinter thread."""
    global APP_RUNNING
    if not APP_RUNNING: return
        
    def update_log_box():
        timestamp = datetime.now().strftime("%H:%M:%S")
        log_box.insert(tk.END, f"[{timestamp}] {msg}\n")
        log_box.see(tk.END)
    
    root.after(0, update_log_box) 

# -------------------------
# Advanced Logging & Ambush Check Function
# -------------------------
def check_for_movement_and_ambush():
    global currently_seen
    now = time.time()
    
    # 1. Identify simultaneous sightings (Ambush Check)
    for person_name, sightings in currently_seen.items():
        # Clean up old sightings (use a 1-second window for 'simultaneous')
        valid_sightings = {cam: ts for cam, ts in sightings.items() if now - ts < 1.0}
        
        if len(valid_sightings) >= 2:
            cameras = sorted(valid_sightings.keys())
            cameras_str = " and ".join(cameras)
            log_event(f"🚨🚨 POSSIBLE AMBUSH: {person_name} spotted simultaneously in {cameras_str}!")
            
        # Update currently_seen, keeping only valid recent sightings
        currently_seen[person_name] = valid_sightings
    
    # Clean up people with no recent sightings
    currently_seen = {p: s for p, s in currently_seen.items() if s}
    
    # Schedule the next check
    if APP_RUNNING:
        root.after(1000, check_for_movement_and_ambush) # Check every 1 second

# -------------------------
# Camera Processing Thread Class
# -------------------------
class CameraThread(threading.Thread):
    def __init__(self, cap_source, cam_name, label_widget, detector, model, known_names, known_embeddings, device):
        super().__init__()
        self.cap_source = cap_source
        self.cam_name = cam_name
        self.label_widget = label_widget 
        self.detector = detector
        self.model = model
        self.known_names = known_names
        self.known_embeddings = known_embeddings
        self.device = device
        self.running = True
        self.frame = None
        self.frame_lock = threading.Lock()
        self.log_cooldown = {} # Cooldown for simple "spotted" logs
        self.is_connected = False
        
    def update_status(self, text, is_error=False):
        """Thread-safe update of the camera's status text."""
        color = "red" if is_error else "yellow"
        root.after(0, lambda: self.label_widget.config(text=text, fg=color, image=''))

    def run(self):
        self.update_status(f"{self.cam_name}: Connecting...", is_error=False)
        self.cap = cv2.VideoCapture(self.cap_source)
        if not isinstance(self.cap_source, str) or not (self.cap_source.startswith("http") or self.cap_source.endswith((".mp4", ".avi"))):
             self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1) 

        attempt_count = 0
        while not self.cap.isOpened() and self.running and attempt_count < 10:
             self.update_status(f"{self.cam_name}: Connection failed. Retrying ({attempt_count+1})...", is_error=True)
             time.sleep(2)
             self.cap = cv2.VideoCapture(self.cap_source)
             attempt_count += 1
        
        if not self.cap.isOpened():
             self.update_status(f"{self.cam_name}: FAILED TO OPEN.", is_error=True)
             self.running = False
             log_event(f"ERROR: {self.cam_name} failed to connect after multiple attempts.")
             return

        self.update_status(f"{self.cam_name}: Running Face Analysis...", is_error=False)
        self.is_connected = True
        log_event(f"{self.cam_name} successfully connected and analysis started.")

        frame_interval = 1 / 15.0 # Process ~15 frames/sec
        scale_factor = 0.5 

        while self.running:
            start_time = time.time()
            now = time.time()
            
            ret, frame = self.cap.read()
            
            if not ret:
                # Video loop/reconnect logic (as before)
                is_file = isinstance(self.cap_source, str) and self.cap_source.endswith((".mp4", ".avi"))
                if is_file:
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ret, frame = self.cap.read()
                    if not ret: time.sleep(0.5); continue
                else:
                    self.update_status(f"{self.cam_name}: Stream lost. Reconnecting...", is_error=True)
                    time.sleep(1); continue

            # --- Detection and Recognition ---
            small_frame = cv2.resize(frame, (0, 0), fx=scale_factor, fy=scale_factor) 
            rgb = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
            
            boxes, _ = self.detector.detect(rgb)
            
            if boxes is not None:
                for box in boxes:
                    x1, y1, x2, y2 = (box / scale_factor).astype(int) 
                    h, w, _ = frame.shape
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(w, x2), min(h, y2)
                    
                    face = frame[y1:y2, x1:x2]
                    if face.size == 0: continue

                    face_pil = Image.fromarray(cv2.cvtColor(face, cv2.COLOR_BGR2RGB))
                    img_tensor = preprocess_transform(face_pil).unsqueeze(0).to(self.device)
                    
                    with torch.no_grad():
                        emb = self.model(img_tensor).cpu().numpy().flatten() 

                    sims = [cosine_similarity(emb, k) for k in known_embeddings]
                    
                    name = "Unknown"
                    color = (0, 0, 255) 
                    if sims:
                        max_idx = np.argmax(sims)
                        if sims[max_idx] > 0.6: 
                            name = self.known_names[max_idx]
                            color = (0, 255, 0) 

                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, name, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

                    if name != "Unknown":
                        
                        # 1. LOGGING FOR MOVEMENT (checked against global last_seen)
                        if name not in self.log_cooldown or now - self.log_cooldown[name] > 5:
                            global last_seen
                            if name not in last_seen:
                                log_event(f"👤 SPOTTED: {name} detected in {self.cam_name}.")
                            elif last_seen[name] != self.cam_name:
                                # Log movement: cam1 -> cam2
                                log_event(f"➡️ MOVEMENT: {name} moved from {last_seen[name]} to {self.cam_name}.")
                            
                            # Update global movement trackers
                            last_seen[name] = self.cam_name
                            self.log_cooldown[name] = now
                            
                        # 2. TRACKER FOR AMBUSH (checked against global currently_seen)
                        global currently_seen
                        if name not in currently_seen:
                            currently_seen[name] = {}
                        currently_seen[name][self.cam_name] = now # Mark sighting time

            with self.frame_lock:
                self.frame = frame

            elapsed_time = time.time() - start_time
            sleep_time = frame_interval - elapsed_time
            if sleep_time > 0:
                time.sleep(sleep_time)

    def get_latest_frame(self):
        with self.frame_lock:
            return self.frame.copy() if self.frame is not None else None

    def stop(self):
        self.running = False
        if hasattr(self, 'cap') and self.cap.isOpened():
            self.cap.release()

# -------------------------
# Camera sources & Thread Management 
# -------------------------
caps_sources = [
    0,                                      # Local webcam
    "http://192.0.0.4:8080/video",          # IP cam 1
    "http://10.33.169.124:8080/video"      # IP cam 2 
]

camera_threads = []
labels = [label1, label2, label3]
for i, source in enumerate(caps_sources):
    thread = CameraThread(source, f"Camera{i+1}", labels[i], detector, facenet_model, known_names, known_embeddings, device)
    camera_threads.append(thread)

# -------------------------
# Update Loop and Execution Start
# -------------------------
def update():
    """Fetches the latest frame from each thread and updates the GUI."""
    
    def update_label(thread_index, label):
        frame_cap = camera_threads[thread_index].get_latest_frame()
        if frame_cap is not None:
            frame_cap = cv2.resize(frame_cap, (400, 300))
            img = cv2.cvtColor(frame_cap, cv2.COLOR_BGR2RGB)
            imgtk = ImageTk.PhotoImage(Image.fromarray(img))
            label.config(image=imgtk, text="") 
            label.image = imgtk
        elif camera_threads[thread_index].is_connected:
            pass # Keep previous frame/status
        

    update_label(0, label1)
    update_label(1, label2)
    update_label(2, label3)

    root.after(30, update) # ~33 FPS GUI refresh

def on_closing():
    global APP_RUNNING
    log_event("Application shutting down...")
    APP_RUNNING = False 
    
    for thread in camera_threads:
        thread.stop()
    
    cv2.destroyAllWindows()
    root.destroy()
    
root.protocol("WM_DELETE_WINDOW", on_closing)
log_event("Application initializing: Loading models and known faces...")

# Start all threads
for thread in camera_threads:
    thread.start()

# Set flag, start main GUI update loop, and start advanced logging check
APP_RUNNING = True 
update()
check_for_movement_and_ambush() # Start the periodic check for ambushes/movement
root.mainloop()
