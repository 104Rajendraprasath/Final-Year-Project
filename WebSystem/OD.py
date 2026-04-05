import base64
import os
import threading
import cv2
import requests
import torch
import json
import subprocess
import time
from flask import Flask, render_template, request, jsonify
from transformers import pipeline
from PIL import Image
from simple_salesforce import Salesforce
from datetime import datetime
from collections import deque, Counter

app = Flask(__name__)

# --- CONFIGURATION ---
UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# 1. LOCAL PATHS

OBJECT_MODEL_PATH = "/media/rajendraprasath-m/New Volume/Projects/Final Year Project/WebSystem/Models/owl_vit_final_model"
SF_LOGIN_URL="https://uce3-dev-ed.develop.my.salesforce.com/services/oauth2/token"

# Camera Setup
CAMERAS = {
    "cam1": {"id": 1, "location": "Rockfort Temple Entrance", "lat": 10.8271, "lng": 78.6970},
    "cam2": {"id": 2, "location": "Central Bus Stand", "lat": 10.7933, "lng": 78.6811},
    "cam3": {"id": 3, "location": "Chathiram Bus Stand", "lat": 10.8296, "lng": 78.6917},
    "cam4": {"id": 4, "location": "Srirangam Temple - North Tower", "lat": 10.8647, "lng": 78.6902},
    "cam5": {"id": 5, "location": "Anna Nagar Main Road", "lat": 10.8030, "lng": 78.6900}
}


# --- LOAD OBJECT DETECTION MODEL ---
from transformers import OwlViTProcessor, OwlViTForObjectDetection

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[INFO] Using device: {device}")

try:
    print(f"[INFO] Loading local OWL-ViT model from: {OBJECT_MODEL_PATH}...")

    processor = OwlViTProcessor.from_pretrained(OBJECT_MODEL_PATH, local_files_only=True)
    model = OwlViTForObjectDetection.from_pretrained(OBJECT_MODEL_PATH, local_files_only=True)

    model.to(device)
    model.eval()

    print("[SUCCESS] OWL-ViT Engine Ready.")

except Exception as e:
    print(f"[CRITICAL ERROR] Setup failed: {e}")

# --- SALESFORCE CONNECTOR ---
def send_to_salesforce(camera_id, location, weapons_found,video_path):
    try:
        print("[SALESFORCE] Authenticating with OAuth...")

        payload = {
            "grant_type": "client_credentials",
            "client_id":os.getenv("SF_CONSUMER_KEY"),
            "client_secret":os.getenv("SF_CONSUMER_SECRET")
          }

        auth_response = requests.post(SF_LOGIN_URL, data=payload)
        

        auth_data = auth_response.json()
        

        access_token = auth_data["access_token"]
        instance_url = auth_data["instance_url"]

        sf = Salesforce(instance_url=instance_url, session_id=access_token)
        with open(video_path, "rb") as f:
            encoded_video = base64.b64encode(f.read()).decode('utf-8')

        content_version = sf.ContentVersion.create({
            'Title': f'Evidence_{camera_id}_{datetime.now().strftime("%H%M%S")}',
            'PathOnClient': 'evidence.mp4',
            'VersionData': encoded_video,
            'IsMajorVersion': True
        })
        camera_info = CAMERAS.get(camera_id, {"location": "Unknown"})
        video_version_id = content_version['id']
            # Create record in Salesforce
        sf.Security_Alert__c.create({
                'Camera_ID__c': camera_id,
                'Location__c': location,
                # Flag as high priority for object sightings
                'Status__c': 'New',
                'Threat_Type__c': f"LETHAL WEAPON DETECTED: {weapons_found}",
                'Video_ID__c': video_version_id
            })
        print(f"[SUCCESS] Salesforce Weapon Alert Dispatched for {camera_id}.")
        return True
    except Exception as e:
        print(f"[SALESFORCE ERROR] {e}")
    return False

# --- OBJECT ANALYSIS ENGINE ---
# -------- MAIN FUNCTION --------
def analyze_video_objects(video_path):
    cap = cv2.VideoCapture(video_path)

    FRAME_SKIP = 15
    INPUT_SIZE = 384

    # Temporal buffer
    PRED_BUFFER_SIZE = 20
    prediction_buffer = deque(maxlen=PRED_BUFFER_SIZE)

    # Labels
    labels = [[
        "a person holding a knife",
        "a person holding a gun",
        "a person attacking with a weapon",
        "a person with no weapon",
        "a person holding a machete",
        "a person holding a stick",
        "a person holding a metal rod",
        "a person holding a long weapon",
        "a person holding a sharp blade",
        "a person holding a kitchen knife",
        "a person holding a pistol"
    ]]

    weapon_keywords = ["knife", "gun", "weapon", "machete", "pistol", "rifle", "rod", "stick"]

    frame_count = 0

    print("[INFO] OWL-ViT Detection Started...")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1

        if frame_count % FRAME_SKIP != 0:
            continue

        # -------- PREPROCESS --------
        resized = cv2.resize(frame, (INPUT_SIZE, INPUT_SIZE))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)

        inputs = processor(text=labels, images=image, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}

        # -------- INFERENCE --------
        with torch.no_grad():
            outputs = model(**inputs)

        target_sizes = torch.tensor([image.size[::-1]]).to(device)

        results = processor.post_process_object_detection(
            outputs=outputs,
            target_sizes=target_sizes,
            threshold=0.25
        )[0]

        h, w, _ = frame.shape

        frame_predictions = []

        # -------- PROCESS DETECTIONS --------
        for score, label, box in zip(results["scores"], results["labels"], results["boxes"]):
            score = score.item()
            label_name = labels[0][label]

            if score < 0.25:
                continue

            if "no weapon" in label_name.lower():
                continue

            # Only consider weapon-related labels
            if not any(word in label_name.lower() for word in weapon_keywords):
                continue

            print(f"{label_name}: {score:.2f}")

            frame_predictions.append(label_name)

        # -------- TEMPORAL BUFFER --------
        if frame_predictions:
            prediction_buffer.extend(frame_predictions)

        # -------- STABLE DECISION --------
        if len(prediction_buffer) == PRED_BUFFER_SIZE:
            counter = Counter(prediction_buffer)
            most_common_label, freq = counter.most_common(1)[0]

            confidence = freq / PRED_BUFFER_SIZE

            print(f"[STABLE] {most_common_label} ({confidence:.2f})")

            # 🚨 FINAL ALERT CONDITION
            if confidence > 0.6:
                cap.release()
                print(f"[FINAL DETECTION] {most_common_label}")
                return [most_common_label]

    cap.release()

    print("[INFO] No stable weapon detected.")
    return []

# --- ROUTES ---
@app.route('/')
def index():
    return render_template('indexOD.html', cameras=CAMERAS)

@app.route('/process_feed', methods=['POST'])
def process_feed():
    start_time = time.time()
    file = request.files['video']
    camera_key = request.form['camera_id']
    
    # Ensure absolute path for stability
    upload_dir = os.path.join(os.getcwd(), 'uploads')
    if not os.path.exists(upload_dir): os.makedirs(upload_dir)
    
    filepath = os.path.join(upload_dir, file.filename)
    file.save(filepath)

    print(f"[INFO] Object Detection sequence started for {camera_key}...")
    
    # Run the extracted working logic
    weapons = analyze_video_objects(filepath)
    
    # Clean up


    camera_info = CAMERAS.get(camera_key, {"location": "Unknown"})
    
    if weapons:
        status = "ALERT"
        weapons_str = ", ".join(weapons)
        message = f"WEAPON DETECTED: {weapons_str}"
        # Trigger Salesforce Cloud Alert (Async/Threaded)
        # Note: We send 0.99 as confidence for object detection alerts
        thread = threading.Thread(target=send_to_salesforce, args=(
            camera_key, camera_info['location'], message,filepath
        ))
        thread.start()
    else:
        status = "SAFE"
        weapons_str = "NONE"
        message = "No Weapons Found"

    print(f"[INFO] Finished. Result: {status} | Objects: {weapons_str}")
    # if os.path.exists(filepath):
    #     os.remove(filepath)
    return jsonify({
        "status": status,
        "weapons": weapons_str,
        "message": message,
        "location": camera_info['location'],
        "confidence": "Object Match",
        "camera_id": camera_key
    })
 

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)