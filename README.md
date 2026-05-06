# AI-Based Violence Detection and Alert Management System

## Project Overview

This repository contains a final-year project that builds an AI-powered surveillance system for violence and weapon detection using video data. It combines action recognition, object detection, and alert management to detect violent events and weapon threats, then dispatches alerts to a connected Salesforce incident management flow.

Key components:
- Video-based violence classification using CNN+LSTM and ViT models
- Object detection for weapon and threat recognition with OWL-ViT and YOLO
- Flask-based web interface for uploading video streams and receiving real-time alerts
- Salesforce integration for security alert logging and evidence upload
- Model optimization and deployment artifacts for practical use

## Features

- Violence / non-violence video classification
- Hybrid threat detection using action recognition + object detection
- Weapon identification in video streams
- Edge-ready model optimization and quantization experiments
- Upload and playback interface for multiple camera feeds
- Salesforce alert creation with attached evidence videos

## Repository Structure

- `Data/` - Dataset folders, extracted frames, EDA materials, and video collections
- `Model/` - Trained models, quantized/pruned checkpoints, and export artifacts
- `WebSystem/` - Web application code, templates, and model integration
- `SecurityControl/` - Additional support project files for security workflows
- `*.ipynb` - Notebooks for model training, evaluation, optimization, and prototype experiments
- `Project Working Video.webm` - Demonstration of the system in action

## Important Files

- `Final_CNN+LSTM_Model.ipynb` - CNN + LSTM model pipeline for violence detection
- `Final_ViT_Model.ipynb` - Vision Transformer (ViT) model training and evaluation
- `Final_OWL-ViT.ipynb` - OWL-ViT object detection prototype for weapon detection
- `Model_Optimization_OWL.ipynb` - OWL-ViT optimization, quantization, and pruning
- `Model_Optimization_ViT.ipynb` - ViT optimization and model size reduction
- `OWLViTModelEval.ipynb` / `ViTModelEval.ipynb` - Model evaluation notebooks
- `WebSystem/AD.py` - Flask app for action-based violence detection
- `WebSystem/OD.py` - Flask app for OWL-ViT-based weapon/object detection
- `WebSystem/ADOD.py` - Combined action + object detection hybrid pipeline

## Dataset

The dataset is organized under `Data/` and includes:
- `Data/Video/` - source videos for training and evaluation
- `Data/Video/Extracted_Frames/` - video frames extracted for model training
- `Data/EDA/` - exploratory data analysis samples and visualizations
- `Data/Images/` - image-based evidence and example scenes

The violence classification models use two label groups:
- `Violence`
- `NonViolence`

## Model Artifacts

Available model checkpoints and final outputs include:
- `Model/My_CNN_LSTM_Model.h5` - trained CNN+LSTM violence model
- `Model/vit_final_model/` - fine-tuned Vision Transformer model folder
- `Model/owl_vit_model/` / `Model/owl_vit_final_model/` - OWL-ViT object detection models
- `Model/yolo_weapon_model_fine.pt` - YOLO-based weapon detection model
- Quantized / pruned models for smaller deployment size

## Installation

1. Create a Python virtual environment:
```bash
python3 -m venv venv
source venv/bin/activate
```
2. Install required packages:
```bash
pip install flask torch torchvision transformers ultralytics python-dotenv opencv-python Pillow simple-salesforce requests
```

> Note: If you use a GPU, install the corresponding `torch` package from the official PyTorch site.

3. Create a `.env` file in `WebSystem/` with Salesforce credentials:
```text
SF_CONSUMER_KEY=your_salesforce_client_id
SF_CONSUMER_SECRET=your_salesforce_client_secret
```

## Running the Web App

Use one of the Flask apps in `WebSystem/`:

- `AD.py` for violence-only detection
- `OD.py` for object/weapon detection
- `ADOD.py` for combined action + object detection

Example:
```bash
cd "WebSystem"
python ADOD.py
```

Then open the app in your browser at:

```text
http://127.0.0.1:5000
```

## Usage Notes

- Update model paths in the Flask scripts before running if your local paths differ.
- Ensure `Data/` and `Model/` folders are accessible and contain the required files.
- Use the uploaded video interface to test camera feeds and review alert outputs.
- The app sends Salesforce alerts only if valid Salesforce credentials are configured.

## Development and Experimentation

To reproduce or extend the research:
- Prepare the training dataset under `Data/Video/Dataset`
- Extract frames using `Final_CNN+LSTM_Model.ipynb`
- Train the CNN+LSTM and ViT models from the notebook pipelines
- Evaluate using the dedicated model evaluation notebooks
- Optimize object detectors with `Model_Optimization_OWL.ipynb`

## Demonstration

A project demo is included as `Project Working Video.webm`.

## Credits

Developed as a final-year project for intelligent surveillance and alert management, combining computer vision, deep learning, and cloud-based alert workflows.

---

If you want to improve this repository further, add a `requirements.txt` file and include example commands for each notebook or script entrypoint.
