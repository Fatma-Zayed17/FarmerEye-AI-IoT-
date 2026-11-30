# FarmerEye: AI Plant Disease Detection on a Raspberry Pi

Graduation project (AI Engineering, King Salman International University). A CNN classifies leaf images into 25 crop disease and healthy classes, and a Raspberry Pi camera streams frames and detections in real time.

## What is in this repo
| File | Purpose |
|---|---|
| `code_ai_&_Data.ipynb`, `app.py` | Training and evaluation: data checks, augmentation, CNN, fine-tuning, confusion matrix, error analysis |
| `plant_disease_model_final.h5`, `fine_tuned_model.h5` | Trained Keras models |
| `Real-Time Detection.py` | Runs the model on Pi camera frames and sends detections over a WebSocket |
| `combined_detection_stream.py` | Video stream and detection in one WebSocket server, with client registration and ping handling |
| `raspberry_pi_camera_stream.py` | Camera-only frame streaming over a WebSocket |
| `plant disease.xlsx` | Treatment information per disease (English and Arabic) shown with each detection |

## Model
- Input 224x224 RGB, CNN built with Keras, augmentation (rotation, shifts), early stopping and learning-rate reduction.
- 25 classes: cotton (aphids, army worm, bacterial blight, curl virus, fusarium wilt, powdery mildew, target spot, healthy), tomato, potato, pepper bell and strawberry diseases, and healthy leaves.
- Data split: 25,456 train, 6,365 validation, 7,955 test images (stratified).
- Images come from the PlantVillage colour set plus cotton disease images. The image folders are not included.

## Results
Test accuracy in the notebook: **97.95%** on the 7,955 held-out images (weighted F1 0.98).

## How to run
Training: open the notebook, set `data_dir` to your image folder, run all cells.

On the Raspberry Pi (Picamera2 required):
```bash
pip install tensorflow opencv-python pandas openpyxl websockets
python combined_detection_stream.py
```
Edit `MODEL_PATH` and the treatment file path at the top of the script first.

## Tools
Python, TensorFlow/Keras, OpenCV, pandas, WebSockets, Raspberry Pi with Picamera2.
