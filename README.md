# 🎯 Object Detection with YOLOv8

A simple, beginner-friendly object detection project using a **pre-trained YOLOv8 model**.
No training needed — works out of the box!

---

## 📦 Setup (one time)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the app
python detect.py
```

> The YOLOv8 model (~6MB) downloads automatically on first run.

---

## 🚀 How to Use

### Option A — Web UI (Recommended)
```bash
python detect.py
```
Opens a browser UI at `http://localhost:7860` where you can:
- Upload an **image** and detect objects
- Use your **webcam** to capture and detect
- Upload an **MP4 video** and process every frame

### Option B — Live Webcam (OpenCV window)
```bash
python detect.py --webcam
```
Opens a real-time detection window using your webcam.
Press **Q** to quit.

### Option C — Custom confidence level
```bash
python detect.py --webcam --conf 0.4
```

---

## 🎨 What it detects

YOLOv8 is pre-trained on the **COCO dataset** — 80 common object classes:

| Category   | Examples                              |
|------------|---------------------------------------|
| People     | person                                |
| Vehicles   | car, bus, truck, motorcycle, bicycle  |
| Animals    | dog, cat, bird, horse, cow            |
| Household  | chair, couch, TV, laptop, phone       |
| Food       | apple, banana, pizza, sandwich        |
| + many more| bottle, book, clock, toothbrush...    |

---

## 🧠 How it works

```
Image / Video / Webcam Frame
         ↓
   YOLOv8 Model (pre-trained)
         ↓
   Detects objects + bounding boxes + confidence scores
         ↓
   Draws labels on frame → shows result
```

---

## ⚙️ Model Options

In `detect.py`, you can change the model size:

| Model         | Size  | Speed  | Accuracy |
|---------------|-------|--------|----------|
| `yolov8n.pt`  | ~6MB  | ⚡⚡⚡   | Good     |
| `yolov8s.pt`  | ~22MB | ⚡⚡    | Better   |
| `yolov8m.pt`  | ~50MB | ⚡     | Best     |

Change this line in `detect.py`:
```python
model = YOLO("yolov8n.pt")  # ← change to yolov8s.pt for better accuracy
```

---

## 📁 Project Structure

```
object_detection/
├── detect.py          # Main script (all logic here)
├── requirements.txt   # Python dependencies
└── README.md          # This file
```
