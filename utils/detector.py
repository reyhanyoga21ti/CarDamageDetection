from ultralytics import YOLO
import os
import shutil


MODEL_PATH = "best.pt"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("best.pt tidak ditemukan")

model = YOLO(MODEL_PATH)


def detect(image_path):

    results = model.predict(
        source=image_path,
        conf=0.25,
        save=True,
        project="static/results",
        name="predict",
        exist_ok=True
    )

    filename = os.path.basename(image_path)

    saved_dir = results[0].save_dir

    source = os.path.join(saved_dir, filename)

    destination = os.path.join(
        "static",
        "results",
        "predict",
        filename
    )

    os.makedirs(os.path.dirname(destination), exist_ok=True)

    shutil.copy(source, destination)

    detections = []

    for box in results[0].boxes:

        class_id = int(box.cls[0])
        confidence = float(box.conf[0])
        class_name = model.names[class_id]

        detections.append({
            "class": class_name,
            "confidence": round(confidence * 100, 2)
        })

    return {
        "image": "results/predict/" + filename,
        "detections": detections
    }