from ultralytics import YOLO
import os
import shutil


model = YOLO("best.pt")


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


    # lokasi hasil YOLO
    saved_dir = results[0].save_dir


    source = os.path.join(
        saved_dir,
        filename
    )


    # lokasi Flask
    destination = os.path.join(
        "static",
        "results",
        "predict",
        filename
    )


    os.makedirs(
        os.path.dirname(destination),
        exist_ok=True
    )


    shutil.copy(
        source,
        destination
    )


    # ambil hasil deteksi
    detections = []


    boxes = results[0].boxes


    for box in boxes:

        class_id = int(
            box.cls[0]
        )

        confidence = float(
            box.conf[0]
        )


        class_name = model.names[class_id]


        detections.append({

            "class": class_name,

            "confidence": round(
                confidence * 100,
                2
            )

        })


    return {

        "image": "results/predict/" + filename,

        "detections": detections

    }