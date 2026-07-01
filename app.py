from flask import Flask, render_template, request
from utils.detector import detect
import os
from werkzeug.utils import secure_filename


app = Flask(__name__)


UPLOAD_FOLDER = "static/uploads"

os.makedirs(
    UPLOAD_FOLDER,
    exist_ok=True
)



@app.route("/")
def home():

    return render_template(
        "index.html"
    )



@app.route("/predict", methods=["POST"])
def predict():


    if "image" not in request.files:

        return render_template(
            "index.html"
        )



    image = request.files["image"]



    if image.filename == "":

        return render_template(
            "index.html"
        )



    filename = secure_filename(
        image.filename
    )



    filepath = os.path.join(
        UPLOAD_FOLDER,
        filename
    )



    image.save(filepath)



    print("=" * 50)
    print("Image saved:", filepath)
    print("=" * 50)



    # menjalankan YOLO
    result = detect(filepath)



    return render_template(

        "index.html",

        result_image=result["image"],

        detections=result["detections"]

    )




if __name__ == "__main__":


    app.run(
        debug=True
    )