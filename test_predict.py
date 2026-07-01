from ultralytics import YOLO

# Load model
model = YOLO("best.pt")

# Prediksi gambar
results = model.predict(
    source="images/scratch.jpg",
    save=True,
    conf=0.25
)

print("\nPrediksi selesai!")
print("Hasil disimpan di folder:")
print("runs/detect/predict")