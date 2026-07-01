from ultralytics import YOLO

print("=" * 50)
print("Loading model...")
print("=" * 50)

model = YOLO("best.pt")

print()
print("Model berhasil dimuat!")
print()
print(model.names)