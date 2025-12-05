from ultralytics import YOLO

# Load the YOLO model as a classifier
model = YOLO("best_classify.pt", task="classify")

# Export the model to ONNX format (classification task)
model.export(format="onnx")  # creates 'best_classify.onnx'

# Load the exported ONNX model as a classifier
onnx_model = YOLO("best_classify.onnx", task="classify")