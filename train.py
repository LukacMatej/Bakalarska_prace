# from ultralytics import YOLO

# # Load a model
# # model = YOLO("yolo11n.yaml")  # build a new model from YAML
# model = YOLO("yolo11n-cls.pt")  # load a pretrained model (recommended for training)
# # model = YOLO("yolo11n.yaml").load("yolo11n.pt")  # build from YAML and transfer weights

# # Train the model
# # results = model.train(data="coco8.yaml", epochs=100, imgsz=640)

# results = model.train(data="data.yaml", epochs=100, imgsz=32)
from ultralytics import YOLO

# Load a model
model = YOLO("yolo11n-cls.pt")  # load a pretrained model (recommended for training)

# Train the model
results = model.train(data="mnist", epochs=100, imgsz=32)