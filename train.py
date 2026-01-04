from ultralytics import YOLO

# # Load a COCO-pretrained YOLOv8n model
# model = YOLO("yolov8n.pt")

# # Display model information (optional)
# model.info()

# # Train the model on the COCO8 example dataset for 100 epochs
# results = model.train(
#     data="/Users/camgham/Documents/first_dataset_yolo/first_data.yaml",
#     epochs=100,
#     imgsz=640,
#     batch=16,
#     device="mps"
# )


# SECOND TRAIN
# Load a COCO-pretrained YOLOv8n model
# model = YOLO("/Users/camgham/Documents/repos/VideoToFrames/runs/detect/train3/weights/best.pt")

# # Display model information (optional)
# model.info()

# # Train the model on the COCO8 example dataset for 100 epochs
# results = model.train(
#     data="/Users/camgham/Documents/second_dataset_yolo/second_data.yaml",
#     project="runs2/detect",
#     epochs=100,
#     imgsz=640,
#     batch=16,
#     device="mps"
# )



# THIRD TRAIN on small model - same data (includes obscureved ball annoations)
model = YOLO("yolov8s.pt")# Display model information (optional)
model.info()

results = model.train(
    data="/Users/camgham/Documents/third_dataset_yolo/third_data.yaml",
    project="runs4/detect",
    epochs=100,
    imgsz=640,
    batch=16,
    mosaic=1.0,
    close_mosaic=10,
    degrees=0,
    perspective=0,
    mixup=0,
    device="mps"
)