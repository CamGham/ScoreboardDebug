from ultralytics import YOLO


model = YOLO("/Users/camgham/Documents/repos/VideoToFrames/runs4/detect/train2/weights/best.pt")


model.export(format="coreml", nms=True, name="best5")