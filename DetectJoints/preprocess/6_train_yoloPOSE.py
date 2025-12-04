from ultralytics import YOLO

data_path = "/home/nadeen/simple_dataset/robot_pose.yaml"

model = YOLO("yolov8n-pose.pt")

results = model.train(
    data=data_path,
    epochs=1000,
    imgsz=640,
    batch=8,
    name="robot_pose_train",
    fliplr=0.0, 
    flipud=0.0, 
    hsv_h=0, 
    hsv_s=0, 
    hsv_v=0,
    mosaic=0, 
    copy_paste=0.0
)