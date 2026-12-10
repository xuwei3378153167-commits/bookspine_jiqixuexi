from ultralytics import YOLO

model = YOLO("D:/Documents/BookSpine_jiqixuexi/weights/yolo26n.pt")
data_path = "D:/Documents/BookSpine_jiqixuexi/data.yaml"
project_path = "D:/Documents/BookSpine_jiqixuexi/YOLO训练结果"
folder_name = "yolo26n_书脊识别训练结果"

if __name__ == "__main__":
    print("YOLO training")
    model.train(
        data=data_path,
        epochs=100,
        imgsz=1024,
        batch=2,
        device=0,
        project=project_path,
        name=folder_name,
        exist_ok=True
    )