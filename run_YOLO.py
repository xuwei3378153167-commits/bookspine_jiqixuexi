from ultralytics import YOLO


model = YOLO("D:/Documents/BookSpine_jiqixuexi/YOLO训练结果/yolo26n_书脊识别训练结果/weights/best.pt")
image_path = input("输入图片所在位置(example: D:/Documents/BookSpine_jiqixuexi/dataset/images/test \n D:/Documents/BookSpine_jiqixuexi/dataset_OCR/images):")
project_path = "D:/Documents/BookSpine_jiqixuexi/YOLO预测结果"
folder_name = input("将文件夹命名为：")

if __name__ == "__main__":
    print("YOLO running")
    model.predict(
        source=image_path,
        imgsz=1024,
        conf=0.5,
        project=project_path,
        name=folder_name, 
        save = True,
        save_crop = True,
        exist_ok = True
    )