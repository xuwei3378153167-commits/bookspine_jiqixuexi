import os   ###
import sys   ###
from importlib.metadata import distribution ###

language = "ch"

TDmodel = "PP-OCRv6_medium_det"
TDmodel_dir = "D:/Documents/BookSpine_jiqixuexi/PP-OCRv6-medium/det"

TRmodel = "PP-OCRv6_medium_rec"
TRmodel_dir = "D:/Documents/BookSpine_jiqixuexi/PP-OCRv6-medium/rec"

TOmodel = "PP-LCNet_x1_0_textline_ori"
TOmodel_dir = "D:/Documents/BookSpine_jiqixuexi/PP-OCRv6-medium/ori"

choosed_device = "gpu:0"

original_txt_name = input("原图识别结果保存在(example:origin.txt)：")
txt_name = input("裁切后图片结果保存在(example:crops.txt)：")
result_dir = ["D:/Documents/BookSpine_jiqixuexi/OCR_output/" + original_txt_name, 
              "D:/Documents/BookSpine_jiqixuexi/OCR_output/" + txt_name]

original_folder_name = input("输入原图文件夹地址(example:D:/Documents/BookSpine_jiqixuexi/dataset_OCR/images)：")
folder_name = input("输入YOLO预测结果内文件夹名称(example:yolo26n_书脊识别预测结果)：")
image_dir = [original_folder_name, 
             "D:/Documents/BookSpine_jiqixuexi/YOLO预测结果/" + folder_name + "/crops/spine"]

if __name__ == "__main__":
    if sys.platform == "win32" and choosed_device.startswith("gpu"):   ###
        # ModelScope 会尝试导入 PyTorch，导致两套 cuDNN 在 OCR 进程中冲突。   ###
        sys.modules["torch"] = None   ###
        cuda_dir = distribution("nvidia-cublas").locate_file("nvidia/cu13/bin/x86_64")   ###
        cuda_dll_search = os.add_dll_directory(str(cuda_dir))   ###

    from paddleocr import PaddleOCR

    print("OCR(原图识别) running")
    ocr = PaddleOCR(
        text_detection_model_name = TDmodel,
        text_detection_model_dir = TDmodel_dir,
        text_recognition_model_name = TRmodel,
        text_recognition_model_dir = TRmodel_dir,
        textline_orientation_model_name = TOmodel,
        textline_orientation_model_dir = TOmodel_dir,
        device = choosed_device,

        use_doc_orientation_classify = False,
        use_doc_unwarping = False,
        use_textline_orientation = True
    )

    results = ocr.predict(image_dir[0])
    with open(result_dir[0], "w", encoding = "utf-8") as file:
        for result in results:
            print("图片地址:" + result["input_path"] + "\t")
            for text in result["rec_texts"]:
                file.write(text + "\n")
                print(text + " ")
            file.write("\n")

    print("OCR(裁切后图片) running")
    ocr = PaddleOCR(
        text_detection_model_name = TDmodel,
        text_detection_model_dir = TDmodel_dir,
        text_recognition_model_name = TRmodel,
        text_recognition_model_dir = TRmodel_dir,
        textline_orientation_model_name = TOmodel,
        textline_orientation_model_dir = TOmodel_dir,
        device = choosed_device,

        use_doc_orientation_classify = False,
        use_doc_unwarping = False,
        use_textline_orientation = True
    )

    results = ocr.predict(image_dir[1])
    with open(result_dir[1], "w", encoding = "utf-8") as file:
        for result in results:
            print("图片地址:" + result["input_path"] + "\t")
            for text in result["rec_texts"]:
                file.write(text + "\n")
                print(text + " ")
            file.write("\n")