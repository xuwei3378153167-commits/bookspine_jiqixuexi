from paddleocr import PaddleOCR

language = "ch"

TDmodel = "PP-OCRv6_medium_det"
TDmodel_dir = "D:/Documents/BookSpine_jiqixuexi/PP-OCRv6-medium/det"

TRmodel = "PP-OCRv6_medium_rec"
TRmodel_dir = "D:/Documents/BookSpine_jiqixuexi/PP-OCRv6-medium/rec"

TOmodel = "PP-LCNet_x1_0_textline_ori"
TOmodel_dir = "D:/Documents/BookSpine_jiqixuexi/PP-OCRv6-medium/ori"

choosed_device = "gpu:0"
result_dir = "D:/Documents/BookSpine_jiqixuexi/OCR_output/results.txt"
image_dir = "D:/Documents/BookSpine_jiqixuexi/YOLO预测结果/yolo26n_书脊识别预测结果/crops/spine"

if __name__ == "__main__":
    print("OCR running")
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

    results = ocr.predict(image_dir)
    with open(result_dir, "w", encoding = "utf-8") as file:
        file.write("识别结果如下：\n")
        file.write("=====================================\n")
        file.write("\n")
        for result in results:
            file.write("图片地址：" + result["input_path"] + "\t")
            print("图片地址:" + result["input_path"] + "\t")
            file.write("识别结果：")
            for text in result["rec_texts"]:
                file.write(text + " ")
                print("识别结果:" + text + "\n")
            file.write("\n")
