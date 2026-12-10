import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path,
                        default=ROOT / "YOLO预测结果/yolo26n_书脊识别预测结果/crops/spine")
    parser.add_argument("--output", type=Path, default=ROOT / "OCR_output/results.txt")
    parser.add_argument("--models", type=Path, default=ROOT / "PP-OCRv6-medium")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    # Keep CUDA 13 DLLs scoped to the OCR process, outside the PyTorch environment.
    nvidia = Path(sys.prefix) / "Lib/site-packages/nvidia"
    dll_dirs = [nvidia / "cu13/bin/x86_64", nvidia / "cudnn/bin"]
    os.environ["PATH"] = os.pathsep.join([*(str(p) for p in dll_dirs if p.is_dir()), os.environ["PATH"]])
    dll_handles = [os.add_dll_directory(str(p)) for p in dll_dirs if p.is_dir()]
    import paddle
    from paddleocr import PaddleOCR

    if args.check:
        paddle.set_device("gpu:0")
        assert paddle.ones([2]).numpy().tolist() == [1.0, 1.0], "Paddle GPU check failed"
        print("Paddle GPU ready.")
        raise SystemExit(0)

    models = {}
    for key, name, folder in (
        ("text_detection", "PP-OCRv6_medium_det", "det"),
        ("text_recognition", "PP-OCRv6_medium_rec", "rec"),
        ("textline_orientation", "PP-LCNet_x1_0_textline_ori", "ori"),
    ):
        models[f"{key}_model_name"] = name
        if (args.models / folder).is_dir():
            models[f"{key}_model_dir"] = str(args.models / folder)
    ocr = PaddleOCR(**models, device="gpu:0", use_doc_orientation_classify=False,
                    use_doc_unwarping=False, use_textline_orientation=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as file:
        for result in ocr.predict(str(args.source)):
            line = f'{result["input_path"]}\t{" ".join(result["rec_texts"])}'
            print(line)
            file.write(line + "\n")
