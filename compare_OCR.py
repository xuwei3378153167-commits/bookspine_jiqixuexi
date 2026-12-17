import argparse
import csv
import json
import os
from importlib.metadata import distribution
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unicodedata


ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "dataset_OCR"
MODELS = ROOT / "PP-OCRv6-medium"
WEIGHTS = ROOT / "YOLO训练结果" / "yolo26n_书脊识别训练结果" / "weights" / "best.pt"
DEFAULT_OUTPUT = ROOT / "OCR_output" / "ocr_comparison.csv"


def normalize(text):
    return "".join(unicodedata.normalize("NFKC", text).split())


def edit_distance(reference, prediction):
    if len(prediction) > len(reference):
        reference, prediction = prediction, reference
    previous = list(range(len(prediction) + 1))
    for row, ref_char in enumerate(reference, 1):
        current = [row]
        for column, pred_char in enumerate(prediction, 1):
            current.append(min(
                previous[column] + 1,
                current[-1] + 1,
                previous[column - 1] + (ref_char != pred_char),
            ))
        previous = current
    return previous[-1]


def center_x(box):
    return (box[0] + box[2]) / 2


def overlap_area(a, b):
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return width * height


def detect(work_dir):
    from ultralytics import YOLO
    from ultralytics.utils.plotting import save_one_box

    image_names = json.loads((work_dir / "images.json").read_text(encoding="utf-8"))
    model = YOLO(str(WEIGHTS))
    detections = {}
    for name in image_names:
        image = DATASET / "images" / name
        result = model.predict(str(image), imgsz=1024, conf=0.25, device=0, verbose=False)[0]
        boxes = sorted(result.boxes.xyxy.cpu().tolist(), key=center_x)
        crops = []
        for index, box in enumerate(boxes, 1):
            crop = work_dir / "crops" / image.stem / f"{index:03}.jpg"
            save_one_box(box, result.orig_img, file=crop, BGR=True)
            crops.append({"box": box, "path": str(crop)})
        detections[name] = crops
    (work_dir / "detections.json").write_text(
        json.dumps(detections, ensure_ascii=False), encoding="utf-8"
    )


def read_text_blocks(ocr, image):
    result, = ocr.predict(str(image))
    return list(zip(result["rec_boxes"].tolist(), result["rec_texts"], strict=True))


def read_top_to_bottom(blocks):
    return " ".join(text for _, text in sorted(blocks, key=lambda item: (item[0][1], item[0][0])))


def read_original(ocr, image, crops):
    boxes = [crop["box"] for crop in crops]
    groups = [[] for _ in boxes]
    unassigned = []
    for box, text in read_text_blocks(ocr, image):
        areas = [overlap_area(box, spine_box) for spine_box in boxes]
        group = max(range(len(areas)), key=areas.__getitem__, default=None)
        if group is not None and areas[group] > 0:
            groups[group].append((box, text))
        else:
            unassigned.append((center_x(box), text))

    # 原图中超出 YOLO 框的文字仍参与计分。
    ordered = [(center_x(box), read_top_to_bottom(group)) for box, group in zip(boxes, groups)]
    ordered.extend(unassigned)
    return " ".join(text for _, text in sorted(ordered, key=lambda item: item[0]) if text)


def write_report(output, rows):
    output.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "原图文件名", "标注书脊数", "裁剪数", "参考字符数", "原图编辑次数",
        "原图CER", "裁剪编辑次数", "裁剪CER", "参考文本", "原图OCR", "裁剪OCR",
    ]
    with TemporaryDirectory(prefix=".ocr-comparison-", dir=output.parent) as directory:
        temporary = Path(directory) / output.name
        with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(columns)
            writer.writerows(rows)
        temporary.replace(output)


def evaluate(detections, annotations, output):
    # PaddleOCR 的依赖会探测 PyTorch。屏蔽它以避免同时加载两套 cuDNN。
    sys.modules["torch"] = None
    os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
    original_path = os.environ.get("PATH", "")
    cuda_search = None
    try:
        if sys.platform == "win32":
            from ctypes import WinDLL

            cuda_dir = distribution("nvidia-cublas").locate_file("nvidia/cu13/bin/x86_64")
            cudnn_dir = distribution("nvidia-cudnn-cu13").locate_file("nvidia/cudnn/bin")
            os.environ["PATH"] = os.pathsep.join((str(cuda_dir), str(cudnn_dir), original_path))
            cuda_search = os.add_dll_directory(str(cuda_dir))
            # cuDNN 的运行时组件还需要在同一进程中找到 cuBLASLt。
            WinDLL(str(cuda_dir / "cublasLt64_13.dll"))

        from paddleocr import PaddleOCR

        ocr = PaddleOCR(
            text_detection_model_name="PP-OCRv6_medium_det",
            text_detection_model_dir=str(MODELS / "det"),
            text_recognition_model_name="PP-OCRv6_medium_rec",
            text_recognition_model_dir=str(MODELS / "rec"),
            textline_orientation_model_name="PP-LCNet_x1_0_textline_ori",
            textline_orientation_model_dir=str(MODELS / "ori"),
            device="gpu:0",
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=True,
        )
        score_images(ocr, detections, annotations, output)
    finally:
        if cuda_search is not None:
            cuda_search.close()
        os.environ["PATH"] = original_path


def score_images(ocr, detections, annotations, output):
    rows = []
    total_chars = total_original_edits = total_crop_edits = 0
    total_books = total_crops = 0
    for index, (name, (ground_truth, book_count)) in enumerate(annotations.items(), 1):
        print(f"OCR {index}/{len(annotations)}  {name}", flush=True)
        crops = detections[name]
        original = read_original(ocr, DATASET / "images" / name, crops)
        cropped = " ".join(read_top_to_bottom(read_text_blocks(ocr, crop["path"])) for crop in crops)
        reference = normalize(ground_truth)
        char_count = len(reference)
        original_edits = edit_distance(reference, normalize(original))
        crop_edits = edit_distance(reference, normalize(cropped))
        rows.append([
            name, book_count, len(crops), char_count, original_edits,
            f"{original_edits / char_count:.2%}", crop_edits, f"{crop_edits / char_count:.2%}",
            ground_truth, original, cropped,
        ])
        total_chars += char_count
        total_original_edits += original_edits
        total_crop_edits += crop_edits
        total_books += book_count
        total_crops += len(crops)

    original_cer = total_original_edits / total_chars
    crop_cer = total_crop_edits / total_chars
    rows.append([
        "合计", total_books, total_crops, total_chars, total_original_edits,
        f"{original_cer:.2%}", total_crop_edits, f"{crop_cer:.2%}", "", "", "",
    ])
    write_report(output, rows)
    print(f"原图 CER {original_cer:.2%}，裁剪后 CER {crop_cer:.2%}")
    print(f"报告已保存至 {output.resolve()}")


def main():
    parser = argparse.ArgumentParser(description="按原图评估 YOLO 裁剪前后的 OCR 字符错误率。")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="评估 CSV 路径")
    parser.add_argument("--limit", type=int, help="只评估排序后的前 N 张图")
    parser.add_argument("--detect", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.detect is not None:
        detect(args.detect)
        return
    if args.limit is not None and args.limit < 1:
        parser.error("--limit 至少为 1")

    annotation_path = DATASET / "instance_text_annotations.json.json"
    data = json.loads(annotation_path.read_text(encoding="utf-8-sig"))
    annotations = {}
    for name in sorted(data)[:args.limit]:
        entries = data[name]
        references = [entry["full_text"] for entry in entries if "full_text" in entry]
        if len(references) != 1 or not normalize(references[0]):
            raise ValueError(f"{name} 必须有且仅有一条非空的 full_text")
        annotations[name] = (references[0], sum("book_id" in entry for entry in entries))
    if not annotations:
        raise ValueError("未找到可评估的图片")

    with TemporaryDirectory(prefix="bookspine-compare-") as directory:
        work_dir = Path(directory)
        (work_dir / "images.json").write_text(
            json.dumps(list(annotations), ensure_ascii=False), encoding="utf-8"
        )
        print(f"YOLO 正在检测 {len(annotations)} 张图", flush=True)
        subprocess.run(
            [sys.executable, "-B", str(Path(__file__).resolve()), "--detect", str(work_dir)],
            check=True,
        )
        detections = json.loads((work_dir / "detections.json").read_text(encoding="utf-8"))
        evaluate(detections, annotations, args.output)


if __name__ == "__main__":
    main()
