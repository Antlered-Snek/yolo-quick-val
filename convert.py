from pathlib import Path

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
models = (
    (ROOT / "models/yolo26n-fasteners02.pt", "YOLO26"),
    (ROOT / "models/yolov8n-fasteners02.pt", "YOLOv8"),
)
dataset = ROOT / "dataset/fasteners-manual-2321b2d5/data.yaml"
export_configs = (
    ("onnx", 16, "FP16"),
    ("onnx", 8, "INT8"),
    # Export FP32 last because Ultralytics reuses the same .onnx path for FP16.
    ("onnx", None, "FP32"),
    ("litert", None, "FP32"),
    ("litert", 8, "INT8"),
)


def convert_models() -> None:
    for model_path, model_name in models:
        model = YOLO(str(model_path))
        for model_format, quantize, quantization_name in export_configs:
            exported_path = Path(
                model.export(
                    format=model_format,
                    imgsz=640,
                    device="cpu",
                    quantize=quantize,
                    data=str(dataset),
                )
            )

            if model_format == "onnx" and quantize == 16:
                output_path = model_path.with_name(f"{model_path.stem}_fp16.onnx")
                if exported_path.resolve() != output_path.resolve():
                    exported_path.replace(output_path)
            else:
                output_path = exported_path

            print(f"{model_name} {model_format} {quantization_name}: {output_path}")


if __name__ == "__main__":
    convert_models()
