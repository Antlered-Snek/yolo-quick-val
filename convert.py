import shutil
from pathlib import Path

from ultralytics import YOLO

from model_artifacts import model_artifact_path


ROOT = Path(__file__).resolve().parent
models = (
	(ROOT / "models/yolov8n-fasteners05.pt", "YOLOv8n"),
	(ROOT / "models/yolo26n-fasteners05.pt", "YOLO26n"),
)
# dataset = ROOT / "dataset/fasteners-manual-2321b2d5/data.yaml"
dataset = ROOT / "dataset/fasteners-manual-253b06e3/data.yaml"
export_configs = (
	("onnx", 8, "INT8"),
	# ("onnx", 16, "FP16"),
	("onnx", None, "FP32"),
	("litert", None, "FP32"),
	("litert", 8, "INT8"),
	("ncnn", None, "FP32"),
	# ("ncnn", 16, "FP16"),
)


def convert_models() -> None:
	for model_path, model_name in models:
		model = YOLO(str(model_path))
		for model_format, quantize, quantization_name in export_configs:
			export_options = {
				"format": model_format,
				"imgsz": 640,
				"device": "cpu",
				"quantize": quantize,
				"split": "train",
			}
			if model_format != "ncnn": export_options["data"] = str(dataset)
			exported_path = Path(model.export(**export_options))

			if model_format == "onnx" and quantize == 16:
				# Keep the FP16 file separate from the standard FP32 .onnx artifact.
				output_path = model_artifact_path(model_path, model_format, quantize)
				if exported_path.resolve() != output_path.resolve():
					exported_path.replace(output_path)
			elif model_format == "ncnn":
				output_path = model_artifact_path(model_path, model_format, quantize)
				if exported_path.resolve() != output_path.resolve():
					if output_path.exists():
						shutil.rmtree(output_path)
					exported_path.replace(output_path)
			else:
				output_path = exported_path

			print(f"{model_name} {model_format} {quantization_name}: {output_path}")


if __name__ == "__main__":
	convert_models()
