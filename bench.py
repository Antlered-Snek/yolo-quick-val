import logging
from pathlib import Path

import polars as pl
from ultralytics import YOLO
from ultralytics.utils import LOGGER

from model_artifacts import model_artifact_path

dev_message: str = "Laptop benchmark"

ROOT = Path(__file__).resolve().parent
models = (
	(ROOT / "models/yolov8n-fasteners05.pt", "YOLOv8n"),
	(ROOT / "models/yolo26n-fasteners05.pt", "YOLO26n"),
)
# dataset = ROOT / "dataset/fasteners-manual-2321b2d5/data.yaml"
dataset = ROOT / "dataset/fasteners-manual-253b06e3/data.yaml"
available_configs = {
	"pytorch_fp32": ("PyTorch", "-", 		None, 	"FP32"),
	"onnx_fp32": 	("ONNX", 	"onnx", 	None, 	"FP32"),
	"onnx_fp16": 	("ONNX", 	"onnx", 	16, 	"FP16"),
	"onnx_int8": 	("ONNX", 	"onnx", 	8, 		"INT8"),
	"ncnn_fp32": 	("NCNN", 	"ncnn", 	None, 	"FP32"),
	"ncnn_fp16": 	("NCNN", 	"ncnn", 	16, 	"FP16"),
	"litert_fp32": 	("LiteRT", 	"litert", 	None, 	"FP32"),
	"litert_int8": 	("LiteRT", 	"litert", 	8, 		"INT8"),
}
# Use these keys to select configs above; each selected config must have a matching file in models/.
configs_to_benchmark = (
	"pytorch_fp32",
	"onnx_fp32",
	# "onnx_fp16"
	"onnx_int8",
	"litert_fp32",
	"litert_int8",
	"ncnn_fp32",
	# "ncnn_fp16",
)


def artifact_size_mb(path: Path) -> float:
	if path.is_dir():
		size = sum(file.stat().st_size for file in path.rglob("*") if file.is_file())
	else:
		size = path.stat().st_size
	return round(size / (1024 * 1024), 1)


def benchmark_models() -> pl.DataFrame:
	unknown_configs = set(configs_to_benchmark) - available_configs.keys()
	if unknown_configs:
		raise ValueError(f"Unknown benchmark config(s): {', '.join(sorted(unknown_configs))}")
	if not configs_to_benchmark:
		raise ValueError("Select at least one config in configs_to_benchmark.")

	selected_configs = [available_configs[name] for name in configs_to_benchmark]
	missing_artifacts = [
		model_artifact_path(model_path, model_format, quantize)
		for model_path, _ in models
		for _, model_format, quantize, _ in selected_configs
		if not (
			model_artifact_path(model_path, model_format, quantize).is_file()
			or model_artifact_path(model_path, model_format, quantize).is_dir()
		)
	]
	if missing_artifacts:
		missing_paths = "\n".join(f"  {path}" for path in missing_artifacts)
		raise FileNotFoundError(f"Selected benchmark artifact(s) not found:\n{missing_paths}")

	results = []
	# Keep validation logs quiet, and restore the caller's setting even if validation fails.
	log_level = LOGGER.level
	LOGGER.setLevel(logging.ERROR)
	try:
		for model_path, model_name in models:
			for format_name, model_format, quantize, quantization_name in selected_configs:
				converted_path = model_artifact_path(model_path, model_format, quantize)

				# Load the selected artifact directly; val() evaluates it without exporting it.
				validation = YOLO(str(converted_path)).val(
					data=str(dataset),
					batch=1,
					imgsz=640,
					rect=False,
					plots=False,
					device="cpu",
					quantize=quantize,
					verbose=False,
					conf=0.001,
				)

				# Add results for display
				preprocess_time = validation.speed["preprocess"]
				inference_time = validation.speed["inference"]
				postprocess_time = validation.speed["postprocess"]
				total_time = preprocess_time + inference_time + postprocess_time
				results.append(
					{
						"Model": model_name,
						"Format": format_name,
						"Quantization": quantization_name,
						"Size (MB)": artifact_size_mb(converted_path),
						"Mean Precision": round(validation.box.mp, 4),
						"Mean Recall": round(validation.box.mr, 4),
						"mAP50-95": round(validation.results_dict["metrics/mAP50-95(B)"], 4),
						"Preprocess time (ms)": round(preprocess_time, 2),
						"Inference time (ms)": round(inference_time, 2),
						"Postprocess time (ms)": round(postprocess_time, 2),
						"FPS": round(1000 / (total_time + 1e-3), 2),
					}
				)
	finally:
		LOGGER.setLevel(log_level)

	combined = pl.DataFrame(results).with_row_index("", offset=1)
	columns = ["", "Model", "Format", "Quantization"] + [
		column
		for column in combined.columns
		if column not in {"", "Model", "Format", "Quantization"}
	]
	return combined.select(columns)


if __name__ == "__main__":
	results = benchmark_models()
	# Keep the printed/logged table compact and omit Polars' dtype and shape rows.
	# Do not let Polars hide middle columns or wrap the table to the terminal width.
	pl.Config.set_tbl_cols(-1)
	pl.Config.set_tbl_rows(-1)
	pl.Config.set_tbl_width_chars(-1)
	pl.Config.set_tbl_hide_column_data_types(True)
	pl.Config.set_tbl_hide_dataframe_shape(True)
	pl.Config.set_tbl_formatting("ASCII_BORDERS_ONLY_CONDENSED")
	report = str(results)
	
	# Printing
	print("\n\n")
	print(dev_message)
	print(report)
	
	# Safe log
	with (ROOT / "benchmarks.log").open("a", encoding="utf-8") as log_file:
		log_file.write(report + "\n")
