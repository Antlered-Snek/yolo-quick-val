from pathlib import Path


def model_artifact_path(
	model_path: Path, model_format: str, quantize: int | None
) -> Path:
	if model_format == "-":
		return model_path
	if model_format == "onnx":
		if quantize == 8:
			suffix = "_int8.onnx"
		elif quantize == 16:
			suffix = "_fp16.onnx"
		else:
			suffix = ".onnx"
	elif model_format == "litert":
		suffix = "_int8.tflite" if quantize == 8 else ".tflite"
	elif model_format == "ncnn":
		suffix = "_fp16_ncnn_model" if quantize == 16 else "_ncnn_model"
	else:
		raise ValueError(f"Unsupported model format: {model_format}")
	return model_path.with_name(f"{model_path.stem}{suffix}")
