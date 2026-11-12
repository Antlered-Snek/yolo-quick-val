import logging
from pathlib import Path

import polars as pl
from ultralytics import YOLO
from ultralytics.utils import LOGGER


ROOT = Path(__file__).resolve().parent
models = (
    (ROOT / "models/yolo26n-fasteners02.pt", "YOLO26"),
    (ROOT / "models/yolov8n-fasteners02.pt", "YOLOv8"),
)
dataset = ROOT / "dataset/fasteners-manual-2321b2d5/data.yaml"
available_configs = {
    "pytorch_fp32": ("PyTorch", "-", 		None, 	"FP32"),
    "onnx_fp32": 	("ONNX", 	"onnx", 	None, 	"FP32"),
    "onnx_fp16": 	("ONNX", 	"onnx", 	16, 	"FP16"),
    "onnx_int8": 	("ONNX", 	"onnx", 	8, 		"INT8"),
    "litert_fp32": 	("LiteRT", 	"litert", 	None, 	"FP32"),
    "litert_int8": 	("LiteRT", 	"litert", 	8, 		"INT8"),
}
# Edit this tuple to benchmark only the configurations you have in models/.
configs_to_benchmark = (
    "pytorch_fp32",
    "onnx_fp32",
    "onnx_int8",
    "litert_fp32",
    "litert_int8",
)


def artifact_path(model_path: Path, model_format: str, quantize: int | None) -> Path:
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
    else:
        raise ValueError(f"Unsupported benchmark format: {model_format}")
    return model_path.with_name(f"{model_path.stem}{suffix}")


def benchmark_models() -> pl.DataFrame:
    unknown_configs = set(configs_to_benchmark) - available_configs.keys()
    if unknown_configs:
        raise ValueError(f"Unknown benchmark config(s): {', '.join(sorted(unknown_configs))}")
    if not configs_to_benchmark:
        raise ValueError("Select at least one config in configs_to_benchmark.")

    selected_configs = [available_configs[name] for name in configs_to_benchmark]
    missing_artifacts = [
        artifact_path(model_path, model_format, quantize)
        for model_path, _ in models
        for _, model_format, quantize, _ in selected_configs
        if not artifact_path(model_path, model_format, quantize).is_file()
    ]
    if missing_artifacts:
        missing_paths = "\n".join(f"  {path}" for path in missing_artifacts)
        raise FileNotFoundError(f"Selected benchmark artifact(s) not found:\n{missing_paths}")

    results = []
    log_level = LOGGER.level
    LOGGER.setLevel(logging.ERROR)
    try:
        for model_path, model_name in models:
            for format_name, model_format, quantize, quantization_name in selected_configs:
                converted_path = artifact_path(model_path, model_format, quantize)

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
                inference_time = validation.speed["inference"]
                results.append(
                    {
                        "Model": model_name,
                        "Format": format_name,
                        "Quantization": quantization_name,
                        "Size (MB)": round(converted_path.stat().st_size / (1024 * 1024), 1),
                        "metrics/mAP50-95(B)": round(
                            validation.results_dict["metrics/mAP50-95(B)"], 4
                        ),
                        "Inference time (ms/im)": round(inference_time, 2),
                        "FPS": round(1000 / (inference_time + 1e-3), 2),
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
    report = str(results)
    print(report)
    with (ROOT / "benchmarks.log").open("a", encoding="utf-8") as log_file:
        log_file.write(report + "\n")
