import logging

import polars as pl
from ultralytics.utils.benchmarks import benchmark
from ultralytics import YOLO
from ultralytics.utils import LOGGER


# Set each model's display name independently from its checkpoint path.
models = (
    ("models/yolo26n-fasteners02.pt", "YOLO26"),
    ("models/yolov8n-fasteners02.pt", "YOLOv8"),
)

# Choose your dataset
# dataset = "./dataset/fasteners-manual.ndjson"
dataset = "./dataset/fasteners-manual-2321b2d5/data.yaml"

# Benchmark each supported format and quantization combination.
benchmark_configs = (
    ("-", 		None, 	"FP32"),
    ("onnx", 	None, 	"FP32"),
    ("onnx", 	16, 	"FP16"),
    ("onnx", 	8, 		"INT8"),
    ("litert", 	None, 	"FP32"),
    ("litert", 	8, 		"INT8"),
)
results = []
log_level = LOGGER.level
# Keep per-format validation logs out of the way; the combined table is printed below.
LOGGER.setLevel(logging.ERROR)
try:
    for model_path, model_name in models:
        model = YOLO(model_path)
        for model_format, quantize, quantization_name in benchmark_configs:
            result = benchmark(
                model=model,
                data=dataset,
                imgsz=640,
                verbose=True,
                format=model_format,
                device="cpu",
                quantize=quantize,
            )
            results.append(
                result.drop(" ").with_columns(
                    pl.lit(model_name).alias("Model"),
                    pl.lit(quantization_name).alias("Quantization"),
                )
            )
finally:
    # Restore Ultralytics logging even if one of the benchmarks fails.
    LOGGER.setLevel(log_level)

# Concatenate results, add an unnamed sequential index, and order the identifying columns first.
combined = pl.concat(results).with_row_index("", offset=1)
columns = ["", "Model", "Format", "Quantization"] + [
    column
    for column in combined.columns
    if column not in {"", "Model", "Format", "Quantization"}
]
print(combined.select(columns))
