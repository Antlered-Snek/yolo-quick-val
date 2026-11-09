import logging

import polars as pl
from ultralytics.utils.benchmarks import benchmark
from ultralytics import YOLO
from ultralytics.utils import LOGGER


# Set each model's display name independently from its checkpoint path.
models = (
    ("models/yolo26n-fasteners02.pt", "YOLO26n"),
    ("models/yolov8n-fasteners02.pt", "YOLOv8n"),
)

# Run native PyTorch ("-"), LiteRT, and ONNX for each model.
results = []
log_level = LOGGER.level
# Keep per-format validation logs out of the way; the combined table is printed below.
LOGGER.setLevel(logging.ERROR)
try:
    for model_path, model_name in models:
        model = YOLO(model_path)
        for model_format in ("-", "onnx", "litert"):
            result = benchmark(
                model=model,
                data="dataset/fasteners-manual.ndjson",
                imgsz=640,
                verbose=True,
                format=model_format,
                device="cpu",
                # int8=True
            )
            results.append(result.with_columns(pl.lit(model_name).alias("Model")))
finally:
    # Restore Ultralytics logging even if one of the benchmarks fails.
    LOGGER.setLevel(log_level)

# Each call returns a table with one format; concatenate and arrange the combined table.
combined = pl.concat(results).with_row_index("Index", offset=1)
columns = ["Index", "Model", "Format"] + [
    column for column in combined.columns if column not in {"Index", "Model", "Format"}
]
print(combined.select(columns))
