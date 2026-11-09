import logging

import polars as pl
from ultralytics.utils.benchmarks import benchmark
from ultralytics import YOLO
from ultralytics.utils import LOGGER


# Load the PyTorch checkpoint; the benchmark uses it as the source for all formats.
model = YOLO("models/yolo26n-fasteners00.pt")

# Run native PyTorch ("-"), LiteRT, and ONNX at the same image size for comparison.
results = []
log_level = LOGGER.level
# Keep per-format validation logs out of the way; the combined table is printed below.
LOGGER.setLevel(logging.ERROR)
try:
    for model_format in ("-", "litert", "onnx"):
        results.append(
            benchmark(
                model=model,
                data="dataset/fasteners-manual.ndjson",
                imgsz=640,
                verbose=True,
                format=model_format,
                device="cpu"
            )
        )
finally:
    # Restore Ultralytics logging even if one of the benchmarks fails.
    LOGGER.setLevel(log_level)

# Each call returns a table with one format; concatenate them into a single table.
print(pl.concat(results))
