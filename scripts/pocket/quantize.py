# Source: hf://Vincweb/pocket-tts-english-onnx export/quantize.py (CC BY 4.0 repo), copied into VOX.
import sys
from pathlib import Path
from onnxruntime.quantization import QuantType, quantize_dynamic
bundle = Path(sys.argv[1])
for name in ["flow_lm_main", "flow_lm_flow", "mimi_decoder"]:
    quantize_dynamic(str(bundle / f"{name}.onnx"), str(bundle / f"{name}_int8.onnx"), weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gemm"])
    print(name, round((bundle / f"{name}_int8.onnx").stat().st_size / 1e6, 1), "MB")
