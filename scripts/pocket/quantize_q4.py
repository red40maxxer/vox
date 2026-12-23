"""Shrink the fp32 export: 4-bit MatMulNBits for matrix weights, compact storage for conv weights.

usage: quantize_q4.py FP32_DIR OUT_DIR [--block 32] [--conv int8|fp16|fp32] [--acc 4] [--asym]

Only ops that ONNX Runtime Web runs on both wasm and webgpu: MatMulNBits, plus DequantizeLinear / Cast on
constants (scales and conv weights are stored compact and widened when the session loads).
"""
import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper
from onnxruntime.quantization.matmul_nbits_quantizer import DefaultWeightOnlyQuantConfig, MatMulNBitsQuantizer

NAMES = ["flow_lm_main", "flow_lm_flow", "mimi_decoder"]


def gemm_to_matmul(model):
    """MatMulNBits only replaces MatMul, and the flow head is all Gemm."""
    graph = model.graph
    weights = {t.name: t for t in graph.initializer}
    users = {}
    for node in graph.node:
        for name in node.input:
            users[name] = users.get(name, 0) + 1
    nodes = []
    for node in graph.node:
        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        plain = node.op_type == "Gemm" and not attrs.get("transA", 0) and attrs.get("alpha", 1.0) == 1.0 and attrs.get("beta", 1.0) == 1.0
        if not plain or node.input[1] not in weights or users[node.input[1]] != 1:
            nodes.append(node)
            continue
        tensor = weights[node.input[1]]
        array = numpy_helper.to_array(tensor)
        if attrs.get("transB", 0):
            array = np.ascontiguousarray(array.T)
        tensor.CopyFrom(numpy_helper.from_array(array, tensor.name))
        bias = len(node.input) > 2 and node.input[2]
        out = node.output[0] + "_matmul" if bias else node.output[0]
        nodes.append(helper.make_node("MatMul", node.input[:2], [out], name=node.name + "/MatMul"))
        if bias:
            nodes.append(helper.make_node("Add", [out, node.input[2]], [node.output[0]], name=node.name + "/Add"))
    del graph.node[:]
    graph.node.extend(nodes)


def pack_convs(model, mode):
    """Store conv weights as int8 (per channel) or fp16; ORT folds them back to fp32 at load."""
    if mode == "fp32":
        return
    graph = model.graph
    weights = {t.name: t for t in graph.initializer}
    prefix, done = [], set()
    for node in graph.node:
        if node.op_type not in ("Conv", "ConvTranspose"):
            continue
        name = node.input[1]
        if name not in weights or name in done:
            continue
        done.add(name)
        array = numpy_helper.to_array(weights[name])
        if array.size < 1024:
            continue
        graph.initializer.remove(weights[name])
        if mode == "fp16":
            graph.initializer.append(numpy_helper.from_array(array.astype(np.float16), name + "_f16"))
            prefix.append(helper.make_node("Cast", [name + "_f16"], [name], to=onnx.TensorProto.FLOAT, name=name + "/Cast"))
            continue
        # ConvTranspose weights are [in, out, k]: output channels are axis 1
        axis = 1 if node.op_type == "ConvTranspose" else 0
        other = tuple(i for i in range(array.ndim) if i != axis)
        scale = np.maximum(np.abs(array).max(axis=other) / 127.0, 1e-12).astype(np.float32)
        shape = [-1 if i == axis else 1 for i in range(array.ndim)]
        quant = np.clip(np.round(array / scale.reshape(shape)), -127, 127).astype(np.int8)
        graph.initializer.extend([
            numpy_helper.from_array(quant, name + "_q"),
            numpy_helper.from_array(scale, name + "_scale"),
            numpy_helper.from_array(np.zeros_like(scale, dtype=np.int8), name + "_zero"),
        ])
        prefix.append(helper.make_node("DequantizeLinear", [name + "_q", name + "_scale", name + "_zero"], [name], axis=axis, name=name + "/DQ"))
    nodes = prefix + list(graph.node)
    del graph.node[:]
    graph.node.extend(nodes)


def pack_scales(model):
    """MatMulNBits scales as fp16 on disk (they are a fifth of a q4 file at block 32), cast back at load."""
    graph = model.graph
    weights = {t.name: t for t in graph.initializer}
    prefix, done = [], set()
    for node in graph.node:
        if node.op_type != "MatMulNBits" or node.input[2] in done:
            continue
        name = node.input[2]
        done.add(name)
        array = numpy_helper.to_array(weights[name])
        graph.initializer.remove(weights[name])
        graph.initializer.append(numpy_helper.from_array(array.astype(np.float16), name + "_f16"))
        prefix.append(helper.make_node("Cast", [name + "_f16"], [name], to=onnx.TensorProto.FLOAT, name=name + "/Cast"))
    nodes = prefix + list(graph.node)
    del graph.node[:]
    graph.node.extend(nodes)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--block", type=int, default=64)
    p.add_argument("--conv", default="int8", choices=["int8", "fp16", "fp32"])
    p.add_argument("--acc", type=int, default=None, help="MatMulNBits accuracy_level (4 = int8 compute on CPU)")
    p.add_argument("--asym", action="store_true")
    p.add_argument("--fp32-scales", action="store_true")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name in NAMES:
        model = onnx.load(str(args.src / f"{name}.onnx"))
        gemm_to_matmul(model)
        config = DefaultWeightOnlyQuantConfig(block_size=args.block, is_symmetric=not args.asym, bits=4, accuracy_level=args.acc)
        quantizer = MatMulNBitsQuantizer(model, algo_config=config)
        quantizer.process()
        model = quantizer.model.model
        pack_convs(model, args.conv)
        if not args.fp32_scales:
            pack_scales(model)
        path = args.out / f"{name}_q4.onnx"
        onnx.save(model, str(path))
        print(f"{path.name} {path.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
