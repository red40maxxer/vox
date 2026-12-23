# Source: hf://Vincweb/pocket-tts-english-onnx export/export_onnx.py (CC BY 4.0 repo), copied into VOX.
# Run with pocket-tts==3.3.0, whose english config pins the same weights as the int8 bundle.
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from pocket_tts.models.tts_model import TTSModel
from pocket_tts.modules import attention as attention_module
from pocket_tts.modules.stateful_module import StatefulModule, init_states

LANGUAGE = sys.argv[1] if len(sys.argv) > 1 else "french"
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "bundle")
OUT.mkdir(parents=True, exist_ok=True)
torch.manual_seed(0)

# VOX: load exactly the "without voice cloning" weights (the int8 bundle's source), even if the
# logged-in account can also read the gated cloning repo.
import tempfile
import pocket_tts
src = (Path(pocket_tts.__file__).parent / "config" / f"{LANGUAGE}.yaml").read_text(encoding="utf-8")
pinned = next(l.split(": ", 1)[1] for l in src.splitlines() if l.startswith("weights_path_without_voice_cloning:"))
src = "".join(f"weights_path: {pinned}\n" if l.startswith("weights_path:") else l for l in src.splitlines(True))
assert "model.safetensors@e7205b6ee50e654a5ea19f0e9df2b0813b05e921" in src, "wrong pocket-tts version"
with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False, encoding="utf-8") as handle:
    handle.write(src)
model = TTSModel.load_model(config=handle.name)
model.has_voice_cloning = False
model.eval()
model.requires_grad_(False)
flow_lm = model.flow_lm
mimi = model.mimi
print("loaded", LANGUAGE, "voice cloning:", getattr(model, "has_voice_cloning", None))

original_forward = attention_module.StreamingMultiheadAttention.forward


def export_forward(self, query, model_state, attn_mask=None):
    state = self.get_state(model_state)
    projected = self.in_proj(query)
    b, t, _ = projected.shape
    d = self.dim_per_head
    q, k, v = torch.unbind(projected.view(b, t, 3, self.num_heads, d), dim=2)
    offset = state["offset"]
    q, k = self.rope(q, k, offset=offset.to(torch.float32))
    q = q.transpose(1, 2)
    full = torch.cat([state["cache"], torch.stack([k, v], dim=0)], dim=2)
    kept = full if self.context is None else full[:, :, -self.context :]
    index_k = torch.cumsum(torch.ones_like(kept[0, 0, :, 0, 0], dtype=torch.int64), 0) - 1
    index_q = torch.cumsum(torch.ones_like(query[0, :, 0], dtype=torch.int64), 0) - 1
    count_q = index_q[-1:] + 1
    count_k = index_k[-1:] + 1
    end = offset + count_q
    pos_k = end - count_k + index_k
    pos_q = offset + index_q
    delta = pos_q[:, None] - pos_k[None, :]
    mask = delta >= 0
    if self.context is not None:
        mask = mask & (delta < self.context)
    k_attn = kept[0].permute(0, 2, 1, 3)
    v_attn = kept[1].permute(0, 2, 1, 3)
    x = F.scaled_dot_product_attention(q, k_attn, v_attn, mask[None, None], dropout_p=0.0)
    x = x.transpose(1, 2).reshape(b, t, self.num_heads * d)
    state["cache"] = kept
    state["offset"] = end
    return self.out_proj(x)


def stateful(module):
    return [
        (name, sub) for name, sub in module.named_modules() if isinstance(sub, StatefulModule)
    ]


flow_layers = [name for name, _ in stateful(flow_lm)]
mimi_all = init_states(mimi, batch_size=1, sequence_length=0)
mimi_names = [
    name
    for name in mimi_all
    if name.startswith(("upsample", "decoder_transformer", "decoder."))
]
mimi_keys = []
for name in mimi_names:
    for key, value in mimi_all[name].items():
        if key == "pad":
            continue
        mimi_keys.append((name, key))
print("flow layers", len(flow_layers), "mimi state tensors", len(mimi_keys))


def empty_attention_state(module_state, heads, dim):
    return {
        "cache": torch.zeros((2, 1, 0, heads, dim), dtype=torch.float32),
        "offset": torch.zeros((1,), dtype=torch.int64),
        "pad": torch.zeros((1,), dtype=torch.int64),
    }


class FlowMain(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.flow_lm = flow_lm

    def forward(self, sequence, text_embeddings, *states):
        model_state = {}
        for index, name in enumerate(flow_layers):
            model_state[name] = {
                "cache": states[2 * index],
                "offset": states[2 * index + 1],
                "pad": torch.zeros_like(states[2 * index + 1]),
            }
        lm = self.flow_lm
        seq = torch.where(torch.isnan(sequence), lm.bos_emb, sequence)
        inp = lm.input_linear(seq)
        out = lm.backbone(inp, text_embeddings, seq, model_state=model_state)
        hidden = out.to(torch.float32)[:, -1]
        eos = lm.out_eos(hidden)
        flat = []
        for name in flow_layers:
            flat += [model_state[name]["cache"], model_state[name]["offset"]]
        return (hidden, eos, *flat)


class FlowNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.flow_net = flow_lm.flow_net

    def forward(self, c, s, t, x):
        return self.flow_net(c, s, t, x)


class MimiDecoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.mimi = mimi
        self.register_buffer("emb_std", flow_lm.emb_std.clone())
        self.register_buffer("emb_mean", flow_lm.emb_mean.clone())

    def forward(self, latent, *states):
        state = {}
        for index, (name, key) in enumerate(mimi_keys):
            state.setdefault(name, {})[key] = states[index].clone()
        for name in mimi_names:
            state[name].setdefault("pad", torch.zeros((1,), dtype=torch.int64))
        denormalized = latent * self.emb_std + self.emb_mean
        audio = self.mimi.decode_from_latent(denormalized, state)
        return (audio.reshape(-1), *[state[name][key] for name, key in mimi_keys])


def initial_mimi_states():
    result = []
    for name, key in mimi_keys:
        value = mimi_all[name][key]
        if key == "cache":
            value = torch.zeros((2, 1, 0, value.shape[3], value.shape[4]), dtype=torch.float32)
        elif key == "offset":
            value = torch.zeros((1,), dtype=torch.int64)
        result.append(value.clone())
    return result


def initial_flow_states():
    result = []
    for name in flow_layers:
        module = dict(flow_lm.named_modules())[name]
        result += [
            torch.zeros((2, 1, 0, module.num_heads, module.dim_per_head), dtype=torch.float32),
            torch.zeros((1,), dtype=torch.int64),
        ]
    return result


def voice_flow_states(voice_state):
    result = []
    for name in flow_layers:
        module_state = voice_state[name]
        offset = int(module_state["offset"].view(-1)[0])
        result += [
            module_state["cache"][:, :, :offset].to(torch.float32).clone(),
            torch.tensor([offset], dtype=torch.int64),
        ]
    return result


attention_module.StreamingMultiheadAttention.forward = export_forward

flow_main = FlowMain().eval()
flow_net = FlowNet().eval()
mimi_decoder = MimiDecoder().eval()

flow_state_names = []
for index in range(len(flow_layers)):
    flow_state_names += [f"cache_{index}", f"offset_{index}"]
mimi_state_names = [f"mimi_{index}" for index in range(len(mimi_keys))]

example_states = initial_flow_states()
example_states[0] = torch.zeros((2, 1, 3, 16, 64))
example_states[1] = torch.tensor([3])
for index in range(1, len(flow_layers)):
    example_states[2 * index] = torch.zeros((2, 1, 3, 16, 64))
    example_states[2 * index + 1] = torch.tensor([3])

dynamic_flow = {"sequence": {1: "seq"}, "text_embeddings": {1: "text"}}
for index in range(len(flow_layers)):
    dynamic_flow[f"cache_{index}"] = {2: f"past_{index}"}
    dynamic_flow[f"out_cache_{index}"] = {2: f"present_{index}"}

with torch.no_grad():
    torch.onnx.export(
        flow_main,
        (torch.randn(1, 1, 32), torch.zeros(1, 2, 1024), *example_states),
        str(OUT / "flow_lm_main.onnx"),
        input_names=["sequence", "text_embeddings", *flow_state_names],
        output_names=["conditioning", "eos_logit", *[f"out_{name}" for name in flow_state_names]],
        dynamic_axes=dynamic_flow,
        opset_version=18,
        dynamo=False,
    )
    torch.onnx.export(
        flow_net,
        (torch.randn(1, 1024), torch.zeros(1, 1), torch.ones(1, 1), torch.randn(1, 32)),
        str(OUT / "flow_lm_flow.onnx"),
        input_names=["c", "s", "t", "x"],
        output_names=["flow_dir"],
        opset_version=18,
        dynamo=False,
    )
    mimi_example = initial_mimi_states()
    dynamic_mimi = {"latent": {1: "frames"}, "audio": {0: "samples"}}
    for index, (name, key) in enumerate(mimi_keys):
        if key == "cache":
            dynamic_mimi[f"mimi_{index}"] = {2: f"mimi_past_{index}"}
            dynamic_mimi[f"out_mimi_{index}"] = {2: f"mimi_present_{index}"}
            mimi_example[index] = torch.zeros((2, 1, 16, mimi_example[index].shape[3], mimi_example[index].shape[4]))
            mimi_example[mimi_keys.index((name, "offset"))] = torch.tensor([16])
    torch.onnx.export(
        mimi_decoder,
        (torch.randn(1, 2, 32), *mimi_example),
        str(OUT / "mimi_decoder.onnx"),
        input_names=["latent", *mimi_state_names],
        output_names=["audio", *[f"out_{name}" for name in mimi_state_names]],
        dynamic_axes=dynamic_mimi,
        opset_version=18,
        dynamo=False,
    )

table = flow_lm.conditioner.embed.weight.detach().to(torch.float16).numpy()
table.tofile(OUT / "text_embeddings.f16")

manifest = {
    "language": LANGUAGE,
    "sample_rate": int(mimi.sample_rate),
    "frame_rate": float(mimi.frame_rate),
    "latent_dim": int(flow_lm.ldim),
    "conditioning_dim": int(flow_lm.dim),
    "text_embeddings": {"rows": int(table.shape[0]), "dim": int(table.shape[1]), "dtype": "float16"},
    "flow_layers": [
        {"name": name, "heads": dict(flow_lm.named_modules())[name].num_heads,
         "head_dim": dict(flow_lm.named_modules())[name].dim_per_head}
        for name in flow_layers
    ],
    "mimi_states": [
        {"name": name, "key": key, "dtype": str(mimi_all[name][key].dtype).replace("torch.", ""),
         "shape": list(initial_mimi_states()[index].shape)}
        for index, (name, key) in enumerate(mimi_keys)
    ],
    "temperature": float(model.temp),
    "eos_threshold": float(model.eos_threshold),
    "min_frames_before_eos": int(model._MIN_FRAMES_BEFORE_EOS),
    "tokens_per_second": float(model._TOKENS_PER_SECOND_ESTIMATE),
    "gen_seconds_padding": float(model._GEN_SECONDS_PADDING),
    "frames_after_eos": model.model_recommended_frames_after_eos,
    "remove_semicolons": bool(model.remove_semicolons),
    "pad_with_spaces_for_short_inputs": bool(model.pad_with_spaces_for_short_inputs),
    "replace_characters": model.replace_characters,
    "sampler_decode_steps": int(model.sampler_decode_steps),
}
(OUT / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False))

attention_module.StreamingMultiheadAttention.forward = original_forward

import onnxruntime as ort

from pocket_tts.default_parameters import get_default_text_for_language, get_default_voice_for_language
from pocket_tts.utils.utils import get_predefined_voice
voice = model.get_state_for_audio_prompt(get_predefined_voice(LANGUAGE, get_default_voice_for_language(LANGUAGE)))
ids = flow_lm.conditioner.prepare(get_default_text_for_language(LANGUAGE))
text_embeddings = flow_lm.conditioner(ids)

reference_state = copy.deepcopy(voice)
model._expand_kv_cache(reference_state, sequence_length=model._flow_lm_current_end(reference_state) + ids.shape[1] + 8)
with torch.no_grad():
    seq0 = torch.zeros((1, 0, 32))
    reference_prefill = flow_lm.backbone(flow_lm.input_linear(seq0), text_embeddings, seq0, reference_state)
    from pocket_tts.modules.stateful_module import increment_steps
    increment_steps(flow_lm, reference_state, ids.shape[1])
    bos = torch.full((1, 1, 32), float("nan"))
    bos_seq = torch.where(torch.isnan(bos), flow_lm.bos_emb, bos)
    reference_step = flow_lm.backbone(flow_lm.input_linear(bos_seq), torch.zeros((1, 0, 1024)), bos_seq, reference_state)[:, -1]
    reference_eos = flow_lm.out_eos(reference_step)

session = ort.InferenceSession(str(OUT / "flow_lm_main.onnx"), providers=["CPUExecutionProvider"])
feeds = {name: value.numpy() for name, value in zip(flow_state_names, voice_flow_states(voice))}
out = session.run(None, {"sequence": np.zeros((1, 0, 32), np.float32), "text_embeddings": text_embeddings.numpy(), **feeds})
feeds = {name: value for name, value in zip(flow_state_names, out[2:])}
out = session.run(None, {"sequence": np.full((1, 1, 32), np.nan, np.float32), "text_embeddings": np.zeros((1, 0, 1024), np.float32), **feeds})
print("flow step max diff", float(np.abs(out[0] - reference_step.numpy()).max()), "eos", float(out[1].reshape(-1)[0]), float(reference_eos.reshape(-1)[0]))

for path in sorted(OUT.iterdir()):
    print(path.name, round(path.stat().st_size / 1e6, 1), "MB")
