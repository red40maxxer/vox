"""Add a Piper voice: python scripts/add-voice.py en_US-joe-medium [more ids...]

Moonshine's browser build can only load a Piper voice from memory as one .ort
file, but its CDN ships voices split in two. This converts the CDN's .onnx to a
single .ort (needs: pip install onnxruntime==1.23.2) and gzips it into voices/.
Then add an <option> for it in index.html.
"""
import gzip, shutil, sys, tempfile, urllib.request
from pathlib import Path
import onnxruntime as ort

opener = urllib.request.build_opener()
opener.addheaders = [("User-Agent", "add-voice")]  # CDN rejects Python's default agent
urllib.request.install_opener(opener)
out = Path(__file__).resolve().parent.parent / "voices"
for vid in sys.argv[1:]:
    base = f"https://download.moonshine.ai/tts/{vid[:5].lower()}/piper-voices/{vid}"
    with tempfile.TemporaryDirectory() as tmp:
        onnx, ortf = Path(tmp, "v.onnx"), Path(tmp, "v.ort")
        urllib.request.urlretrieve(base + ".onnx", onnx)
        urllib.request.urlretrieve(base + ".onnx.json", out / f"{vid}.onnx.json")
        so = ort.SessionOptions()
        # No optimization: keeps the int8 weights small and the op set the same as
        # the CDN's models, which Moonshine's cut-down ORT build was compiled for.
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        so.optimized_model_filepath = str(ortf)
        so.add_session_config_entry("session.save_model_format", "ORT")
        ort.InferenceSession(str(onnx), so, providers=["CPUExecutionProvider"])
        with open(ortf, "rb") as src, gzip.open(out / f"{vid}.ort.gz", "wb", 9) as dst:
            shutil.copyfileobj(src, dst)
    print(vid, (out / f"{vid}.ort.gz").stat().st_size)
