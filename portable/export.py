"""Export the exact denoiser used by the offline HTML build."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from kitten import load_model

model = load_model('cpu')
torch.set_num_threads(4)
out = Path(__file__).parent / 'kitten32.onnx'
inputs = (torch.randn(1,3,32,32), torch.tensor([0.75]))
torch.onnx.export(model, inputs, str(out), opset_version=18, dynamo=False,
                  input_names=['x', 't'], output_names=['velocity'])
print(out.name, out.stat().st_size)
