# /// script
# requires-python = ">=3.10"
# dependencies = ["torch==2.13.0", "safetensors", "numpy"]
# ///
"""Golden values for step 0. Run via scripts/fixtures.sh."""

from pathlib import Path

import torch
from safetensors.torch import save_file

torch.manual_seed(0)

m = torch.randn(3, 4)

a = torch.randn(1_000_003)  # odd length: the last block is partly out of bounds
b = torch.randn(1_000_003)

a1 = torch.randn(1)
b1 = torch.randn(1)

x = torch.randn(1000, 37)  # cols not a multiple of the block width
bias = torch.randn(37)

xw = torch.randn(3, 1025)  # a row wider than one 2-D block
biasw = torch.randn(1025)

out = Path(__file__).parent / "fixtures" / "step00.safetensors"
out.parent.mkdir(exist_ok=True)
save_file(
    {
        "m": m,
        "m_t": m.t().contiguous(),
        "a": a,
        "b": b,
        "add": a + b,
        "a1": a1,
        "b1": b1,
        "add1": a1 + b1,
        "x": x,
        "bias": bias,
        "add_bias": x + bias,
        "xw": xw,
        "biasw": biasw,
        "add_bias_wide": xw + biasw,
    },
    out,
)
print(f"wrote {out}")
