# OpenJEPA

Real-time, on-device JEPA latent world models for robot manipulation — in simulation and on real arms.

Status: early (P0). Pure-PyTorch LeWM (Maes et al., [arXiv:2603.19312](https://arxiv.org/abs/2603.19312))
with CEM planning; loads the official LeWM checkpoints.

```bash
uv venv && uv pip install -e ".[dev,hub]"
pytest -q
python recipes/bench_plan.py --weights lewm-cube --dtype bf16   # planning latency
```

```python
from openjepa.wm.hub import load_official

model = load_official("lewm-cube")  # downloads from huggingface.co/quentinll/lewm-cube
z = model.encode(pixels)  # (B, T, 3, 224, 224), ImageNet-normalized -> (B, T, 192)
```

License: Apache-2.0. Official LeWM weights are MIT-licensed by their authors and are not
redistributed here.
# OpenJEPA
