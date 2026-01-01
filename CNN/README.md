# CNN (CIFAR-10) pipeline

This folder adds a ResNet18-on-CIFAR10 experiment that computes the **gate/path kernel phase-space metrics** (velocity, stability, rank) plus the **Deep Path Kernel ODE** metrics (mobility, bottleneck, contribution, remainder, coherence).

## Quickstart

Install deps (PyTorch + torchvision):

```bash
pip install -r requirements.txt
```

Run a baseline ResNet18:

```bash
python CNN/train_cifar10.py --config CNN/configs/resnet18_cifar10.json
```

To compare BatchNorm vs no BatchNorm:

```bash
python CNN/train_cifar10.py --config CNN/configs/resnet18_cifar10.json --set model.use_bn=false
```

Outputs are written to `runs/<experiment_name>/<run_id>/` with:
- `metrics.csv`
- `plots/*.png`
- `config.resolved.json`

## Notes on the gate kernels

For CNNs, raw gate vectors are huge (C×H×W per ReLU). We therefore use a **gate sketch** by adaptive pooling the pre-activations before thresholding.

Config:
- `metrics.gates.spatial_pool`: adaptive pooling size (e.g. 4 -> 4×4); set to 1 for per-channel gates.

