# MEMOIR

Official code for **MEMOIR: Memory-Guided Motion Modeling for Angiographic
Video Frame Interpolation**.

MEMOIR interpolates skipped frames in X-ray angiography. It combines a two-stage
motion-diffusion interpolator with a causal temporal memory: up to eight
previously acquired frames are encoded by a frozen V-JEPA 2.1 encoder, and the
resulting spatiotemporal tokens condition the flow-diffusion U-Net through
multiscale cross-attention.

This repository contains the model, the Stage II (flow-diffusion) training code,
teacher-flow precomputation, inference, and evaluation. Clinical data and model
weights are not included.

## Method

At interpolation time, MEMOIR receives the acquired endpoint frames `I_(t-1)`
and `I_(t+1)`. The memory encoder receives only acquired frames ending at
`I_(t-1)`. The target frame and later frames never enter the memory branch.

The final variant (MEMOIR-L) uses:

- an eight-frame causal memory buffer;
- frozen V-JEPA 2.1-L/16 at 384 px;
- a trainable 1024-to-256 spatiotemporal token adapter with temporal offsets;
- six cross-attention fusion blocks in the diffusion U-Net: three encoder
  stages, the bottleneck, and two decoder stages;
- a frozen flow-guided synthesis network; and
- flow-only supervision from cached bidirectional teacher flow.

Padded memory frames are masked from both V-JEPA self-attention and MEMOIR
cross-attention, and a one-frame cold start disables memory conditioning. See
[Architecture](docs/architecture.md) for details.

## Installation

Python 3.10 to 3.12 and CUDA-capable PyTorch are expected.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

V-JEPA code and weights are loaded from the pinned upstream
[facebookresearch/vjepa2](https://github.com/facebookresearch/vjepa2)
repository on first use.

## Data and Checkpoint Layout

Create this layout locally, or edit the paths in the selected JSON config:

```text
data/
|-- evaluation/                 # evaluation videos (MP4)
|-- flow_cache/                 # cached teacher flows
`-- vimeo_triplet/
    |-- tri_trainlist.txt
    |-- tri_testlist.txt
    `-- sequences/<video-id>/<sequence-index>/
        |-- im1.png             # left endpoint
        |-- im2.png             # interpolation target
        `-- im3.png             # right endpoint
checkpoints/
|-- memoir/
|   |-- diffusion/{args.json,model.pth}   # base interpolator with synthesis network
|   `-- memoir_l_epoch280.pt              # trained MEMOIR-L checkpoint
|-- teacher/flow_teacher.pth              # flow teacher
`-- vessel_backbone/model.pth             # optional vessel-perception loss
```

List the evaluation videos before training or evaluation:

```bash
cp configs/eval_20_videos.example.txt configs/eval_20_videos.txt
```

## Teacher Flow

Teacher flows are computed once with access to the ground-truth middle frame.
They supervise training and are never used at inference.

```bash
python scripts/precompute_teacher_flows.py \
  --data-root data/vimeo_triplet \
  --output-root data/flow_cache \
  --teacher-checkpoint checkpoints/teacher/flow_teacher.pth \
  --split all
```

## Training

```bash
GPU_IDS=0,1,2,3 \
CONFIG=configs/final_vjepa2_1_large_multiscale_flow.json \
RUN_DIRECTORY=runs/memoir_l \
scripts/train_distributed.sh
```

The number of processes follows `GPU_IDS`. The batch size in the config is per
GPU. V-JEPA and the synthesis network stay frozen, while the token adapter, the
fusion blocks, and the diffusion U-Net are trained. The other variants are
listed in [configs/README.md](configs/README.md).

## Evaluation

Paired evaluation against the base interpolator:

```bash
python scripts/evaluate.py \
  --config configs/final_vjepa2_1_large_multiscale_flow.json \
  --context-kind vjepa_dense \
  --delta checkpoints/memoir/memoir_l_epoch280.pt \
  --output-directory outputs/memoir_l \
  --batch-size 16 \
  --inference-steps 25
```

`scripts/evaluate_publication.py` exports predictions and flows for one variant,
and `scripts/evaluate_memory_length.py` sweeps the number of memory frames.

## Tests

```bash
python -m pip install -e ".[dev]"
python -m pytest -m "not integration" -q
```

Integration tests require the external dataset and checkpoints.

## Acknowledgments

The motion-diffusion components in `src/memoir/backbones/motion_diffusion/` are
adapted from [MoMo](https://github.com/JHLew/MoMo) (Apache-2.0). V-JEPA code and
weights are loaded externally and remain under their upstream terms. See
[NOTICE](NOTICE), [LICENSE](LICENSE), and [Citations](docs/citations.md).
