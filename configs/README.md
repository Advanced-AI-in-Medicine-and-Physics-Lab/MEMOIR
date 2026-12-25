# Experiment Configurations

All paths are relative to the configuration file. Every config reads its
evaluation videos from `eval_20_videos.txt`. Create it from
`eval_20_videos.example.txt`.

| Config | Purpose |
| --- | --- |
| `base.json` | Base interpolator evaluation and additive V-JEPA control defaults |
| `vjepa_dense_4gpu_shared.json` | Additive V-JEPA Base fine-tuning |
| `vjepa_dense_8gpu_scratch.json` | Additive V-JEPA Base with fresh diffusion U-Net |
| `vjepa2_1_multiscale_8gpu.json` | Multiscale Base initialized from the base interpolator |
| `vjepa2_1_multiscale_8gpu_scratch.json` | Multiscale Base fresh-start training |
| `vjepa2_1_multiscale_8gpu_continue_e200.json` | Epoch-200 to epoch-300 continuation |
| `final_vjepa2_1_large_multiscale_flow.json` | Final MEMOIR-L (V-JEPA 2.1-L, flow-only objective) |

The source also implements `raw_history` and `vjepa_global` controls;
select them with `--context-kind` while using an additive config.

## Optional Vessel-Perception Loss

The final configuration uses flow L1 only and leaves the vessel loss disabled.
For a vessel-perception ablation, add these fields to `training`:

```json
{
  "lambda_vessel": 0.1,
  "vessel_checkpoint": "../checkpoints/vessel_backbone/model.pth",
  "vessel_feature_layers": [0, 1, 2, 3, 4],
  "vessel_feature_weights": [1.0, 1.0, 1.0, 1.0, 1.0]
}
```

A positive weight enables frame synthesis during training. The vessel backbone
is frozen; gradients pass through its prediction features to the interpolator.
