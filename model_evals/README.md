# Benchmarking Model Performance on IPEval

Everything runs from this folder (`cd model_evals`). Every path in `configs/` is relative to it:
you create `data/`, `checkpoints/` and `repos/` (below), and the runs write to `outputs/`.

| File | Contents |
|---|---|
| `metrics.py` | metrics, mesh self-intersection, camera, ground-truth masks |
| `models.py` | frozen encoders |
| `probes.py` | dataset, heads, probe pipeline (Which frames), patch maps (Where in the frame) |
| `zero_shot.py` | V-JEPA 2 surprise, MLLM prompting |
| `configs/` | the settings for every experiment |

## Setup

**Data**, not included here:

- `data/cloth_twist_v2/`: 102 folders, one per simulation, each with `render_config.json`,
  `render_config/frames/frame_<n>_<label>.png`, `render_config/labels.csv` and `sim/sim.json`.
- `data/dataset_results_new1111/`: the cubes dataset. Needed for the cubes experiments only.

**Weights**:

- From Hugging Face, downloaded on first use: `facebook/vjepa2-vitl-fpc64-256`,
  `facebook/dinov2-large`, `OpenGVLab/VideoMAEv2-Large`, `microsoft/resnet-18`,
  `Qwen/Qwen2.5-VL-7B-Instruct`, `Qwen/Qwen2.5-VL-72B-Instruct-AWQ`.
- V-JEPA 2.1: download https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitl_dist_vitG_384.pt
  to `checkpoints/`.
- VideoSAUR: clone https://github.com/martius-lab/videosaur at commit `7a9f85d` to
  `repos/videosaur`, and download `videosaur-movi-c.ckpt` from the Hugging Face repo
  `andriizadaianchuk/videosaur-movi-c` to `checkpoints/`.

**Two Python environments** (the versions the experiments used):

- Probes, masks, surprise: Python 3.10, `torch==2.3.1 transformers==4.54.1 numpy==2.2.6
  scipy==1.15.3 pillow==12.2.0 pyyaml==6.0.3 timm==0.9.16 einops==0.8.2 safetensors==0.8.0
  accelerate==1.13.0`, plus VideoSAUR's own dependencies.
- MLLM prompting: Python 3.11, `vllm==0.11.0 pyyaml scipy pillow`

**Hardware**: the GPU steps ran on one H200 each. The mask and patch-map steps are CPU only.

## Target Preprocessing (CPU)

```bash
python metrics.py check-labels --root data/cloth_twist_v2 --out outputs/cloth_twist_v2 --workers 16
python metrics.py build-masks --config configs/cloth_masks.yaml --workers 16
python metrics.py preview-masks --config configs/cloth_masks.yaml --auto 6 --out outputs/cloth_twist_v2/masks_preview   # optional figures
```

`check-labels` recomputes mesh self-intersection from `sim.json`. The probe pipeline then refuses
to run if it disagrees with `labels.csv` beyond the seven frames listed in
`configs/cloth_twist_v2.yaml`. `build-masks` projects the intersecting faces into the frames.

## Temporal Analyses (GPU, then CPU)

```bash
C=configs/cloth_twist_v2.yaml
python probes.py ladder --config $C --stage rows
for e in vjepa2 dinov2 random_vit videosaur dinov2_hires videomae_v2 resnet18 resnet18_512 vjepa2_1 vjepa2_1_image; do
    python probes.py ladder --config $C --stage extract --encoder $e
done
python probes.py ladder --config $C --stage fit
python probes.py ladder --config $C --stage evaluate
```

Results are in `outputs/cloth_twist_v2/summary.json`: within-video AUROC under `primary`,
detection accuracy and temporal IoU under `tasks_honest` (thresholds chosen on the other folds).
Extraction resumes after an interruption. For long runs, split it with
`--shard-index i --n-shards n`.

## Spatial Analysis (CPU)

```bash
python probes.py patch-maps --config configs/cloth_twist_v2.yaml --stage truth --workers 16
python probes.py patch-maps --config configs/cloth_twist_v2.yaml --stage maps
python probes.py patch-maps --config configs/cloth_twist_v2.yaml --stage score --overlays 3
```

`maps` refits the token-max heads per fold and stops if the refit does not reproduce step 3's
predictions. Results are in `outputs/cloth_twist_v2/patch_maps/spatial_summary.json`.
`--overlays 3` also writes MLP-head probe maps for three violating frames per encoder.

## 5. Zero-shot evaluation

The cloth subset is 4 scenes × 3 simulators (`configs/cloth_twist_v2_subset.yaml`). Both
zero-shot readouts are merged into a probe run's predictions, so that run comes first.

**Cloth: probe run on the subset, then surprise.**

```bash
C=configs/cloth_twist_v2_subset.yaml
python probes.py ladder --config $C --stage rows
for e in vjepa2 dinov2 random_vit videosaur dinov2_hires; do python probes.py ladder --config $C --stage extract --encoder $e; done
python probes.py ladder --config $C --stage fit
python zero_shot.py surprise --config $C --stage score
python zero_shot.py surprise --config $C --stage merge
python probes.py ladder --config $C --stage evaluate \
    --predictions outputs/cloth_twist_v2_subset/predictions_zeroshot.json \
    --summary-name summary_zeroshot.json --require-column p_zeroshot_vjepa2_c8s2_surprise_mean
```

**Cubes: the cubes probe run first (`configs/full.yaml`: rows, extract the same five
encoders, fit, as above), then:**

```bash
C=configs/cubes_surprise_subset.yaml
python zero_shot.py subset-predictions --config $C
python zero_shot.py surprise --config $C --stage score
python zero_shot.py surprise --config $C --stage merge
python probes.py ladder --config $C --stage evaluate \
    --predictions outputs/cubes_surprise_subset/predictions_zeroshot.json \
    --summary-name summary_zeroshot.json --require-column p_zeroshot_vjepa2_c8s2_surprise_mean
```

**MLLM prompting** (vLLM environment; after the two probe runs above):

```bash
for m in qwen7b qwen72b; do for r in subset_cloth subset_cubes; do
    O=outputs/mllm/prompts_v2/$r/$m
    python zero_shot.py mllm --run $r --model $m --stage prepare
    python zero_shot.py mllm --run $r --model $m --stage generate
    python zero_shot.py mllm --run $r --model $m --stage merge
    python probes.py ladder --config $O/dataset_config.yaml --stage evaluate \
        --predictions $O/predictions_mllm.json --summary-name summary_mllm.json \
        --require-column p_zeroshot_mllm_${m}_clip
done; done
```

The prompts are in `configs/mllm.yaml`. Detection accuracy is under `tasks_honest` in each
`summary_zeroshot.json` and `summary_mllm.json`. `--stage compare` (surprise and mllm) writes the
comparison against the probes.

