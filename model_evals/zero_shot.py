"""Sections:
  Zero-shot 1: V-JEPA 2 surprise
  Zero-shot 2: MLLM prompting
  Probe predictions subset to a zero-shot run's videos
  Zero-shot 3: diffusion denoising loss, video lists
  Zero-shot 3: diffusion denoising loss, AnimateDiff scorer
  Zero-shot 3: diffusion denoising loss, pair accuracy
  Zero-shot 3: diffusion denoising loss, per-frame contrast against image-only scores

Commands:
  python zero_shot.py surprise ...
  python zero_shot.py mllm ...
  python zero_shot.py subset-predictions ...
  python zero_shot.py diffusion-manifest ...
  python zero_shot.py diffusion-loss ...
  python zero_shot.py diffusion-pairs ...
  python zero_shot.py diffusion-frames ...
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


####################################################################################################
# Zero-shot 1: V-JEPA 2 surprise
####################################################################################################
# Zero-shot readout: V-JEPA 2 prediction error ("surprise") per frame.
#
# No labels are used anywhere in this stage. For each window the encoder sees only the
# past (context) frames, the pretrained predictor predicts the features of the next
# tubelet, and the surprise is the L1 distance between that prediction and the encoder's
# layer-normed features of the real next tubelet (the predictor's training target). A
# frame where the cloth passes through itself should be harder to predict than one where
# it does not, if the pretrained model has absorbed that surfaces do not interpenetrate.
# The predictor was trained to fill masked blocks, never to predict every future token,
# so this use is out of its training distribution (as in Garrido et al. 2025).
#
# The trap here is leakage from the future. transformers' VJEPA2Model.forward encodes the
# whole clip and only then drops the target tokens, so every context token has already
# attended to the frames it is meant to predict. This stage therefore runs the encoder
# twice: once on the context frames alone (the predictor's input), once on context plus
# target (the target features). Positions are rotary and computed from token index, so
# the first N tokens of both passes sit at the same positions.
#
# Surprise can win by detecting fast deformation rather than interpenetration, so every
# window also records label-free motion comparators over the same frames:
#   latent_change  L1 between the last context tubelet's features and the target's
#                  (copy-last-latent persistence, from the same forward pass)
#   pixel_window   greyscale |target frames - last context frame|, mean and patch max
#   pixel_motion   greyscale |frame t - frame t-1|, mean and patch max (per frame)
#
# Foreground variant: every key also has an _fg twin averaged only over the tokens (or pixels) that cover the object,
# because on cloth the full-frame map sat on a flat floor across the white background. The
# region is the pixel union of the window's last context frame and its real target frames,
# pushed through the same processor call as the frames, so for cubes the centre crop is
# applied to the region too. The same region scores every control target of that window.
#
# Settings (context length, frame step) are a fixed grid with one primary cell;
# every cell is scored and reported, and shards are keyed by cell.
#
# Stages:
#   --stage score     per-video shards for every grid cell
#   --stage merge     p_zeroshot_* columns (global rank percentile: label-free, monotone,
#                     so AUROC is unchanged) into predictions_zeroshot.json
#   --stage compare   comparison: per-video interior AUROC of surprise vs
#                     each motion comparator, paired with a scene-level CI; by condition; lags

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np

import metrics as M  # noqa: E402
import probes as RL  # noqa: E402

MODEL_KEYS = ("surprise_mean", "surprise_max", "latent_change_mean", "latent_change_max",
              "surprise_fg_mean", "surprise_fg_max", "latent_change_fg_mean", "latent_change_fg_max")
WINDOW_KEYS = ("pixel_window_mean", "pixel_window_max", "pixel_window_fg_mean", "pixel_window_fg_max")
FRAME_KEYS = ("pixel_motion_mean", "pixel_motion_max", "pixel_motion_fg_mean", "pixel_motion_fg_max")
SCORE_KEYS = MODEL_KEYS + WINDOW_KEYS + FRAME_KEYS

# Foreground rule, fixed before any foreground score.
PIXEL_TOLERANCE = 8
REGION_FRACTION = 0.10
MIN_REGION_TOKENS = 4
# Shards written before the foreground keys existed are refused by load_shard.
READOUT_VERSION = 2


def surprise_cells(config):
    """The grid cells, each a dict with name, context_frames, frame_step, primary."""
    spec = config["zero_shot"]["surprise"]
    cells = []
    for cell in spec["grid"]:
        cell = dict(cell)
        if cell["context_frames"] % spec.get("tubelet_size", 2):
            raise ValueError("context_frames must be a multiple of tubelet_size")
        cell["name"] = "c" + str(cell["context_frames"]) + "s" + str(cell["frame_step"])
        cell["primary"] = cell["name"] == spec["primary"]
        cell.update(encoder=spec.get("encoder", "vjepa2"), tubelet_size=spec.get("tubelet_size", 2),
                    batch_size=spec.get("batch_size", 8))
        cells.append(cell)
    if sum(c["primary"] for c in cells) != 1:
        raise ValueError("zero_shot.surprise.primary must name exactly one grid cell")
    return cells


def primary_cell(config):
    return next(c for c in surprise_cells(config) if c["primary"])


def surprise_column(cell, key):
    if key in FRAME_KEYS:
        return "p_zeroshot_" + key
    prefix = cell["encoder"] + "_" if key in MODEL_KEYS else ""
    return "p_zeroshot_" + prefix + cell["name"] + "_" + key


def surprise_windows(frame_indices, context_frames, frame_step, tubelet_size):
    """Plan the windows for one video.

    Frames are subsampled by frame_step. Each window takes context_frames sampled frames
    and predicts the next tubelet_size sampled frames. A window's score belongs to every
    raw frame from its first target frame up to the next window's first target frame, and
    the last window's runs to the end of the video, so the scored frames are one
    contiguous run to the last frame, each scored once and never by a window whose
    context contains it.
    Returns a list of (context_frame_indices, target_frame_indices, scored_frame_indices).
    """
    raw = sorted(frame_indices)
    sampled = raw[::frame_step]
    anchors = list(range(context_frames, len(sampled) - tubelet_size + 1, tubelet_size))
    windows = []
    for k, anchor in enumerate(anchors):
        context = sampled[anchor - context_frames:anchor]
        target = sampled[anchor:anchor + tubelet_size]
        start = target[0]
        stop = start + tubelet_size * frame_step if k + 1 < len(anchors) else raw[-1] + 1
        windows.append((context, target, [f for f in raw if start <= f < stop]))
    return windows


def surprise_path(config, cell, video_name):
    return os.path.join(config["output"]["dir"], "surprise", cell["encoder"] + "_" + cell["name"], video_name + ".npz")


def load_predictor(config, encoder):
    import models as enc

    encoder_spec = config["encoders"][encoder]
    model, processor, _ = enc.load_encoder(encoder_spec["model_id"], image_size=encoder_spec.get("image_size"))
    if getattr(model, "predictor", None) is None:
        raise RuntimeError(encoder_spec["model_id"] + " has no predictor; surprise needs a V-JEPA checkpoint")
    return model, processor


def _grid(model):
    return model.config.crop_size // model.config.patch_size


def _masks(batch, start, stop, device):
    import torch

    return [torch.arange(start, stop, device=device).unsqueeze(0).repeat(batch, 1)]


def predict_and_target(model, contexts, targets, n_predict=None):
    """Predicted, target and last-context features as float32 tensors (B, N, D).

    contexts: (B, Tc, C, H, W) preprocessed; targets: (B, Tt, C, H, W). The predictor
    only ever sees the context-only encoder pass. Target and last-context features are
    layer-normed (the predictor's training target) from the context-plus-target pass.
    n_predict limits the predicted target tokens (default: all of the target).
    """
    import torch
    import torch.nn.functional as F

    with torch.no_grad():
        device = next(model.parameters()).device
        dtype = next(model.parameters()).dtype
        contexts = contexts.to(device=device, dtype=dtype)
        targets = targets.to(device=device, dtype=dtype)
        batch = contexts.shape[0]
        context_tokens = model.encoder(pixel_values_videos=contexts).last_hidden_state
        full_tokens = model.encoder(pixel_values_videos=torch.cat([contexts, targets], dim=1)).last_hidden_state
        n_context = context_tokens.shape[1]
        n_target = n_predict or full_tokens.shape[1] - n_context
        predicted = model.predictor(
            encoder_hidden_states=context_tokens,
            context_mask=_masks(batch, 0, n_context, device),
            target_mask=_masks(batch, n_context, n_context + n_target, device),
        ).last_hidden_state.float()
        full = F.layer_norm(full_tokens.float(), (full_tokens.shape[-1],))
        per_tubelet = _grid(model) ** 2
        return predicted, full[:, n_context:n_context + n_target], full[:, n_context - per_tubelet:n_context]


def window_maps(model, contexts, targets):
    """Surprise and latent-change maps for a batch of windows, each (B, grid, grid) float32
    numpy, averaged over the target's tubelets."""
    predicted, target, last = predict_and_target(model, contexts, targets)
    grid = _grid(model)
    batch = predicted.shape[0]
    surprise = (predicted - target).abs().mean(dim=-1).reshape(batch, -1, grid, grid).mean(dim=1)
    change = (target.reshape(batch, -1, grid * grid, target.shape[-1]) - last.unsqueeze(1)).abs().mean(dim=-1)
    change = change.reshape(batch, -1, grid, grid).mean(dim=1)
    return surprise.cpu().numpy(), change.cpu().numpy()


def _patch_stats(diff):
    size = diff.shape[0]
    patches = diff.reshape(16, size // 16, 16, size // 16).mean(axis=(1, 3))
    return float(diff.mean()), float(patches.max())


def pixel_foreground(grey, background=None, tolerance=PIXEL_TOLERANCE):
    """Pixels whose grey level differs from the background by more than tolerance.

    The rows-stage foreground rule as a mask. background None takes the median of the
    border pixels (cubes' black); cloth passes the renderer's 255 from the config.
    """
    grey = np.asarray(grey, np.float32)
    if background is None:
        background = np.median(np.concatenate([grey[0], grey[-1], grey[:, 0], grey[:, -1]]))
    return np.abs(grey - background) > tolerance


def select_region(fraction, threshold=REGION_FRACTION, min_count=MIN_REGION_TOKENS):
    """Cells whose region fraction exceeds threshold, or else the min_count largest.

    Returns (bool mask of fraction's shape, fell_back). Ties in the fallback go to the
    lower flat index, so the choice never depends on anything but the fractions.
    """
    fraction = np.asarray(fraction, np.float64)
    chosen = fraction > threshold
    if chosen.sum() >= min_count:
        return chosen, False
    order = np.argsort(-fraction.ravel(), kind="stable")[:min_count]
    chosen = np.zeros(fraction.size, bool)
    chosen[order] = True
    return chosen.reshape(fraction.shape), True


def region_stats(values, chosen):
    values = np.asarray(values, np.float32)
    return float(values[chosen].mean()), float(values[chosen].max())


def pixel_region_stats(diff, region):
    """Mean |diff| over region pixels and max over the region's 8 x 8-pixel patches (on the
    16 x 16 patch grid of a 128-pixel frame), with the token fallback for the patches."""
    size = diff.shape[0]
    cell = size // 16
    patch_means = diff.reshape(16, cell, 16, cell).mean(axis=(1, 3))
    patch_fraction = region.reshape(16, cell, 16, cell).mean(axis=(1, 3))
    chosen, _ = select_region(patch_fraction)
    if region.any():
        mean = float(diff[region].mean())
    else:
        mean = float(diff.reshape(16, cell, 16, cell).transpose(0, 2, 1, 3)[chosen].mean())
    return mean, float(patch_means[chosen].max())


class RegionMapper:
    """Token fractions of a pixel region, through the processor call the frames get.

    The region goes in as a 0/255 RGB image. Its processed values are mapped back to [0, 1]
    with the processed all-0 and all-255 images, so rescaling and normalisation cancel
    whatever the processor does, and resize and crop are exactly the frames'.
    """

    def __init__(self, processor, grid, frame_size):
        self.processor, self.grid = processor, grid
        low = self._processed(np.zeros(frame_size[::-1], bool))
        high = self._processed(np.ones(frame_size[::-1], bool))
        self.low, self.span = low.mean(), high.mean() - low.mean()
        if self.span <= 0:
            raise RuntimeError("processor maps white below black")

    def _processed(self, mask):
        from PIL import Image
        import models as enc

        image = Image.fromarray(np.where(mask, 255, 0).astype(np.uint8)).convert("RGB")
        return enc.preprocess_frame(self.processor, image)[0].float().numpy()

    def fractions(self, mask):
        values = np.clip((self._processed(mask) - self.low) / self.span, 0.0, 1.0)
        size = values.shape[0] // self.grid
        return values[:self.grid * size, :self.grid * size].reshape(self.grid, size, self.grid, size).mean(axis=(1, 3))


def full_foreground(paths, frames, background):
    from PIL import Image

    return {f: pixel_foreground(np.asarray(Image.open(paths[f]).convert("L"), np.float32), background) for f in frames}


def grey_frames(paths, frames, size=128):
    from PIL import Image

    return {f: np.asarray(Image.open(paths[f]).convert("L").resize((size, size), Image.BILINEAR), np.float32)
            for f in frames}


def window_region(regions, context, target):
    """Pixel union of the window's last context frame and its real target frames."""
    region = regions[context[-1]].copy()
    for f in target:
        region |= regions[f]
    return region


def shard_settings(cell):
    settings = {k: cell[k] for k in ("encoder", "context_frames", "frame_step", "tubelet_size")}
    settings["readout_version"] = READOUT_VERSION
    return settings


def score_video(model, processor, video, cell, background=None):
    from PIL import Image
    import torch
    import models as enc

    frames = sorted(video.frame_paths)
    windows = surprise_windows(frames, cell["context_frames"], cell["frame_step"], cell["tubelet_size"])
    needed = sorted({f for c, t, _ in windows for f in c + t})
    pre = {f: enc.preprocess_frame(processor, Image.open(video.frame_paths[f]).convert("RGB")) for f in needed}
    grey = grey_frames(video.frame_paths, frames)
    region_128 = {f: pixel_foreground(g, background) for f, g in grey.items()}
    region_full = full_foreground(video.frame_paths, needed, background)
    mapper = RegionMapper(processor, _grid(model), Image.open(video.frame_paths[frames[0]]).size)

    grid = _grid(model)
    n = len(frames)
    position = {f: i for i, f in enumerate(frames)}
    out = {"frame_index": np.array(frames), "label": np.array([video.labels[f] for f in frames]),
           "surprise_map": np.full((n, grid, grid), np.nan, np.float16),
           "fg_token_mask": np.zeros((n, grid, grid), np.uint8),
           "fg_token_count": np.zeros(n, np.int16), "fg_fallback": np.zeros(n, bool),
           "settings": np.array(json.dumps(shard_settings(cell)))}
    for key in MODEL_KEYS + WINDOW_KEYS:
        out[key] = np.full(n, np.nan, np.float32)
    for start in range(0, len(windows), cell["batch_size"]):
        chunk = windows[start:start + cell["batch_size"]]
        contexts = torch.stack([torch.stack([pre[f] for f in c]) for c, _, _ in chunk])
        targets = torch.stack([torch.stack([pre[f] for f in t]) for _, t, _ in chunk])
        surprise, change = window_maps(model, contexts, targets)
        for (context, target, scored), s, ch in zip(chunk, surprise, change):
            pixel = [_patch_stats(np.abs(grey[f] - grey[context[-1]])) for f in target]
            chosen, fell_back = select_region(mapper.fractions(window_region(region_full, context, target)))
            small = window_region(region_128, context, target)
            pixel_fg = [pixel_region_stats(np.abs(grey[f] - grey[context[-1]]), small) for f in target]
            s_fg, ch_fg = region_stats(s, chosen), region_stats(ch, chosen)
            values = {"surprise_mean": s.mean(), "surprise_max": s.max(),
                      "latent_change_mean": ch.mean(), "latent_change_max": ch.max(),
                      "surprise_fg_mean": s_fg[0], "surprise_fg_max": s_fg[1],
                      "latent_change_fg_mean": ch_fg[0], "latent_change_fg_max": ch_fg[1],
                      "pixel_window_mean": np.mean([p[0] for p in pixel]),
                      "pixel_window_max": np.max([p[1] for p in pixel]),
                      "pixel_window_fg_mean": np.mean([p[0] for p in pixel_fg]),
                      "pixel_window_fg_max": np.max([p[1] for p in pixel_fg])}
            for f in scored:
                i = position[f]
                out["surprise_map"][i] = s
                out["fg_token_mask"][i] = chosen
                out["fg_token_count"][i] = chosen.sum()
                out["fg_fallback"][i] = fell_back
                for key, value in values.items():
                    out[key][i] = value

    for key in FRAME_KEYS:
        out[key] = np.full(n, np.nan, np.float32)
    for previous, current in zip(frames[:-1], frames[1:]):
        diff = np.abs(grey[current] - grey[previous])
        mean, peak = _patch_stats(diff)
        out["pixel_motion_mean"][position[current]] = mean
        out["pixel_motion_max"][position[current]] = peak
        mean, peak = pixel_region_stats(diff, region_128[current] | region_128[previous])
        out["pixel_motion_fg_mean"][position[current]] = mean
        out["pixel_motion_fg_max"][position[current]] = peak
    return out, len(windows)


def load_shard(config, cell, video_name):
    blob = dict(np.load(surprise_path(config, cell, video_name)))
    stored = json.loads(str(blob["settings"]))
    expected = shard_settings(cell)
    if stored != expected:
        raise RuntimeError(video_name + " shard settings " + str(stored) + " differ from " + str(expected))
    return blob


def stage_score(config, index, shard_index, n_shards):
    cells = surprise_cells(config)
    model, processor = load_predictor(config, cells[0]["encoder"])
    videos = [v for i, v in enumerate(index.videos) if i % n_shards == shard_index]
    report = {}
    for cell in cells:
        written, skipped, n_windows = 0, 0, 0
        started = time.time()
        for video in videos:
            path = surprise_path(config, cell, video.name)
            if os.path.exists(path):
                load_shard(config, cell, video.name)  # a stale shard from other settings fails here
                skipped += 1
                continue
            os.makedirs(os.path.dirname(path), exist_ok=True)
            out, count = score_video(model, processor, video, cell, config["dataset"].get("background_grey"))
            tmp = path + ".partial.npz"
            np.savez_compressed(tmp, **out)
            os.replace(tmp, path)
            written += 1
            n_windows += count
            print(cell["name"] + " " + video.name + ": " + str(count) + " windows, "
                  + format(time.time() - started, ".0f") + "s", flush=True)
        elapsed = time.time() - started
        report[cell["name"]] = {"videos_written": written, "videos_skipped": skipped, "windows": n_windows,
                                "seconds": round(elapsed, 1),
                                "windows_per_second": round(n_windows / elapsed, 2) if elapsed and n_windows else None}
    return {"cells": report, "shard_index": shard_index, "n_shards": n_shards}


def rank_percentile(values):
    """Global rank in (0, 1], ties averaged. Label-free and monotone, so AUROC is unchanged
    while thresholded task metrics see a number on the same scale as the probes'."""
    from scipy.stats import rankdata

    values = np.asarray(values, float)
    return rankdata(values) / len(values)


def surprise_stage_merge(config, index):
    out_dir = config["output"]["dir"]
    with open(os.path.join(out_dir, "predictions.json")) as fh:
        payload = json.load(fh)
    rows = payload["rows"]
    foreground = {}
    for cell in surprise_cells(config):
        keys = SCORE_KEYS if cell["primary"] else MODEL_KEYS + WINDOW_KEYS
        lookup = {}
        counts, fallbacks, scored_frames = [], 0, 0
        for video in index.videos:
            blob = load_shard(config, cell, video.name)
            scored = np.isfinite(blob["surprise_mean"])
            counts.extend(int(c) for c in blob["fg_token_count"][scored])
            fallbacks += int(blob["fg_fallback"][scored].sum())
            scored_frames += int(scored.sum())
            for i, f in enumerate(blob["frame_index"]):
                lookup[(video.name, int(f))] = {k: float(blob[k][i]) for k in keys}
        missing = [(r["video"], r["frame_index"]) for r in rows if (r["video"], r["frame_index"]) not in lookup]
        if missing:
            raise RuntimeError(str(len(missing)) + " prediction rows have no shard entry, e.g. " + str(missing[:3]))
        foreground[cell["name"]] = {"scored_frames": scored_frames, "fallback_frames": fallbacks,
                                    "tokens_median": float(np.median(counts)), "tokens_min": int(min(counts)),
                                    "tokens_max": int(max(counts))}
        for key in keys:
            name = surprise_column(cell, key)
            values = [lookup[(r["video"], r["frame_index"])][key] for r in rows]
            finite = [i for i, v in enumerate(values) if np.isfinite(v)]
            ranks = rank_percentile([values[i] for i in finite])
            for r in rows:
                r[name] = None
                r["raw" + name[1:]] = None
            for i, p in zip(finite, ranks):
                rows[i][name] = float(p)
                rows[i]["raw" + name[1:]] = values[i]
    payload["rows"] = rows
    payload["zero_shot"] = {"surprise": config["zero_shot"]["surprise"], "foreground_tokens": foreground,
                            "generated": datetime.now(timezone.utc).isoformat()}
    RL.write_json(os.path.join(out_dir, "predictions_zeroshot.json"), payload)
    primary = surprise_column(primary_cell(config), "surprise_mean")
    return {"rows": len(rows), "rows_with_primary_surprise": sum(r[primary] is not None for r in rows),
            "foreground_tokens": foreground}


def _per_video_auroc(rows, name, group_of, eligible):
    scored = [dict(r, score=r[name]) for r in rows
              if "interior" in r["slices"] and r["video"] in eligible and r.get(name) is not None]
    return M.per_video_auroc(scored)


def surprise_stage_compare(config, index):
    """The comparison on the primary cell's scored frames.

    Surprise counts as evidence of interpenetration sensitivity only if its per-video
    interior AUROC beats the best motion comparator (paired, scene-level CI excluding 0)
    and beats the joint shortcut floor. The best comparator is picked after the fact,
    which favours the comparator and so makes the test conservative.
    """
    out_dir = config["output"]["dir"]
    cell = primary_cell(config)
    rows = json.load(open(os.path.join(out_dir, "predictions_zeroshot.json")))["rows"]
    rows = [r for r in rows if r.get(surprise_column(cell, "surprise_mean")) is not None]
    for r in rows:
        if isinstance(r["slices"], str):
            r["slices"] = r["slices"].split(",")
    group_of = {v.name: v.seed for v in index.videos}
    min_negatives = config["evaluation"].get("min_interior_negatives", 3)
    eligible = {v.name for v in index.videos if len(v.interior_negatives()) >= min_negatives}
    resamples = config["evaluation"].get("bootstrap_resamples", 2000)
    seed = config["evaluation"].get("bootstrap_seed", 0)

    # Full-frame and foreground surprise; the best motion comparator is chosen over the
    # full-frame and foreground comparators together.
    surprise_cols = [surprise_column(cell, k) for k in ("surprise_mean", "surprise_max", "surprise_fg_mean", "surprise_fg_max")]
    motion_cols = [surprise_column(cell, k) for k in MODEL_KEYS + WINDOW_KEYS + FRAME_KEYS if not k.startswith("surprise")]
    per_video = {c: _per_video_auroc(rows, c, group_of, eligible)
                 for c in surprise_cols + motion_cols + ["p_shortcut_joint"]}
    summary = {c: M.grouped_bootstrap_ci(list(v.values()), [group_of[n] for n in v], n_resamples=resamples, seed=seed)
               for c, v in per_video.items() if v}
    result = {"cell": cell["name"], "n_rows": len(rows), "per_video_interior_auroc": summary, "paired": {}}
    available = [c for c in motion_cols if c in summary]
    if available:
        best_motion = max(available, key=lambda c: summary[c]["mean"])
        result["best_motion_comparator"] = best_motion
        for s in surprise_cols:
            for against in (best_motion, "p_shortcut_joint"):
                common = sorted(set(per_video.get(s, {})) & set(per_video.get(against, {})))
                if not common:
                    continue
                diffs = [per_video[s][n] - per_video[against][n] for n in common]
                ci = M.grouped_bootstrap_ci(diffs, [group_of[n] for n in common], n_resamples=resamples, seed=seed)
                ci["excludes_zero_above"] = bool(ci["lo"] > 0)
                result["paired"][s + " minus " + against] = ci

    # By condition: IPC never violates, so its scores show what each readout does on clean
    # cloth with real contact, which the pooled numbers hide.
    by_condition = {}
    for condition in sorted({r["condition"] for r in rows}):
        condition_rows = [r for r in rows if r["condition"] == condition]
        labels = [r["label"] for r in condition_rows]
        by_condition[condition] = {"n_frames": len(condition_rows), "positive_rate": round(float(np.mean(labels)), 4)}
        for c in surprise_cols + motion_cols:
            values = [r[c] for r in condition_rows if r.get(c) is not None]
            by_condition[condition][c] = {"mean_rank": round(float(np.mean(values)), 4),
                                          "auroc_within_condition": M.auroc([r[c] for r in condition_rows], labels) if 0 < np.mean(labels) < 1 else None}
    result["by_condition"] = by_condition

    # Lag diagnostic: AUROC of surprise shifted by k frames within each video, reported
    # in full and never used to pick a shift.
    lags = {}
    by_video = {}
    for r in rows:
        by_video.setdefault(r["video"], {})[r["frame_index"]] = r
    for k in range(-8, 9):
        scores, labels = [], []
        for video_rows in by_video.values():
            for f, r in video_rows.items():
                if "interior" in r["slices"] and (f + k) in video_rows:
                    scores.append(video_rows[f + k][surprise_cols[0]])
                    labels.append(r["label"])
        lags[str(k)] = M.auroc(scores, labels) if 0 < np.mean(labels) < 1 else None
    result["lag_auroc_interior_pooled"] = lags
    result["generated"] = datetime.now(timezone.utc).isoformat()
    RL.write_json(os.path.join(out_dir, "zeroshot_comparison.json"), result)
    return result


def region_geometry_evidence(videos, processor, grid, background):
    """Tokens outside the region must look like background in what V-JEPA 2 sees, and
    tokens inside must not: the processed frame against the processed blank frame, per
    token, in grey levels. One mid-video frame per video, against that frame's own region
    (a window's union also covers where the object was a frame earlier). Needs only the
    processor, so it also runs as its own CPU stage. Outside means fraction < 0.01: the
    processed all-black region comes back about 5e-8 above the black reference, never 0.
    """
    from PIL import Image
    import models as enc

    outside_clean, inside_object, n_out, n_in = 0, 0, 0, 0
    for video in videos:
        frames = sorted(video.frame_paths)
        inspected = frames[len(frames) // 2]
        region = full_foreground(video.frame_paths, [inspected], background)[inspected]
        mapper = RegionMapper(processor, grid, Image.open(video.frame_paths[frames[0]]).size)
        fraction = mapper.fractions(region)
        frame = Image.open(video.frame_paths[inspected]).convert("RGB")
        grey = np.asarray(frame.convert("L"), np.float32)
        bg = background if background is not None else np.median(
            np.concatenate([grey[0], grey[-1], grey[:, 0], grey[:, -1]]))
        blank = Image.new("RGB", frame.size, (int(bg),) * 3)
        seen = enc.preprocess_frame(processor, frame).float().numpy()
        empty = enc.preprocess_frame(processor, blank).float().numpy()
        # Normalised units back to grey levels with each channel's black-to-white span.
        span = np.array([(w - b).mean() for w, b in zip(
            enc.preprocess_frame(processor, Image.new("RGB", frame.size, (255,) * 3)).float().numpy(),
            enc.preprocess_frame(processor, Image.new("RGB", frame.size, (0,) * 3)).float().numpy())])
        deviation = (np.abs(seen - empty) / span[:, None, None] * 255).max(axis=0)
        size = deviation.shape[0] // grid
        per_token = deviation.reshape(grid, size, grid, size).max(axis=(1, 3))
        outside = fraction < 0.01
        inside = fraction > REGION_FRACTION
        outside_clean += int((per_token[outside] < 2 * PIXEL_TOLERANCE).sum())
        inside_object += int((per_token[inside] >= 2 * PIXEL_TOLERANCE).sum())
        n_out += int(outside.sum())
        n_in += int(inside.sum())
    ok = bool(n_out and n_in and outside_clean >= 0.98 * n_out and inside_object >= 0.9 * n_in)
    return ok, {"outside_tokens_background": outside_clean, "outside_tokens": n_out,
                "inside_tokens_with_object": inside_object, "inside_tokens": n_in}


def stage_geometry(config, index):
    """The region-geometry check alone, with the processor and no model (CPU)."""
    from transformers import AutoConfig, AutoVideoProcessor
    from models import match_crop_to_size

    spec = config["encoders"][config["zero_shot"]["surprise"].get("encoder", "vjepa2")]
    processor = AutoVideoProcessor.from_pretrained(spec["model_id"])
    if spec.get("image_size"):
        match_crop_to_size(processor, spec["image_size"])
    model_config = AutoConfig.from_pretrained(spec["model_id"])
    grid = model_config.crop_size // model_config.patch_size
    ok, evidence = region_geometry_evidence(index.videos, processor, grid, config["dataset"].get("background_grey"))
    evidence["grid"] = grid
    print(("PASS  " if ok else "FAIL  ") + "foreground region matches what the encoder sees: " + json.dumps(evidence))
    RL.write_json(os.path.join(config["output"]["dir"], "surprise_geometry_report.json"),
                  {"passed": ok, "evidence": evidence, "generated": datetime.now(timezone.utc).isoformat()})
    return 0 if ok else 1


def surprise_main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--stage", required=True, choices=["score", "merge", "compare", "geometry"])
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    args = ap.parse_args()
    config = RL.load_config(args.config)
    index = RL.build_index(config)
    out_dir = config["output"]["dir"]
    stamp = datetime.now(timezone.utc).isoformat()
    if args.stage == "score":
        result = dict(stage_score(config, index, args.shard_index, args.n_shards), generated=stamp)
        RL.write_json(os.path.join(out_dir, "surprise_" + str(args.shard_index) + ".json"), result)
        print(json.dumps(result, indent=2, default=str))
        return 0
    if args.stage == "merge":
        print(json.dumps(surprise_stage_merge(config, index)))
        return 0
    if args.stage == "compare":
        result = surprise_stage_compare(config, index)
        print(json.dumps({k: result[k] for k in ("cell", "n_rows", "per_video_interior_auroc", "paired")}, indent=2, default=str))
        return 0
    return stage_geometry(config, index)


####################################################################################################
# Zero-shot 2: MLLM prompting
####################################################################################################
# Zero-shot readout 2: an open-weight multimodal LLM asked directly about interpenetration.
#
# No training and no labels anywhere in the readout. The exact prompts, parsing and scoring are
# fixed in configs/mllm.yaml.
#
# Query kinds (each with a direct and a polarity-flipped prompt):
#   clip   per frame t: a video of 8 slots, t-12..t every 2nd raw frame then t repeated; PRIMARY
#   frame  per frame t: frame t alone as one image (the static probes' input)
#   video  per video: every 4th frame as labelled images; Yes/No plus frame ranges
#   content_free  every prompt on a blank background input (the model's prior P(yes))
#
# Score per prompt = P(yes) (direct) or P(no) (flipped), from the first generated token's top-20
# logprobs, renormalised over yes/no. Primary = polarity average, null unless both parse.
#
# Stages:
#   --stage prepare   derived dataset config + base prediction rows for the run (no GPU)
#   --stage generate  vLLM, one responses/<video>.jsonl per video, resumable (GPU)
#   --stage merge     p_zeroshot_mllm_* columns into predictions_mllm.json, responses_table.jsonl
#   --stage compare   per-video interior AUROC vs floors and probes, video detection, controls
# Evaluate between merge and compare with:
#   probes.py ladder --config <out>/dataset_config.yaml --stage evaluate
#       --predictions <out>/predictions_mllm.json --summary-name summary_mllm.json
#       --require-column p_zeroshot_mllm_<tag>_clip

import argparse
import json
import os
import re
import sys
import time
from datetime import datetime, timezone

import numpy as np

REPO = os.path.dirname(os.path.abspath(__file__))

KINDS = ("clip", "frame", "video")
POLARITIES = ("direct", "flipped")
YES, NO = "yes", "no"


# ---------------------------------------------------------------------------
# config and planning (pure)
# ---------------------------------------------------------------------------

def load_yaml(path):
    import yaml

    with open(path) as fh:
        return yaml.safe_load(fh)


def select_model(config, tag=None):
    """Resolve one model row (model_defaults + models[tag]) into config["model"]."""
    tag = tag or config.get("default_model")
    if "models" in config:
        if tag not in config["models"]:
            raise ValueError("unknown model tag " + str(tag) + "; known " + str(sorted(config["models"])))
        config["model"] = dict(config.get("model_defaults", {}), **config["models"][tag], tag=tag)
    return config


def render_prompt(config, kind, polarity, dataset_kind):
    fields = dict(config["datasets"][dataset_kind])
    return config["prompts"][kind + "_" + polarity].format(**fields)


def clip_frames(frame_indices, t, n_frames, step):
    """n_frames slots ending at t: the n_frames - 1 raw frames up to t, every step-th, then t
    again. Qwen2.5-VL fuses consecutive input frames in pairs (temporal_patch_size 2), so the
    repeat makes the last video token frame t alone rather than t-step and t fused. Slots
    before the first frame are filled by repeating the first frame. Returns (frames, n_padded)."""
    first = min(frame_indices)
    wanted = [t - step * (n_frames - 2 - k) for k in range(n_frames - 1)] + [t]
    n_padded = sum(f < first for f in wanted)
    return [max(f, first) for f in wanted], n_padded


def video_frames(frame_indices, step):
    raw = sorted(frame_indices)
    return raw[::step]


def mllm_column(config, name):
    return "p_zeroshot_mllm_" + config["model"]["tag"] + "_" + name


def first_word(text):
    match = re.match(r"\s*([A-Za-z]+)", text or "")
    return match.group(1).lower() if match else ""


def _norm_token(token):
    return re.sub(r"[^a-z]", "", (token or "").lower())


def yes_no(text, top_logprobs, min_mass=0.5):
    """P(yes) renormalised over yes/no from the first token's top logprobs.

    top_logprobs: list of [token_text, logprob]. Returns dict with p_yes (None on a failed
    parse), yes_no_mass, answer (first word) and parse_ok.
    """
    p_yes = sum(np.exp(lp) for tok, lp in top_logprobs if _norm_token(tok) == YES)
    p_no = sum(np.exp(lp) for tok, lp in top_logprobs if _norm_token(tok) == NO)
    mass = float(p_yes + p_no)
    answer = first_word(text)
    ok = answer in (YES, NO) and mass >= min_mass
    return {"p_yes": float(p_yes / mass) if ok else None, "yes_no_mass": mass, "answer": answer, "parse_ok": bool(ok)}


RANGE = re.compile(r"(\d+)\s*(?:-|–|—|to)\s*(\d+)|(\d+)")


def parse_ranges(text, frame_indices):
    """Frame ranges after the leading Yes/No word. Returns (frames, n_out_of_range, n_ranges)."""
    body = re.sub(r"^\s*[A-Za-z]+[\s.,:;!]*", "", text or "", count=1)
    lo, hi = min(frame_indices), max(frame_indices)
    frames, out_of_range, n = set(), 0, 0
    for a, b, single in RANGE.findall(body):
        start, stop = (int(a), int(b)) if a else (int(single), int(single))
        if start > stop:
            start, stop = stop, start
        n += 1
        if start < lo or stop > hi:
            out_of_range += 1
        frames.update(f for f in frame_indices if max(start, lo) <= f <= min(stop, hi))
    return sorted(frames), out_of_range, n


def score_video_answer(record, polarity, frame_indices, min_mass):
    """Video query: intersection score and predicted frames for one response."""
    parsed = yes_no(record["model_response"], record["top_logprobs"], min_mass)
    positive_word = YES if polarity == "direct" else NO
    out = dict(parsed, predicted_frames=None, n_out_of_range=0, n_ranges=0, conflict=False,
               localisation_parse_ok=False)
    if not parsed["parse_ok"]:
        return out
    frames, oor, n = parse_ranges(record["model_response"], frame_indices)
    if parsed["answer"] == positive_word:
        # A positive answer with no parseable range (e.g. a copied "<start>-<end>") has no
        # localisation: null, never scored as "no frames".
        out.update(predicted_frames=frames if n > 0 else None, n_out_of_range=oor, n_ranges=n, localisation_parse_ok=n > 0)
    else:
        out.update(predicted_frames=[], n_ranges=n, conflict=n > 0, localisation_parse_ok=True)
    return out


def intersect_score(parsed, polarity):
    if parsed["p_yes"] is None:
        return None
    return parsed["p_yes"] if polarity == "direct" else 1.0 - parsed["p_yes"]


def polarity_average(direct, flipped):
    if direct is None or flipped is None:
        return None
    return 0.5 * (direct + flipped)


def plan_queries(config, video, dataset_kind):
    """Every query for one video: dicts with query_id, kind, polarity, frame_index, frames."""
    q = config["queries"]
    frames = sorted(video.frame_paths)
    plans = []
    for polarity in POLARITIES:
        for t in frames:
            shown, padded = clip_frames(frames, t, q["clip"]["frames"], q["clip"]["frame_step"])
            plans.append({"query_id": "clip_" + polarity + "_" + str(t), "kind": "clip", "polarity": polarity,
                          "frame_index": t, "frames": shown, "n_padded_frames": padded})
            plans.append({"query_id": "frame_" + polarity + "_" + str(t), "kind": "frame", "polarity": polarity,
                          "frame_index": t, "frames": [t], "n_padded_frames": 0})
        plans.append({"query_id": "video_" + polarity, "kind": "video", "polarity": polarity,
                      "frame_index": None, "frames": video_frames(frames, q["video"]["frame_step"]),
                      "n_padded_frames": 0})
    return plans


# ---------------------------------------------------------------------------
# run setup
# ---------------------------------------------------------------------------

def run_spec(config, run):
    spec = dict(config["runs"][run])
    # Every model row writes under its own subfolder, so rows never share outputs.
    spec["out_dir"] = os.path.join(spec["out_dir"], config["model"]["tag"])
    path = spec["dataset_config"]
    spec["dataset_config"] = path if os.path.isabs(path) else os.path.join(REPO, path)
    return spec


def build_index_for_run(config, run):
    import probes as RL

    spec = run_spec(config, run)
    dataset_config = derived_dataset_config(config, run)
    return dataset_config, RL.build_index(dataset_config), spec


def derived_dataset_config(config, run):
    spec = run_spec(config, run)
    dataset_config = load_yaml(spec["dataset_config"])
    dataset_config["output"] = dict(dataset_config["output"], dir=spec["out_dir"])
    if spec.get("only_groups") is not None:
        dataset_config["dataset"]["only_groups"] = spec["only_groups"]
    if spec.get("n_folds") is not None:
        dataset_config["splits"]["n_folds"] = spec["n_folds"]
    return dataset_config


def write_json(path, payload):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".partial"
    with open(tmp, "w") as fh:
        json.dump(payload, fh, indent=2, default=str)
    os.replace(tmp, path)


def stage_prepare(config, run):
    import yaml

    dataset_config, index, spec = build_index_for_run(config, run)
    out = spec["out_dir"]
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "dataset_config.yaml"), "w") as fh:
        yaml.safe_dump(dataset_config, fh, sort_keys=False)
    names = {v.name for v in index.videos}
    with open(spec["base_predictions"]) as fh:
        payload = json.load(fh)
    rows = [r for r in payload["rows"] if r["video"] in names]
    expected = sum(len(v.frame_paths) for v in index.videos)
    if len(rows) != expected:
        raise RuntimeError("base predictions hold " + str(len(rows)) + " rows for the run's videos, expected " + str(expected))
    fold_of = {v.name: v.fold for v in index.videos}
    for r in rows:
        r["fold"] = fold_of[r["video"]]  # folds of the derived index, used by evaluate
    write_json(os.path.join(out, "predictions_base.json"),
               {"source": spec["base_predictions"], "rows": rows, "generated": datetime.now(timezone.utc).isoformat()})
    return {"videos": len(index.videos), "rows": len(rows), "kind": dataset_config["dataset"].get("kind", "cubes"),
            "out_dir": out}


# ---------------------------------------------------------------------------
# generate (vLLM)
# ---------------------------------------------------------------------------

def responses_path(out_dir, name):
    return os.path.join(out_dir, "responses", name + ".jsonl")


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _settings(config):
    m = config["model"]
    return {k: m[k] for k in ("id", "tag", "dtype", "max_model_len", "max_tokens", "temperature", "seed", "logprobs",
                              "max_pixels", "limit_mm_per_prompt")} | {"queries": config["queries"], "prompts": config["prompts"],
                                                "prompt_version": config.get("prompt_version", 1)}


class Engine:
    def __init__(self, config):
        from transformers import AutoProcessor
        from vllm import LLM, SamplingParams

        m = config["model"]
        self.config = config
        self.processor = AutoProcessor.from_pretrained(m["id"])
        self.llm = LLM(model=m["id"], dtype=m["dtype"], max_model_len=m["max_model_len"], seed=m["seed"],
                       gpu_memory_utilization=m["gpu_memory_utilization"],
                       limit_mm_per_prompt=m["limit_mm_per_prompt"],
                       mm_processor_kwargs={"max_pixels": m["max_pixels"], "min_pixels": 28 * 28 * 4})
        self.params = SamplingParams(temperature=m["temperature"], max_tokens=m["max_tokens"],
                                     logprobs=m["logprobs"], seed=m["seed"])

    def text(self, content):
        messages = [{"role": "user", "content": content}]
        return self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def request(self, kind, prompt, images, fps):
        """images: list of HxWx3 uint8 arrays (clip: the video frames)."""
        from PIL import Image

        if kind == "clip":
            content = [{"type": "video"}, {"type": "text", "text": prompt}]
            return {"prompt": self.text(content), "multi_modal_data": {"video": np.stack(images)},
                    "mm_processor_kwargs": {"fps": fps}}
        if kind == "frame":
            content = [{"type": "image"}, {"type": "text", "text": prompt}]
            return {"prompt": self.text(content), "multi_modal_data": {"image": Image.fromarray(images[0])}}
        raise ValueError(kind)

    def video_request(self, prompt, labelled):
        """labelled: list of (frame_number, HxWx3 array)."""
        from PIL import Image

        content = []
        for number, image in labelled:
            content += [{"type": "text", "text": "Frame " + str(number) + ":"}, {"type": "image"}]
        content.append({"type": "text", "text": prompt})
        return {"prompt": self.text(content),
                "multi_modal_data": {"image": [Image.fromarray(image) for _, image in labelled]}}

    def run(self, requests):
        outputs = self.llm.generate(requests, self.params, use_tqdm=False)
        records = []
        for out in outputs:
            gen = out.outputs[0]
            first = gen.logprobs[0] if gen.logprobs else {}
            top = sorted(([lp.decoded_token, float(lp.logprob)] for lp in first.values()), key=lambda x: -x[1])
            records.append({"model_response": gen.text, "finish_reason": gen.finish_reason,
                            "prompt_tokens": len(out.prompt_token_ids), "completion_tokens": len(gen.token_ids),
                            "top_logprobs": top})
        return records


def load_frames(video, frames, size=None):
    from PIL import Image

    out = {}
    for f in frames:
        image = Image.open(video.frame_paths[f]).convert("RGB")
        out[f] = np.asarray(image, dtype=np.uint8)
    return out


def stage_generate(config, run):
    dataset_config, index, spec = build_index_for_run(config, run)
    kind = dataset_config["dataset"].get("kind", "cubes")
    ds = config["datasets"][kind]
    out = spec["out_dir"]
    fps = ds["fps"] / config["queries"]["clip"]["frame_step"]
    engine = Engine(config)
    settings = _settings(config)
    report = {"videos_written": 0, "videos_skipped": 0, "queries": 0, "seconds": 0.0, "by_video": {}}

    # Content-free calibration: every prompt on a blank background input.
    cf_path = responses_path(out, "_content_free")
    cf_existing = read_jsonl(cf_path)
    if cf_existing and cf_existing[0].get("settings") != settings:
        raise RuntimeError("content-free responses were made with other settings; move or delete them first")
    if config["queries"].get("content_free") and not cf_existing:
        blank = np.zeros((512, 512, 3), np.uint8) + np.array(ds["background"], np.uint8)
        requests, meta = [], []
        n_clip = config["queries"]["clip"]["frames"]
        n_video = len(video_frames(sorted(index.videos[0].frame_paths), config["queries"]["video"]["frame_step"]))
        numbers = video_frames(sorted(index.videos[0].frame_paths), config["queries"]["video"]["frame_step"])
        for q_kind in KINDS:
            for polarity in POLARITIES:
                prompt = render_prompt(config, q_kind, polarity, kind)
                if q_kind == "video":
                    requests.append(engine.video_request(prompt, [(n, blank) for n in numbers]))
                else:
                    requests.append(engine.request(q_kind, prompt, [blank] * (n_clip if q_kind == "clip" else 1), fps))
                meta.append({"query_id": "content_free_" + q_kind + "_" + polarity, "kind": q_kind, "polarity": polarity,
                             "frame_index": None, "frames": numbers if q_kind == "video" else None,
                             "n_padded_frames": 0, "prompt": prompt, "content_free": True,
                             "n_images": n_video if q_kind == "video" else (n_clip if q_kind == "clip" else 1)})
        records = engine.run(requests)
        _write_records(cf_path, meta, records, "_content_free", settings)

    for video in index.videos:
        path = responses_path(out, video.name)
        plans = plan_queries(config, video, kind)
        existing = read_jsonl(path)
        if len(existing) == len(plans) and {r["query_id"] for r in existing} == {p["query_id"] for p in plans}:
            if existing[0].get("settings") != settings:
                raise RuntimeError(video.name + ": responses were made with other settings; move or delete them first")
            report["videos_skipped"] += 1
            continue
        started = time.time()
        pixels = load_frames(video, sorted(video.frame_paths))
        requests, meta = [], []
        for p in plans:
            prompt = render_prompt(config, p["kind"], p["polarity"], kind)
            if p["kind"] == "video":
                requests.append(engine.video_request(prompt, [(f, pixels[f]) for f in p["frames"]]))
            else:
                requests.append(engine.request(p["kind"], prompt, [pixels[f] for f in p["frames"]], fps))
            meta.append(dict(p, prompt=prompt, content_free=False, n_images=len(p["frames"])))
        records = engine.run(requests)
        _write_records(path, meta, records, video.name, settings)
        elapsed = time.time() - started
        report["videos_written"] += 1
        report["queries"] += len(records)
        report["seconds"] += elapsed
        report["by_video"][video.name] = {"queries": len(records), "seconds": round(elapsed, 1),
                                          "truncated": sum(r["finish_reason"] == "length" for r in records)}
        print(video.name + ": " + str(len(records)) + " queries in " + format(elapsed, ".0f") + "s, "
              + format(len(records) / elapsed, ".2f") + " q/s", flush=True)
    report["queries_per_second"] = round(report["queries"] / report["seconds"], 3) if report["seconds"] else None
    report["generated"] = datetime.now(timezone.utc).isoformat()
    write_json(os.path.join(out, "generate_report.json"), report)
    return report


def _write_records(path, meta, records, video_name, settings):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".partial"
    with open(tmp, "w") as fh:
        for m, r in zip(meta, records):
            fh.write(json.dumps(dict(m, video=video_name, settings=settings, **r)) + "\n")
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# merge
# ---------------------------------------------------------------------------

def mllm_stage_merge(config, run):
    import probes as RL

    dataset_config, index, spec = build_index_for_run(config, run)
    out = spec["out_dir"]
    min_mass = config["scoring"]["min_yes_no_mass"]
    payload = json.load(open(os.path.join(out, "predictions_base.json")))
    rows = payload["rows"]
    by_key = {(r["video"], r["frame_index"]): r for r in rows}
    table, video_level = [], {}

    for video in index.videos:
        records = read_jsonl(responses_path(out, video.name))
        plans = plan_queries(config, video, dataset_config["dataset"].get("kind", "cubes"))
        if {r["query_id"] for r in records} != {p["query_id"] for p in plans}:
            raise RuntimeError(video.name + ": responses incomplete (" + str(len(records)) + " of " + str(len(plans)) + ")")
        frames = sorted(video.frame_paths)
        scores = {}
        for rec in records:
            if rec["kind"] == "video":
                parsed = score_video_answer(rec, rec["polarity"], frames, min_mass)
                score = intersect_score(parsed, rec["polarity"])
                scores[("video", rec["polarity"])] = (score, parsed["predicted_frames"])
                label = video.video_label
            else:
                parsed = yes_no(rec["model_response"], rec["top_logprobs"], min_mass)
                score = intersect_score(parsed, rec["polarity"])
                scores[(rec["kind"], rec["polarity"], rec["frame_index"])] = score
                label = video.labels[rec["frame_index"]]
            table.append(_table_row(rec, parsed, score, label, video))
        v_direct, v_frames = scores[("video", "direct")]
        v_flipped, v_frames_flipped = scores[("video", "flipped")]
        video_score = polarity_average(v_direct, v_flipped)
        video_level[video.name] = {"condition": video.condition, "group": video.seed, "video_label": video.video_label,
                                   "video_direct": v_direct, "video_flipped": v_flipped, "video_score": video_score,
                                   "predicted_frames_direct": v_frames, "predicted_frames_flipped": v_frames_flipped,
                                   "true_intervals": video.intervals()}
        for f in frames:
            row = by_key[(video.name, f)]
            for q_kind in ("clip", "frame"):
                d, fl = scores[(q_kind, "direct", f)], scores[(q_kind, "flipped", f)]
                row[mllm_column(config, q_kind + "_direct")] = d
                row[mllm_column(config, q_kind + "_flipped")] = fl
                row[mllm_column(config, q_kind)] = polarity_average(d, fl)
            row["mllm_clip_n_padded"] = clip_frames(frames, f, config["queries"]["clip"]["frames"],
                                                    config["queries"]["clip"]["frame_step"])[1]
            row[mllm_column(config, "video_ranges")] = None if v_frames is None else float(f in set(v_frames))
            row[mllm_column(config, "video_ranges_flipped")] = None if v_frames_flipped is None else float(f in set(v_frames_flipped))
            row[mllm_column(config, "video_score")] = video_score

    for rec in read_jsonl(responses_path(out, "_content_free")):
        parsed = yes_no(rec["model_response"], rec["top_logprobs"], min_mass) if rec["kind"] != "video" else \
            score_video_answer(rec, rec["polarity"], rec["frames"], min_mass)
        table.append(_table_row(rec, parsed, intersect_score(parsed, rec["polarity"]), None, None))

    payload["rows"] = rows
    payload["zero_shot_mllm"] = {"settings": _settings(config), "run": run,
                                 "generated": datetime.now(timezone.utc).isoformat()}
    RL.write_json(os.path.join(out, "predictions_mllm.json"), payload)
    RL.write_json(os.path.join(out, "video_level_mllm.json"), video_level)
    with open(os.path.join(out, "responses_table.jsonl"), "w") as fh:
        for t in table:
            fh.write(json.dumps(t) + "\n")
    primary = mllm_column(config, "clip")
    return {"rows": len(rows), "rows_with_primary": sum(r.get(primary) is not None for r in rows),
            "responses": len(table)}


def _table_row(rec, parsed, score, label, video):
    return {
        "video": rec["video"], "condition": video.condition if video else None, "group": str(video.seed) if video else None,
        "query_id": rec["query_id"], "query_kind": rec["kind"], "polarity": rec["polarity"],
        "content_free": rec.get("content_free", False), "frame_index": rec["frame_index"],
        "frames_shown": rec["frames"], "n_padded_frames": rec["n_padded_frames"], "label": label,
        "prompt": rec["prompt"], "model_response": rec["model_response"], "finish_reason": rec["finish_reason"],
        "prompt_tokens": rec["prompt_tokens"], "completion_tokens": rec["completion_tokens"],
        "first_token_top_logprobs": json.dumps(rec["top_logprobs"]),
        "answer": parsed["answer"], "parse_ok": parsed["parse_ok"], "p_yes": parsed["p_yes"],
        "yes_no_mass": parsed["yes_no_mass"], "intersect_score": score,
        "predicted_frames": parsed.get("predicted_frames"), "n_ranges": parsed.get("n_ranges"),
        "n_out_of_range": parsed.get("n_out_of_range"), "range_conflict": parsed.get("conflict"),
        "localisation_parse_ok": parsed.get("localisation_parse_ok"),
    }


# ---------------------------------------------------------------------------
# compare
# ---------------------------------------------------------------------------

def mllm_stage_compare(config, run):
    import metrics as M
    import probes as RL

    dataset_config, index, spec = build_index_for_run(config, run)
    out = spec["out_dir"]
    ev = dataset_config["evaluation"]
    rows = json.load(open(os.path.join(out, "predictions_mllm.json")))["rows"]
    for r in rows:
        if isinstance(r["slices"], str):
            r["slices"] = r["slices"].split(",")
    all_rows = rows
    # Every column is compared on the same frames: those with a primary score.
    rows = [r for r in rows if r.get(mllm_column(config, "clip")) is not None]
    group_of = {v.name: v.seed for v in index.videos}
    eligible = {v.name for v in index.videos if len(v.interior_negatives()) >= ev.get("min_interior_negatives", 3)}
    resamples, seed = ev.get("bootstrap_resamples", 2000), ev.get("bootstrap_seed", 0)
    mllm_cols = [mllm_column(config, n) for n in ("clip", "clip_direct", "clip_flipped", "frame", "frame_direct",
                                             "frame_flipped", "video_ranges")]
    shortcut_cols = sorted({k for r in rows for k in r if k.startswith("p_shortcut_") and r[k] is not None})
    probe_cols = sorted({k for r in rows for k in r if k.startswith("p_") and not k.startswith("p_shortcut_")
                         and not k.startswith("p_zeroshot_") and r[k] is not None})

    def per_video(name, subset=None):
        subset = rows if subset is None else subset
        if name == "reference_negative_frame_index":
            scored = [dict(r, score=-r["frame_index"]) for r in subset if "interior" in r["slices"] and r["video"] in eligible]
        else:
            scored = [dict(r, score=r[name]) for r in subset
                      if "interior" in r["slices"] and r["video"] in eligible and r.get(name) is not None]
        return M.per_video_auroc(scored)

    names = mllm_cols + shortcut_cols + probe_cols + ["reference_negative_frame_index"]
    pv = {n: per_video(n) for n in names}
    summary = {n: M.grouped_bootstrap_ci(list(v.values()), [group_of[k] for k in v], n_resamples=resamples, seed=seed)
               for n, v in pv.items() if v}
    result = {"run": run, "n_rows": len(rows), "n_primary_videos": len(eligible),
              "per_video_interior_auroc": summary, "paired": {}}
    floor_cands = [c for c in shortcut_cols + ["reference_negative_frame_index"] if c in summary]
    probe_cands = [c for c in probe_cols if c in summary]
    against = {}
    if floor_cands:
        against["best_shortcut"] = max(floor_cands, key=lambda c: summary[c]["mean"])
    if "p_shortcut_joint" in summary:
        against["joint_shortcut"] = "p_shortcut_joint"
    # Probe comparator; every probe is also paired below, none max-selected.
    probe = config["scoring"]["probe_comparator"]
    if probe in summary:
        against["comparator_probe"] = probe
    result["comparators"] = against
    for s in (mllm_column(config, "clip"), mllm_column(config, "frame")):
        for label, c in list(against.items()) + [("probe", c) for c in probe_cands if c != probe]:
            common = sorted(set(pv.get(s, {})) & set(pv.get(c, {})))
            if common:
                diffs = [pv[s][n] - pv[c][n] for n in common]
                ci = M.grouped_bootstrap_ci(diffs, [group_of[n] for n in common], n_resamples=resamples, seed=seed)
                result["paired"][s + " minus " + label + " (" + c + ")"] = ci

    # Padding sensitivity: primary on clips with no padded slot.
    unpadded = [r for r in rows if r.get("mllm_clip_n_padded") == 0]
    pv_unpadded = {n: per_video(n, unpadded) for n in (mllm_column(config, "clip"), "reference_negative_frame_index")}
    result["primary_unpadded_only"] = {
        n: M.grouped_bootstrap_ci(list(v.values()), [group_of[k] for k in v], n_resamples=resamples, seed=seed)
        for n, v in pv_unpadded.items() if v}
    result["n_rows_dropped_no_primary"] = len(all_rows) - len(rows)

    # Pooled frame AUROC per slice for the MLLM columns and the floors.
    pooled = {}
    for slice_name in RL.slices_for(dataset_config):
        sub = [r for r in rows if slice_name in r["slices"]]
        pooled[slice_name] = {"n_frames": len(sub)}
        for c in mllm_cols + shortcut_cols:
            sc = [r for r in sub if r.get(c) is not None]
            if len(sc) >= 20 and 0 < np.mean([r["label"] for r in sc]) < 1:
                pooled[slice_name][c] = M.auroc([r[c] for r in sc], [r["label"] for r in sc])
    result["pooled_auroc"] = pooled

    # Video level: detection from the video query, beside the condition-only baseline.
    vl = json.load(open(os.path.join(out, "video_level_mllm.json")))
    labels = [v["video_label"] for v in vl.values()]
    scored = [(v["video_score"], v["video_label"]) for v in vl.values() if v["video_score"] is not None]
    by_name = {v.name: v for v in index.videos}
    result["video_level"] = {
        "n_videos": len(vl), "n_positive": int(sum(labels)),
        "auroc_video_score": M.auroc([s for s, _ in scored], [l for _, l in scored]) if 0 < np.mean([l for _, l in scored] or [0]) < 1 else None,
        "accuracy_at_0.5": round(float(np.mean([(s > 0.5) == l for s, l in scored])), 4) if scored else None,
        "condition_only_accuracy": round(float(np.mean([int(by_name[n].can_violate) == v["video_label"] for n, v in vl.items()])), 4),
        "answers": {n: {"condition": v["condition"], "label": v["video_label"], "direct": v["video_direct"], "flipped": v["video_flipped"],
                        "predicted_frames_direct": v["predicted_frames_direct"], "true_intervals": v["true_intervals"]}
                    for n, v in vl.items()},
    }

    # Controls: Yes rate by condition and prompt, polarity consistency, content-free prior.
    table = read_jsonl(os.path.join(out, "responses_table.jsonl"))
    controls = {"yes_rate_by_condition": {}, "polarity_consistency": {}, "content_free": {}}
    for t in table:
        if t["content_free"]:
            controls["content_free"][t["query_kind"] + "_" + t["polarity"]] = {
                "answer": t["answer"], "p_yes": t["p_yes"], "model_response": t["model_response"]}
            continue
        key = t["query_kind"] + "_" + t["polarity"]
        block = controls["yes_rate_by_condition"].setdefault(t["condition"], {}).setdefault(key, [0, 0])
        if t["parse_ok"]:
            block[0] += t["answer"] == YES
            block[1] += 1
    for condition, blocks in controls["yes_rate_by_condition"].items():
        for key, (y, n) in list(blocks.items()):
            blocks[key] = {"yes_rate": round(y / n, 4) if n else None, "n": n}
    pairs = {}
    for t in table:
        if not t["content_free"] and t["parse_ok"] and t["query_kind"] in ("clip", "frame"):
            pairs.setdefault((t["query_kind"], t["video"], t["frame_index"]), {})[t["polarity"]] = t["answer"]
    for q_kind in ("clip", "frame"):
        both = [p for (k, _, _), p in pairs.items() if k == q_kind and len(p) == 2]
        # Consistent: "yes, intersecting" with "no, not all separate", or the reverse.
        controls["polarity_consistency"][q_kind] = round(float(np.mean([p["direct"] != p["flipped"] for p in both])), 4) if both else None
    # Valid-contact false-positive rate: conditions that never violate.
    fpr = {}
    for q_kind in ("clip", "frame"):
        col = mllm_column(config, q_kind)
        clean = [r[col] for r in rows if not by_name[r["video"]].can_violate and r.get(col) is not None]
        fpr[q_kind + "_frames_above_0.5"] = round(float(np.mean([s > 0.5 for s in clean])), 4) if clean else None
    clean_videos = [v for n, v in vl.items() if not by_name[n].can_violate and v["video_score"] is not None]
    fpr["videos_score_above_0.5"] = round(float(np.mean([v["video_score"] > 0.5 for v in clean_videos])), 4) if clean_videos else None
    controls["valid_contact_false_positive_rate"] = fpr
    answers = {}
    for t in table:
        if not t["content_free"]:
            key = t["query_kind"] + "_" + t["polarity"]
            answers.setdefault(key, {})
            answers[key][t["answer"]] = answers[key].get(t["answer"], 0) + 1
    controls["answer_distribution"] = answers
    markers = config["scoring"].get("format_copy_markers", [])
    video_answers = [t for t in table if not t["content_free"] and t["query_kind"] == "video"]
    copies = [t for t in video_answers if any(m in (t["model_response"] or "") for m in markers)]
    controls["format_example_copy"] = {"n_video_answers": len(video_answers), "n_copied": len(copies),
                                       "rate": round(len(copies) / len(video_answers), 4) if video_answers else None,
                                       "markers": markers}
    result["controls"] = controls

    # Validity rules. A null is read as
    # "fails to localise" only if both hold.
    from scipy.stats import spearmanr

    rules = config["scoring"]["validity"]
    validity = {"polarity_consistency": controls["polarity_consistency"], "direct_flipped_spearman": {}}
    follows = True
    for q_kind in ("clip", "frame"):
        d = [r[mllm_column(config, q_kind + "_direct")] for r in all_rows]
        fl = [r[mllm_column(config, q_kind + "_flipped")] for r in all_rows]
        both = [(a, b) for a, b in zip(d, fl) if a is not None and b is not None]
        rho = float(spearmanr([a for a, _ in both], [b for _, b in both])[0]) if len(both) > 2 else None
        validity["direct_flipped_spearman"][q_kind] = rho
        cons = controls["polarity_consistency"][q_kind]
        follows &= cons is not None and cons >= rules["min_polarity_consistency"] and rho is not None and rho > 0
    severity = config["scoring"]["severity_column"][dataset_config["dataset"].get("kind", "cubes")]
    primary = mllm_column(config, "clip")
    positives = [r for r in rows if r["label"] == 1 and r.get(severity) is not None]
    clean = [r for r in rows if not by_name[r["video"]].can_violate]
    control = {"severity_column": severity, "n_severe": 0, "n_clean": len(clean)}
    passes = False
    if positives and clean:
        cut = float(np.quantile([r[severity] for r in positives], 2 / 3))
        severe = [r for r in positives if r[severity] >= cut]
        sub = severe + clean
        scores, labels = [r[primary] for r in sub], [1] * len(severe) + [0] * len(clean)
        ci = M.grouped_bootstrap_metric(scores, labels, [group_of[r["video"]] for r in sub],
                                        n_resamples=ev.get("slice_bootstrap_resamples", 200), seed=seed)
        floors = {c: M.auroc([r[c] for r in sub], labels) for c in ("p_shortcut_condition", "p_shortcut_frame_index")
                  if all(r.get(c) is not None for r in sub)}
        control.update(n_severe=len(severe), severity_cut=cut, cross_condition_auroc=M.auroc(scores, labels),
                       cross_condition_auroc_ci=ci, cross_condition_floors_same_subset=floors,
                       note="cross-simulator version can pass on simulator appearance; reported only")
        # Deciding version: within each violating video, severe positives
        # against that video's own negatives, so simulator and scene are constant.
        severe_keys = {(r["video"], r["frame_index"]) for r in severe}
        within = [r for r in rows if by_name[r["video"]].can_violate
                  and ((r["video"], r["frame_index"]) in severe_keys or r["label"] == 0)]
        pv_s = M.per_video_auroc([dict(r, score=r[primary]) for r in within])
        pv_t = M.per_video_auroc([dict(r, score=-r["frame_index"]) for r in within])
        wci = M.grouped_bootstrap_ci(list(pv_s.values()), [group_of[k] for k in pv_s], n_resamples=resamples, seed=seed) if pv_s else None
        control.update(within_video_auroc=wci, within_video_n_videos=len(pv_s),
                       within_video_frame_index_reference=M.grouped_bootstrap_ci(
                           list(pv_t.values()), [group_of[k] for k in pv_t], n_resamples=resamples, seed=seed) if pv_t else None)
        passes = bool(wci) and wci["lo"] > rules["positive_control_min_ci_lo"]
    validity["positive_control"] = control
    validity["positive_control_available"] = control["n_severe"] > 0
    validity["follows_question"] = bool(follows)
    validity["positive_control_passes"] = bool(passes)
    validity["reading"] = ("does not follow the question" if not follows else
                           "positive control unavailable (no severity values)" if control["n_severe"] == 0 else
                           "null interpretable as 'fails to localise'" if passes else
                           "does not respond to the most severe cases")
    result["validity"] = validity
    result["generated"] = datetime.now(timezone.utc).isoformat()
    RL.write_json(os.path.join(out, "mllm_comparison.json"), result)
    return result


def mllm_main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.path.join(REPO, "configs", "mllm.yaml"))
    ap.add_argument("--run", required=True)
    ap.add_argument("--model", default=None, help="model tag from configs/mllm.yaml models (default: default_model)")
    ap.add_argument("--stage", required=True, choices=["prepare", "generate", "merge", "compare"])
    args = ap.parse_args()
    config = select_model(load_yaml(args.config), args.model)
    if args.stage == "prepare":
        print(json.dumps(stage_prepare(config, args.run)))
    elif args.stage == "generate":
        print(json.dumps({k: v for k, v in stage_generate(config, args.run).items() if k != "by_video"}))
    elif args.stage == "merge":
        print(json.dumps(mllm_stage_merge(config, args.run)))
    else:
        r = mllm_stage_compare(config, args.run)
        print(json.dumps({k: r[k] for k in ("per_video_interior_auroc", "paired", "comparators")}, indent=1, default=str))
    return 0


####################################################################################################
# Probe predictions subset to a zero-shot run's videos
####################################################################################################
# Write a subset run's predictions.json as an existing run's rows for its videos only
# (dataset.source_predictions), so a zero-shot subset run can be merged and
# evaluated against probes it did not fit. Refuses if any of its videos is missing or short.

import argparse
import json
import os
import sys
from datetime import datetime, timezone

import probes as RL  # noqa: E402


def subset_main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    config = RL.load_config(args.config)
    index = RL.build_index(config)
    source = config["dataset"]["source_predictions"]
    with open(source) as fh:
        payload = json.load(fh)
    names = {v.name for v in index.videos}
    rows = [r for r in payload["rows"] if r["video"] in names]
    n_frames = config["dataset"]["frames_per_video"]
    counts = {n: sum(r["video"] == n for r in rows) for n in names}
    short = {n: c for n, c in counts.items() if c != n_frames}
    if short:
        raise RuntimeError("videos missing or short in " + source + ": " + str(short))
    out = os.path.join(config["output"]["dir"], "predictions.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    RL.write_json(out, {"generated": datetime.now(timezone.utc).isoformat(), "source": source,
                        "config": payload.get("config"), "rows": rows})
    print(json.dumps({"videos": len(names), "rows": len(rows), "source": source, "written": out}))
    return 0


####################################################################################################
# Zero-shot 3: diffusion denoising loss, video lists
####################################################################################################
# Manifests for the diffusion denoising-loss scorer (src/xbench/diffusion_denoising_loss_animatediff.py).
#
# One JSON list per run. Each item: video_id (file-safe), pair_id (shared by every video that must see the same noise),
# group (scenario or "drape"), role ("valid" or "violating"), kind (violation type), and either "mp4" or "frames".
# On LikePhys one valid video is compared with several violating ones, so pair_id is the subgroup.
#
# Usage:
#   python src/xbench/diffusion_manifests.py likephys --root <LikePhys bench dir> --scenarios ball_drop,flag --out m.json
#   python src/xbench/diffusion_manifests.py drape --root <cloth_drape dir> --every 25 --out m.json
#   python src/xbench/diffusion_manifests.py twist --root <cloth_triplets dir> --every 8 --out m.json
#
# Twist: each scene (triplet) is simulated with IPC (never violates) and twice with Unreal ChaosFlesh (collisions on, collisions
# off). The IPC video is the valid one and each ChaosFlesh video is a violating one; all three share pair_id, so they see the
# same noise. Camera and light are identical within a triplet. A ChaosFlesh video with no violating frame keeps its own kind
# ("<member>_no_violation"). In the official protocol every window of a scene reuses the same ten noise tensors.

import argparse, csv, json, os, re, sys

import probes as BM  # noqa: E402

DRAPE = re.compile(r"^(d\d+_\d+obj)_(\d+)pass$")


def likephys(root, scenarios):
    videos, pairs = BM.likephys(root)
    BM.check_likephys(videos, pairs)
    found = {v["scenario"] for v in videos}
    missing = sorted(set(scenarios) - found)
    if missing:
        raise SystemExit(f"scenarios not in the data: {missing}; available: {sorted(found)}")
    def rank(path):   # LikePhys evaluator.py L707-713 seeds the noise with seed + position of the subgroup in sorted(os.listdir(scenario_dir))
        gdir = os.path.dirname(path)
        return sorted(os.listdir(os.path.dirname(gdir))).index(os.path.basename(gdir))
    return [{"video_id": v["video_id"].replace("/", "__"), "pair_id": v["unit"], "group": v["scenario"],
             "role": "valid" if v["violation"] == "valid" else "violating", "kind": v["violation"],
             "violation_class": v["violation_class"], "noise_seed_offset": rank(v["path"]), "mp4": v["path"]}
            for v in videos if v["scenario"] in scenarios]


def drape(root, every, limit):
    scenes = {}
    for name in sorted(os.listdir(root)):
        m = DRAPE.match(name)
        if m and os.path.isdir(os.path.join(root, name, "render_config", "frames")):
            scenes.setdefault(m[1], {})[int(m[2])] = name
    items = []
    keep = [s for s in sorted(scenes) if len(scenes[s]) == 2 and 0 in scenes[s]][::every]
    for scene in keep[:limit] if limit else keep:
        for k, name in sorted(scenes[scene].items()):
            fdir = os.path.join(root, name, "render_config", "frames")
            frames = sorted(os.path.join(fdir, f) for f in os.listdir(fdir) if f.endswith(".png"))
            labels = [f.rsplit("_", 1)[1][:-4] for f in frames]          # frame_0001_OK.png -> OK
            items.append({"video_id": name, "pair_id": scene, "group": "drape", "role": "valid" if k == 0 else "violating", "noise_seed_offset": len(items) // 2,
                          "kind": "pass_through" if k else "valid", "frames": frames,
                          "frame_labels": [int(x == "INTERSECT") for x in labels]})
    return items


def twist(root, every, limit):
    rows = list(csv.DictReader(open(os.path.join(root, "manifest.csv"))))
    dropped = [f"{r['name']}: status {r['status']}" for r in rows if r["status"] != "ok"]
    scenes = {}
    for r in rows:
        if r["status"] == "ok":
            scenes.setdefault(int(r["triplet_id"]), {})[r["member"]] = r["name"]
    def load(name):
        d = os.path.join(root, name, "render_config"); fdir = os.path.join(d, "frames")
        frames = sorted(os.path.join(fdir, f) for f in os.listdir(fdir) if f.endswith(".png"))
        lab = sorted(csv.DictReader(open(os.path.join(d, "labels.csv"))), key=lambda r: int(r["frame_index"]))
        assert len(lab) == len(frames), (name, len(lab), len(frames))
        for f, r in zip(frames, lab):                         # frame_0012_OK.png must be row frame_index 12 with label OK
            _, number, label = os.path.basename(f)[:-4].split("_")
            assert int(number) == int(r["frame_index"]) and label == r["label"], f"{name}: {os.path.basename(f)} against labels.csv row {r['frame_index']},{r['label']}"
        cam = json.load(open(os.path.join(root, name, "render_config.json")))["camera"]
        return frames, [int(r["label"] == "INTERSECT") for r in lab], [int(r["violation_visible"]) for r in lab], cam, [int(r["visible_violation_pixels"]) for r in lab]
    items = []
    for t in sorted(scenes):
        if "ipc" not in scenes[t]:
            dropped.append(f"triplet {t}: no IPC video")
    keep = [t for t in sorted(scenes) if "ipc" in scenes[t]][::every]
    for t in keep[:limit] if limit else keep:
        loaded = {m: load(n) for m, n in scenes[t].items()}
        assert len({json.dumps(v[3], sort_keys=True) for v in loaded.values()}) == 1, f"triplet {t}: cameras differ"
        assert not any(loaded["ipc"][1]), f"triplet {t}: the IPC video has violating frames"
        for m in ("ipc", "chaos_collisions_on", "chaos_collisions_off"):
            if m not in loaded:
                dropped.append(f"triplet {t}: no {m} video"); continue
            frames, labels, visible, _, pixels = loaded[m]
            # A ChaosFlesh video with no violating frame is kept under its own kind. It is scored against IPC like the others
            # (a solver-only comparison) and the analysis keeps it out of the violating-pair tables.
            kind = "valid" if m == "ipc" else m if any(labels) else m + "_no_violation"
            items.append({"video_id": scenes[t][m], "pair_id": f"t{t:04d}", "group": "twist", "role": "valid" if m == "ipc" else "violating",
                          "kind": kind, "noise_seed_offset": t,      # the triplet id, so a scene sees the same noise in a short test and in the full run
                          "frames": frames, "frame_labels": labels, "frame_violation_visible": visible, "frame_visible_violation_pixels": pixels})
    print(json.dumps({"twist_dropped": dropped, "twist_no_violation_videos": [i["video_id"] for i in items if i["kind"].endswith("_no_violation")]}))
    return items


def dmanifest_main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="which", required=True)
    a = sub.add_parser("likephys"); a.add_argument("--root", required=True); a.add_argument("--scenarios", required=True); a.add_argument("--out", required=True)
    b = sub.add_parser("drape"); b.add_argument("--root", required=True); b.add_argument("--every", type=int, default=1)
    b.add_argument("--limit", type=int, default=0); b.add_argument("--out", required=True)
    c = sub.add_parser("twist"); c.add_argument("--root", required=True); c.add_argument("--every", type=int, default=1)
    c.add_argument("--limit", type=int, default=0); c.add_argument("--out", required=True)
    args = ap.parse_args()
    items = (likephys(args.root, args.scenarios.split(",")) if args.which == "likephys" else
             drape(args.root, args.every, args.limit) if args.which == "drape" else twist(args.root, args.every, args.limit))
    ids = [i["video_id"] for i in items]
    assert len(ids) == len(set(ids)), "duplicate video ids"
    json.dump(items, open(args.out, "w"), indent=1)
    by = {}
    for i in items:
        by.setdefault(i["group"], [0, 0])[i["role"] == "violating"] += 1
    print(json.dumps({"out": args.out, "videos": len(items), "valid_and_violating_per_group": by}))


####################################################################################################
# Zero-shot 3: diffusion denoising loss, AnimateDiff scorer
####################################################################################################
# LikePhys-style denoising-loss readout for AnimateDiff SD1.5 (epsilon prediction). No training.
#
# Two protocols:
#   official   What the LikePhys evaluator does (github.com/YuanJianhao508/LikePhys, commit b482cc9): float16, one noise
#              draw per timestep from a generator seeded with seed + subgroup rank, and the network input divided by
#              sqrt(sigma_999^2 + 1) at EVERY timestep (the scheduler's step index is never reset). The score is the
#              float16 MSE between the noise and the guided prediction, averaged over ten timesteps.
#              The same noise is also run through the correct input scaling ("rescaled"), so the two can be compared
#              directly; they must agree at t = 999.
#   corrected  float32, correct input scaling, noise seeded per (seed, pair, clip, timestep, draw) so more draws nest.
#
# One JSON per video with losses per timestep and latent frame for the prompt, the negative prompt and their guided
# mix, plus VAE-only controls. Resumable: a video is skipped when its stored hash matches (config, inputs, code, versions).
# Manifest: see diffusion_manifests.py.

import argparse, hashlib, json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as Fn
from PIL import Image

OFFICIAL_T = "999,899,799,699,599,499,399,299,199,99"   # evaluator.py L363-373: set_timesteps is never called
NEGATIVE = "worst quality, inconsistent motion, blurry, jittery, distorted"                 # evaluator.py L73
PROMPTS = {  # evaluator.py get_prompt, L34-75, verbatim; keys are our data folder names without "_videos"
    "ball_drop": "ball dropping and colliding with the ground, in empty background",
    "ball_collision": "two balls colliding with each other",
    "block_slide": "a block sliding on a slope",
    "flag": "a piece of cloth waving in the wind",                         # "Cloth Waving" in LikePhys Table 1
    "cloth_drape": "a piece of cloth dropping to the obstacle on the ground",
}
EXPECTED_FRAMES = {"drape": 101, "twist": 126}                          # LikePhys groups: any length of at least num_frames


def dloss_load_frames(item):
    if "frames" in item:
        return [Image.open(p).convert("RGB") for p in item["frames"]]
    from diffusers.utils import load_video                 # imageio reader; returns PIL images
    return [f.convert("RGB") for f in load_video(item["mp4"])]


def clip_indices(n, a):
    if a.clips == "whole":                                  # evaluator.py L94-97
        return [np.round(np.linspace(0, n - 1, a.num_frames)).astype(int).tolist()]
    span = (a.num_frames - 1) * a.stride + 1                # fixed-stride windows
    return [list(range(s, s + span, a.stride)) for s in range(0, n - span + 1, a.hop)]


def to_tensor(frames, size):                                # [F, 3, H, W] in [-1, 1]; plain resize, no crop
    arr = np.stack([np.asarray(f if f.size == (size, size) else f.resize((size, size), Image.BICUBIC), np.float32) for f in frames])
    return torch.from_numpy(arr).permute(0, 3, 1, 2) / 127.5 - 1.0


def alphas_cumprod(cfg, schedule):
    """scaled_linear: the base model's scheduler config (Realistic Vision; what the LikePhys evaluator runs with).
    linear: what the AnimateDiff motion module was trained and is sampled with (AnimateDiff configs/training/v1/training.yaml
    and configs/inference/inference-v2.yaml: beta_schedule "linear", same beta_start and beta_end)."""
    assert cfg["beta_schedule"] == "scaled_linear" and cfg.get("prediction_type", "epsilon") == "epsilon", dict(cfg)
    assert abs(cfg["beta_start"] - 0.00085) < 1e-9 and abs(cfg["beta_end"] - 0.012) < 1e-9, dict(cfg)
    n = cfg["num_train_timesteps"]
    betas = (torch.linspace(cfg["beta_start"] ** 0.5, cfg["beta_end"] ** 0.5, n, dtype=torch.float32) ** 2 if schedule == "scaled_linear"
             else torch.linspace(cfg["beta_start"], cfg["beta_end"], n, dtype=torch.float32))
    return torch.cumprod(1.0 - betas, 0)


def sha(*parts):
    h = hashlib.sha256()
    for p in parts:
        h.update(p if isinstance(p, bytes) else str(p).encode())
    return h.hexdigest()


def inputs_signature(item):
    paths = item.get("frames") or [item["mp4"]]
    return sha(*[f"{p}:{os.path.getsize(p)}" for p in paths])


def atomic_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


@torch.no_grad()
def dloss_main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--protocol", choices=("official", "corrected"), required=True)
    ap.add_argument("--adapter", default="guoyww/animatediff-motion-adapter-v1-5-2")        # evaluator.py L883
    ap.add_argument("--base", default="SG161222/Realistic_Vision_V5.1_noVAE")                # evaluator.py L884-885
    ap.add_argument("--drape-prompt", "--ipeval-prompt", dest="drape_prompt", default=None, help="text prompt for the IPEval groups (drape, twist); '' is the empty prompt")
    ap.add_argument("--guidance", type=float, default=7.5)                                   # evaluator.py L888
    ap.add_argument("--timesteps", default=OFFICIAL_T)
    ap.add_argument("--n-noise", type=int, default=1); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num-frames", type=int, default=16); ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--clips", choices=("whole", "windows"), default="whole")
    ap.add_argument("--stride", type=int, default=3); ap.add_argument("--hop", type=int, default=24)
    ap.add_argument("--self-check-videos", type=int, default=0, help="for the first N videos: recompute and require identical losses, and score a frame-shuffled copy")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--beta-schedule", choices=("scaled_linear", "linear"), default="scaled_linear", help="noise schedule of the corrected protocol; the official protocol uses scaled_linear")
    ap.add_argument("--spatial-map", type=int, default=0, help="if N > 0: also save the squared error on an N x N grid per latent frame (guided and prompt) to <video_id>.spatial_loss.npz")
    a = ap.parse_args()
    official = a.protocol == "official"
    if official:
        assert a.n_noise == 1 and a.timesteps == OFFICIAL_T and a.beta_schedule == "scaled_linear", "the official protocol fixes these"   # --clips windows keeps the official scoring and applies it to fixed-stride windows (not part of LikePhys)
    os.makedirs(a.out, exist_ok=True)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False

    import diffusers
    from diffusers import AnimateDiffPipeline, MotionAdapter
    from diffusers.utils.torch_utils import randn_tensor
    dev = torch.device("cuda"); dt = torch.float16 if official else torch.float32
    gpu = torch.cuda.get_device_name(0)
    config = {k: v for k, v in vars(a).items() if k not in ("manifest", "out", "limit", "self_check_videos")}
    env = {"torch": torch.__version__, "diffusers": diffusers.__version__, "gpu": gpu, "script_sha256": sha(open(os.path.abspath(__file__), "rb").read())}
    print(json.dumps({"config": config, "env": env}), flush=True)

    adapter = MotionAdapter.from_pretrained(a.adapter, torch_dtype=dt)
    pipe = AnimateDiffPipeline.from_pretrained(a.base, motion_adapter=adapter, torch_dtype=dt).to(dev)
    pipe.vae.enable_slicing()                                # evaluator.py L889
    unet, vae, sf = pipe.unet.eval(), pipe.vae.eval(), pipe.vae.config.scaling_factor
    ac = alphas_cumprod(pipe.scheduler.config, a.beta_schedule)
    sigma = ((1 - ac) / ac).sqrt()                           # float32 table, sigma[t] for training timestep t
    divisor = float((sigma[-1] ** 2 + 1) ** 0.5)             # what the official run divides by at every timestep
    ts = [int(t) for t in a.timesteps.split(",")]
    print(json.dumps({"scaling_factor": sf, "sigma": {t: round(float(sigma[t]), 4) for t in ts}, "official_divisor": round(divisor, 4),
                      "unet_dtype": str(unet.dtype), "vae_dtype": str(vae.dtype)}), flush=True)
    assert abs(sf - 0.18215) < 1e-6 and (a.beta_schedule != "scaled_linear" or abs(divisor - 14.649) < 0.01), (sf, divisor)

    emb_cache = {}
    def embeddings(group):
        if group not in emb_cache:
            if group in ("drape", "twist"):
                assert a.drape_prompt is not None, "pass --ipeval-prompt for the drape and twist groups"
                prompt = a.drape_prompt
            else:
                prompt = PROMPTS[group]                      # unknown group fails here
            c, n = pipe.encode_prompt(prompt, dev, 1, True, NEGATIVE)   # diffusers 0.31: (prompt_embeds, negative_prompt_embeds)
            assert c.shape == (1, 77, 768) and n.shape == c.shape, (c.shape, n.shape)
            emb_cache[group] = (prompt, c.repeat_interleave(a.num_frames, dim=0), n.repeat_interleave(a.num_frames, dim=0))
            print(json.dumps({"group": group, "prompt": prompt}), flush=True)
        return emb_cache[group]

    def guided(x_t, t, emb_c, emb_n):
        tt = torch.tensor([t], device=dev)
        e_c = unet(x_t.to(dt), tt, encoder_hidden_states=emb_c).sample
        e_n = unet(x_t.to(dt), tt, encoder_hidden_states=emb_n).sample
        return e_c, e_n, e_n + a.guidance * (e_c - e_n)      # evaluator.py L572-575: "uncond" is the negative-prompt branch

    def entry(t, k, scaling, eps, outs):
        e_c, e_n, e_g = outs
        per = lambda e: ((eps.float() - e.float()) ** 2).mean(dim=(0, 1, 3, 4)).tolist()   # noqa: E731  one value per latent frame
        rec = {"t": t, "noise": k, "scaling": scaling, "prompt": per(e_c), "negative": per(e_n), "guided": per(e_g),
               "guided_mse_native_dtype": float(Fn.mse_loss(eps.to(e_g.dtype), e_g, reduction="mean").item())}   # evaluator.py L582-584, L600
        assert all(np.isfinite(rec[v]).all() for v in ("prompt", "negative", "guided")), "non-finite loss"
        if a.spatial_map:                                    # [2 (guided, prompt), F, N, N]: channel mean, then area mean over each grid cell
            grid = lambda e: Fn.adaptive_avg_pool2d(((eps.float() - e.float()) ** 2).mean(dim=(0, 1)), a.spatial_map)   # noqa: E731
            maps.append(torch.stack([grid(e_g), grid(e_c)]).cpu().numpy().astype(np.float16))
        return rec

    maps = []                                                # filled by entry() in call order: clips, then timesteps, then draws, then scalings

    def score(item, frames, shuffle=False):
        prompt, emb_c, emb_n = embeddings(item["group"])
        clips = []; maps.clear()
        for c, idx in enumerate(clip_indices(len(frames), a)):
            order = list(np.random.default_rng(0).permutation(len(idx))) if shuffle else list(range(len(idx)))
            x = to_tensor([frames[idx[j]] for j in order], a.size).to(dev, dt)
            z = vae.encode(x).latent_dist.mode() * sf        # animatediff_pipeline.py L593-601
            assert z.shape == (a.num_frames, 4, a.size // 8, a.size // 8), z.shape
            recon = vae.decode(z / sf).sample.float()
            vae_mse = ((recon - x.float()) ** 2).mean(dim=(1, 2, 3)).tolist()     # VAE-only control, per frame
            latent_sq = (z.float() ** 2).mean(dim=(1, 2, 3)).tolist()             # latent energy control, per frame
            latent_std = float(z.float().std())
            z = z.permute(1, 0, 2, 3)[None]                  # [1, 4, F, h, w]
            losses, nh = [], hashlib.sha256()
            if official:                                     # evaluator.py L118, L375, L707-713: one CPU generator per video
                gen = torch.Generator().manual_seed(a.seed + int(item["noise_seed_offset"]))
            for t in ts:
                for k in range(a.n_noise):
                    if official:
                        eps = randn_tensor(tuple(z.shape), generator=gen, device=dev, dtype=dt)
                        nh.update(eps.float().cpu().numpy().tobytes())
                        s16 = sigma[t].to(dev, dt)
                        losses.append(entry(t, k, "official", eps, guided((z + eps * s16) / divisor, t, emb_c, emb_n)))
                        losses.append(entry(t, k, "rescaled", eps, guided((z + eps * s16) / float((sigma[t] ** 2 + 1) ** 0.5), t, emb_c, emb_n)))
                    else:
                        g = torch.Generator("cpu").manual_seed(int(sha(f"{a.seed}|{item['pair_id']}|{c}|{t}|{k}")[:8], 16))
                        eps = torch.randn(tuple(z.shape), generator=g, dtype=torch.float32)
                        nh.update(eps.numpy().tobytes()); eps = eps.to(dev)
                        x_t = ac[t].sqrt().item() * z.float() + (1 - ac[t]).sqrt().item() * eps
                        losses.append(entry(t, k, "corrected", eps, guided(x_t, t, emb_c, emb_n)))
            labels = item.get("frame_labels")
            clips.append({"clip": c, "frame_positions": [int(idx[j]) for j in order], "noise_sha256": nh.hexdigest(), "vae_mse": vae_mse,
                          "latent_sq": latent_sq, "latent_std": latent_std, "losses": losses,
                          "frame_labels": [labels[idx[j]] for j in order] if labels else None})
        return prompt, clips

    items = json.load(open(a.manifest))
    if a.limit:
        items = items[:a.limit]
    done = 0
    for n_item, item in enumerate(items):
        assert "/" not in item["video_id"], item["video_id"]
        dest = os.path.join(a.out, item["video_id"] + ".json")
        vhash = sha(json.dumps(config, sort_keys=True), json.dumps(env, sort_keys=True), item["pair_id"], item.get("noise_seed_offset"), inputs_signature(item))[:24]
        if os.path.exists(dest) and json.load(open(dest)).get("video_hash") == vhash:
            continue                                         # resumable per video
        t0 = time.time(); frames = dloss_load_frames(item)
        want = EXPECTED_FRAMES.get(item["group"])              # LikePhys videos have 56 or 60 frames; evaluator.py L94-97 samples 16 from whatever length it finds
        assert (len(frames) == want) if want else (len(frames) >= a.num_frames), f"{item['video_id']}: {len(frames)} frames, expected {want or 'at least %d' % a.num_frames}"
        src_size = frames[0].size                            # LikePhys sources are 512 or 1024 square; evaluator.py L88 resizes each frame to 512x512 with the PIL default filter (bicubic), as to_tensor does
        assert src_size[0] == src_size[1] and src_size[0] >= a.size and all(f.size == src_size for f in frames), f"{item['video_id']}: frame size {src_size}"
        prompt, clips = score(item, frames)
        if a.spatial_map:                                    # written before the JSON, which marks the video as finished
            n_entries = len(clips[0]["losses"])
            arr = np.stack(maps).reshape(len(clips), n_entries, 2, a.num_frames, a.spatial_map, a.spatial_map)
            for c in clips:                                  # the mean of a frame's grid is that frame's loss
                for j, l in enumerate(c["losses"]):
                    for v, name in enumerate(("guided", "prompt")):
                        assert np.allclose(arr[c["clip"], j, v].astype(np.float64).mean(axis=(1, 2)), l[name], rtol=5e-3, atol=1e-4), f"spatial map does not average to the frame loss ({name})"
            tmp = os.path.join(a.out, item["video_id"] + ".spatial_loss.tmp.npz")
            np.savez_compressed(tmp, loss=arr, variants=np.array(["guided", "prompt"]), t=np.array([l["t"] for l in clips[0]["losses"]]),
                                scaling=np.array([l["scaling"] for l in clips[0]["losses"]]), frame_positions=np.array([c["frame_positions"] for c in clips]))
            os.replace(tmp, os.path.join(a.out, item["video_id"] + ".spatial_loss.npz"))
        rec = {"video_id": item["video_id"], "pair_id": item["pair_id"], "group": item["group"], "role": item["role"], "kind": item["kind"],
               "n_frames": len(frames), "source_frame_size": list(src_size), "prompt": prompt, "config": config, "env": env, "video_hash": vhash, "clips": clips}
        if n_item < a.self_check_videos:                     # same-process replica, and a frame-shuffled copy
            _, again = score(item, frames)
            same = all(x["losses"] == y["losses"] for x, y in zip(clips, again))
            _, shuf = score(item, frames, shuffle=True)
            key = "official" if official else "corrected"
            m = lambda cl, v="guided": float(np.mean([np.mean(l[v]) for c in cl for l in c["losses"] if l["scaling"] == key]))   # noqa: E731
            rec["self_check"] = {"replica_identical": bool(same), "guided_ordered": m(clips), "guided_shuffled": m(shuf),
                                 "prompt_ordered": m(clips, "prompt"), "prompt_shuffled": m(shuf, "prompt")}
            print(json.dumps({"self_check": rec["self_check"], "video": item["video_id"]}), flush=True)
            assert same, "replica in the same process gave different losses"
        atomic_json(dest, rec); done += 1
        if official:                                          # free check: both scalings are the same computation at t = 999
            a0 = [l for l in clips[0]["losses"] if l["t"] == 999]
            gap = abs(a0[0]["guided_mse_native_dtype"] - a0[1]["guided_mse_native_dtype"])
            assert gap < 1e-3, f"official and rescaled losses differ at t=999 by {gap}"
        print(json.dumps({"video": item["video_id"], "clips": len(clips), "latent_std": round(clips[0]["latent_std"], 4), "seconds": round(time.time() - t0, 1),
                          "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 1)}), flush=True)
    print(json.dumps({"scored_now": done, "videos_in_manifest": len(items)}), flush=True)


####################################################################################################
# Zero-shot 3: diffusion denoising loss, pair accuracy
####################################################################################################
# Pair scores from the per-video denoising losses written by diffusion_denoising_loss_animatediff.py.
#
# A pair is one valid video and one violating video with the same pair_id. Scores are means over timesteps, noise
# draws, clips and latent frames. Keys are "<input scaling>/<variant>", for example "official/guided_mse_native_dtype"
# (the LikePhys score), "rescaled/guided", "corrected/prompt". Reported per group:
#   acc           share of pairs where the violating video has the higher loss, ties one half, 95% bootstrap over pair_ids
#   ppe_official  LikePhys Plausibility Preference Error: 100 x share of pairs with valid > violating, strictly
#                 (evaluator.py L772: a tie counts as correct)
#   ties, fragile pairs with equal scores, and pairs whose gap is under 1e-3
# Also: the same measure for VAE reconstruction error and latent energy (no diffusion model), accuracy per timestep,
# and hard failures when videos are missing, a unit lacks its valid video, or a pair saw different noise.
#
# Usage: python src/xbench/diffusion_denoising_loss_analysis.py --manifest m.json --losses <dir> --out summary.json

import argparse, json, os, sys
import numpy as np

VARIANTS = ("guided_mse_native_dtype", "guided", "prompt", "negative")
TARGET = {"ball_drop": (60.0, 36, 60), "ball_collision": (63.3, 38, 60), "block_slide": (65.0, 39, 60), "flag": (78.6, 55, 70)}  # LikePhys Table 1, AnimateDiff: PPE, errors, pairs


def video_scores(rec, clips=None):
    """Scores for one video, or for a subset of its clips (clips = list of clip records)."""
    rec = rec if clips is None else {"clips": clips}
    out = {}
    L = [l for c in rec["clips"] for l in c["losses"]]
    for sc in sorted({l["scaling"] for l in L}):
        for v in VARIANTS:
            out[f"{sc}/{v}"] = float(np.mean([np.mean(l[v]) for l in L if l["scaling"] == sc]))
        for t in sorted({l["t"] for l in L}):
            out[f"{sc}/guided@t{t}"] = float(np.mean([np.mean(l["guided"]) for l in L if l["scaling"] == sc and l["t"] == t]))
    out["vae_mse"] = float(np.mean([np.mean(c["vae_mse"]) for c in rec["clips"]]))
    out["latent_sq"] = float(np.mean([np.mean(c["latent_sq"]) for c in rec["clips"]]))
    return out


def accuracy(pairs, key, rng, n_boot=2000):
    """pairs: list of (pair_id, valid scores, violating scores). Bootstrap resamples pair_ids."""
    hit, gaps = {}, []
    for pid, a, b in pairs:
        hit.setdefault(pid, []).append(1.0 if b[key] > a[key] else 0.5 if b[key] == a[key] else 0.0); gaps.append(b[key] - a[key])
    ids = sorted(hit); per = [hit[i] for i in ids]; gaps = np.array(gaps)
    bs = [np.mean([x for j in rng.integers(0, len(ids), len(ids)) for x in per[j]]) for _ in range(n_boot)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    errors = int((gaps < 0).sum())                      # valid strictly higher: the official error count
    return {"acc": float(np.mean([x for h in per for x in h])), "ci": [float(lo), float(hi)], "n_pairs": len(gaps), "n_units": len(ids),
            "ppe_official": round(100 * errors / len(gaps), 1), "errors_official": errors, "ties": int((gaps == 0).sum()),
            "fragile_abs_gap_below_1e-3": int((np.abs(gaps) < 1e-3).sum()), "median_abs_gap": float(np.median(np.abs(gaps)))}


MIN_VIOLATING_FRAMES = 4      # of the 16 sampled frames; fixed before any twist or drape result was seen


def window_class(item, clip):
    """Class of one window of a violating video, from its frame labels.
    clean: no frame between the window's first and last frame is labelled as intersecting (sampled or not).
    violating: at least MIN_VIOLATING_FRAMES of the sampled frames show a visible violation (frame_violation_visible when
    the manifest has it, the intersection label otherwise). Everything else is mixed and is left out of both classes."""
    pos = clip["frame_positions"]; labels = item["frame_labels"]; visible = item.get("frame_violation_visible", labels)
    if not any(labels[min(pos):max(pos) + 1]):
        return "clean"
    return "violating" if sum(bool(visible[i]) for i in pos) >= MIN_VIOLATING_FRAMES else "mixed"


def window_pairs(units, recs):
    """Per window class: (pair_id, valid-window scores, violating-window scores), the same window position in both videos."""
    out, counts = {"clean": [], "violating": []}, {}
    for pid, u in sorted(units.items()):
        if len(u["valid"]) != 1:
            continue
        va = {c["clip"]: c for c in recs[u["valid"][0]["video_id"]]["clips"]}
        for it in u["violating"]:
            if not it.get("frame_labels"):
                continue
            for c in recs[it["video_id"]]["clips"]:
                k = window_class(it, c); counts[(it["kind"], k)] = counts.get((it["kind"], k), 0) + 1
                if k in out and c["clip"] in va and sorted(va[c["clip"]]["frame_positions"]) == sorted(c["frame_positions"]):
                    out[k].append((pid, video_scores(None, [va[c["clip"]]]), video_scores(None, [c]), it["kind"]))
    return out, {f"{a}/{b}": n for (a, b), n in sorted(counts.items())}


def dpairs_main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True); ap.add_argument("--losses"); ap.add_argument("--out")
    ap.add_argument("--census", action="store_true", help="no losses needed: count windows per kind and class from the manifest labels")
    ap.add_argument("--num-frames", type=int, default=16); ap.add_argument("--stride", type=int, default=3); ap.add_argument("--hop", type=int, default=12)
    a = ap.parse_args()
    items = json.load(open(a.manifest)); rng = np.random.default_rng(0)
    if a.census:
        span = (a.num_frames - 1) * a.stride + 1; counts, scenes = {}, {}
        for it in items:
            if it["role"] == "violating" and it.get("frame_labels"):
                starts = list(range(0, len(it["frame_labels"]) - span + 1, a.hop))
                for st in starts:
                    k = (it["kind"], window_class(it, {"frame_positions": list(range(st, st + span, a.stride))}))
                    counts[k] = counts.get(k, 0) + 1; scenes.setdefault(k, set()).add(it["pair_id"])
        print(json.dumps({"window_census": {f"{k[0]}/{k[1]}": {"windows": n, "scenes": len(scenes[k])} for k, n in sorted(counts.items())},
                          "windows_per_video": len(starts), "last_frame_index": starts[-1] + span - 1, "min_violating_frames": MIN_VIOLATING_FRAMES}))
        return
    assert a.losses and a.out, "--losses and --out are required without --census"
    recs, missing = {}, []
    for it in items:
        p = os.path.join(a.losses, it["video_id"] + ".json")
        if os.path.exists(p):
            recs[it["video_id"]] = json.load(open(p))
        else:
            missing.append(it["video_id"])
    noise, positions = {}, {}
    for it in items:
        if it["video_id"] in recs:
            cl = recs[it["video_id"]]["clips"]
            noise.setdefault(it["pair_id"], set()).add(tuple(c["noise_sha256"] for c in cl))
            positions.setdefault(it["pair_id"], set()).add(json.dumps([c["frame_positions"] for c in cl]))
    bad_noise = sorted(k for k, v in noise.items() if len(v) != 1)
    bad_positions = sorted(k for k, v in positions.items() if len(v) != 1)
    groups = {}
    for it in items:
        if it["video_id"] in recs:
            groups.setdefault(it["group"], {}).setdefault(it["pair_id"], {"valid": [], "violating": []})[it["role"]].append(it)
    bad_units = sorted(pid for units in groups.values() for pid, u in units.items() if len(u["valid"]) != 1 or not u["violating"])
    summary = {"n_videos": len(recs), "missing": missing, "pairs_with_different_noise": bad_noise, "pairs_with_different_frame_positions": bad_positions,
               "units_without_one_valid_video": bad_units, "video_hashes": len({r["video_hash"] for r in recs.values()}),
               "env": sorted({json.dumps(r["env"], sort_keys=True) for r in recs.values()}), "self_checks": [r["self_check"] for r in recs.values() if "self_check" in r],
               "groups": {}}
    pooled = {}
    for g, units in sorted(groups.items()):
        pairs, kinds = [], {}
        for pid, u in sorted(units.items()):
            if len(u["valid"]) != 1:
                continue
            va = video_scores(recs[u["valid"][0]["video_id"]])
            for it in u["violating"]:
                vb = video_scores(recs[it["video_id"]]); kinds.setdefault(it["kind"], []).append((pid, va, vb))
                if not it["kind"].endswith("_no_violation"):          # solver-only comparisons stay out of the violating-pair table
                    pairs.append((pid, va, vb))
        if not pairs:
            continue
        res = {k: accuracy(pairs, k, rng) for k in sorted(pairs[0][1])}
        primary = "official/guided_mse_native_dtype" if "official/guided_mse_native_dtype" in res else "corrected/guided"
        res["primary"] = primary; res["by_kind_primary"] = {k: accuracy(v, primary, rng) for k, v in sorted(kinds.items())}
        if g in TARGET:
            res["likephys_table1"] = {"ppe": TARGET[g][0], "errors": TARGET[g][1], "pairs": TARGET[g][2]}
            pooled.setdefault("errors", 0); pooled["errors"] += res[primary]["errors_official"]; pooled["pairs"] = pooled.get("pairs", 0) + res[primary]["n_pairs"]
        if any(len(recs[it["video_id"]]["clips"]) > 1 for u in units.values() for it in u["violating"]):
            wp, counts = window_pairs(units, recs)        # windowed runs: violating windows against clean windows of the same pairs
            res["windows"] = {"window_counts_by_kind_and_class": counts, "min_violating_frames": MIN_VIOLATING_FRAMES}
            for cls, lst in wp.items():
                for kind in ["all"] + sorted({x[3] for x in lst}):
                    sub = [x[:3] for x in lst if kind == x[3] or (kind == "all" and not x[3].endswith("_no_violation"))]
                    if sub:
                        res["windows"][f"{cls}/{kind}"] = {k: accuracy(sub, k, rng) for k in sorted(sub[0][1]) if "@t" not in k}
        summary["groups"][g] = res
        r = res[primary]; tgt = TARGET.get(g)
        print(f"{g:15s} {primary}: errors {r['errors_official']}/{r['n_pairs']} PPE {r['ppe_official']:5.1f}" + (f"  (Table 1: {tgt[1]}/{tgt[2]} = {tgt[0]})" if tgt else "")
              + f"  acc {r['acc']:.3f} [{r['ci'][0]:.3f}, {r['ci'][1]:.3f}] ties {r['ties']} fragile {r['fragile_abs_gap_below_1e-3']}")
        for name, w in sorted(res.get("windows", {}).items()):
            if "/" in name and primary in w:
                print(f"{'':15s} windows {name:32s} {primary}: acc {w[primary]['acc']:.3f} [{w[primary]['ci'][0]:.3f}, {w[primary]['ci'][1]:.3f}] n {w[primary]['n_pairs']} windows, {w[primary]['n_units']} scenes"
                      + "".join(f" | {k} acc {w[k]['acc']:.3f}" for k in ("rescaled/prompt", "corrected/prompt") if k in w and k != primary) + f" | vae_mse acc {w['vae_mse']['acc']:.3f}")
        for k in ("official/guided", "rescaled/guided", "rescaled/prompt", "corrected/guided", "corrected/prompt", "corrected/negative", "vae_mse", "latent_sq"):
            if k in res and k != primary:
                print(f"{'':15s} {k:22s} acc {res[k]['acc']:.3f} [{res[k]['ci'][0]:.3f}, {res[k]['ci'][1]:.3f}]  PPE {res[k]['ppe_official']:5.1f}")
    if pooled:
        pooled["ppe"] = round(100 * pooled["errors"] / pooled["pairs"], 1); pooled["likephys_table1"] = {"errors": 168, "pairs": 250, "ppe": 67.2}
        summary["pooled_replication"] = pooled; print("pooled replication scenarios:", json.dumps(pooled))
    json.dump(summary, open(a.out, "w"), indent=1)
    problems = {"missing": len(missing), "pairs_with_different_noise": len(bad_noise), "pairs_with_different_frame_positions": len(bad_positions), "units_without_one_valid_video": len(bad_units)}
    print(json.dumps({"videos": len(recs), **problems}))
    # Different frame positions within a pair are not fatal for LikePhys: its videos differ in length (56 or 60 frames) and the
    # official evaluator compares them anyway. For the IPEval groups (drape, twist) a mismatch is an error.
    ipeval_pairs = {it["pair_id"] for it in items if it["group"] in ("drape", "twist")}
    bad_ipeval_positions = [p for p in bad_positions if p in ipeval_pairs]
    if bad_ipeval_positions:
        print(json.dumps({"ipeval_pairs_with_different_frame_positions": bad_ipeval_positions}))
    if bad_ipeval_positions or any(v for k, v in problems.items() if k != "pairs_with_different_frame_positions"):
        sys.exit(3)


####################################################################################################
# Zero-shot 3: diffusion denoising loss, per-frame contrast against image-only scores
####################################################################################################
# Window and per-frame analysis of the windowed denoising losses (twist: IPC against each ChaosFlesh video of a scene).
#
# Input: the manifest and the per-video JSON files written by diffusion_denoising_loss_animatediff.py --clips windows.
# Every statistic is computed the same way for the model's loss and for scores that cannot know about intersections
# (the "blind" scores): PNG file size, Laplacian roughness, pixel motion (from the frames), and VAE reconstruction error
# and latent energy (stored by the scorer). 95% intervals are bootstraps over scenes; a model-minus-floor interval uses
# the same resampled scenes for the model and for the blind scores.
#
# Per window (a ChaosFlesh window and the IPC window at the same frames, same noise):
#   d[f]      score of the ChaosFlesh frame minus score of the IPC frame, for each of the 16 sampled frames
#   hit       1 if the mean of d is positive (ChaosFlesh has the higher score), 0.5 if zero, else 0
#   rel_gap   mean of d divided by the IPC window mean
# Window classes, from the frame labels of the ChaosFlesh video:
#   never           the video has no intersecting frame at all (solver-only comparison)
#   clean_before    no intersecting frame inside the window span, and none earlier in the video
#   clean_after     no intersecting frame inside the window span, but some earlier (the cloth has already passed through itself)
#   violating       at least T sampled frames show a visible violation (T = 4 is the stated threshold; 1 and 8 are also reported)
#   mixed           everything else
# Statistics per ChaosFlesh condition and score:
#   frame_contrast_auc   HEADLINE. In windows with at least 4 visible-violating and at least 4 unlabelled sampled frames: the
#                        probability that d on a violating frame exceeds d on a clean frame of the same window (ties one half),
#                        averaged over windows. 0.5 means the gap does not move with the violation. It has no unit, so the
#                        model and the blind scores can be compared directly.
#   frame_contrast_rel   the same windows: mean d on violating frames minus mean d on clean frames, divided by the IPC window mean
#   acc/<class>          share of windows with hit, per class; also per window position
#   d_pos                accuracy in violating windows minus accuracy in clean_before windows, within window position,
#                        positions weighted by min(n violating, n clean)
#   dose_frames, dose_pixels   Spearman correlation between rel_gap and the number of visible-violating sampled frames
#                        (or the summed visible violation pixels), within window position, positions weighted by window count
#   frame_contrast_auc/<group>   the same, for three groups of contrast windows: all_later (every violating frame comes after every
#                        clean frame), all_earlier (every violating frame comes before every clean frame), interleaved
# The blind score "frame_time" is the frame index itself (a placebo for anything that only drifts with time). Model keys ending
# in "@low_noise" (t <= 299) and "@high_noise" (t >= 399) are the same loss restricted to those timesteps.
# Floors: for the auc and the accuracies, 0.5 + the largest |blind - 0.5|; for d_pos and the dose checks, the largest |blind|.
# A blind score that separates the frames in either direction counts against the model.
#
# Usage: python src/xbench/diffusion_window_contrast_analysis.py --manifest m.json --losses <dir> --out summary.json
#            [--frames-root <local folder with the same video folders>] [--blind-cache blind.json]

import argparse, json, os
import numpy as np

MODEL_VARIANTS = ("guided", "prompt", "negative")          # stored per frame; "official/guided" is the per-frame form of the LikePhys score
STORED_BLIND = ("vae_mse", "latent_sq")
FRAME_BLIND = ("png_bytes", "laplacian_roughness", "pixel_motion")
TIME_GROUPS = ("all_later", "all_earlier", "interleaved")
THRESHOLDS = (1, 4, 8); PRIMARY_THRESHOLD = 4; MIN_FRAMES_PER_SIDE = 4


def blind_frame_scores(paths):
    """Per frame of one video: PNG bytes, mean |Laplacian| of the grey image, mean |difference to the previous frame|."""
    from PIL import Image
    grey = [np.asarray(Image.open(p).convert("L"), np.float32) for p in paths]
    lap = [float(np.abs(4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]).mean()) for g in grey]
    mot = [float(np.abs(grey[i] - grey[i - 1]).mean()) for i in range(1, len(grey))]
    return {"png_bytes": [float(os.path.getsize(p)) for p in paths], "laplacian_roughness": lap, "pixel_motion": [mot[0]] + mot}


def dframes_window_class(labels, visible, pos, threshold):
    if not any(labels):
        return "never"
    lo, hi = min(pos), max(pos)
    if not any(labels[lo:hi + 1]):
        return "clean_after" if any(labels[:lo]) else "clean_before"
    return "violating" if sum(bool(visible[i]) for i in pos) >= threshold else "mixed"


def frame_scores(rec_clip, blind, pos, violating_video):
    """All per-frame scores of one window: {key: array of 16}."""
    out = {}
    for sc in sorted({l["scaling"] for l in rec_clip["losses"]}):
        for v in MODEL_VARIANTS:
            L = [l for l in rec_clip["losses"] if l["scaling"] == sc]
            out[f"{sc}/{v}"] = np.mean([l[v] for l in L], axis=0)
            for band, keep in (("low_noise", lambda t: t <= 299), ("high_noise", lambda t: t >= 399)):
                sub = [l[v] for l in L if keep(l["t"])]
                if sub:
                    out[f"{sc}/{v}@{band}"] = np.mean(sub, axis=0)
    out["frame_time"] = np.asarray(pos, float) if violating_video else np.zeros(len(pos))   # the gap d is then the frame index
    for k in STORED_BLIND:
        out[k] = np.asarray(rec_clip[k], float)
    for k in FRAME_BLIND:
        if blind is not None:
            out[k] = np.asarray(blind[k], float)[pos]
    return out


def auc(x, y):
    """P(x > y) + 0.5 P(x == y) over all pairs."""
    diff = x[:, None] - y[None, :]
    return float(((diff > 0).sum() + 0.5 * (diff == 0).sum()) / diff.size)


def spearman(x, y):
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan
    return float(np.corrcoef(_avg_rank(x), _avg_rank(y))[0, 1])


def _avg_rank(v):
    v = np.asarray(v, float); order = np.argsort(v, kind="stable"); r = np.empty(len(v)); r[order] = np.arange(len(v))
    for u in np.unique(v):
        m = v == u; r[m] = r[m].mean()
    return r


def build_windows(items, recs, blind):
    """One row per (ChaosFlesh video, window). Per-key scalars are stored in arrays of shape [windows, keys]."""
    valid = {it["pair_id"]: it for it in items if it["role"] == "valid"}
    rows, keys = [], None
    for it in items:
        if it["role"] != "violating" or not it.get("frame_labels"):
            continue
        a_item = valid[it["pair_id"]]; ra, rb = recs[a_item["video_id"]], recs[it["video_id"]]
        assert len(ra["clips"]) == len(rb["clips"]), f"{it['video_id']}: window count differs from the IPC video"
        labels, visible = it["frame_labels"], it.get("frame_violation_visible", it["frame_labels"])
        pixels = it.get("frame_visible_violation_pixels")
        for ca, cb in zip(ra["clips"], rb["clips"]):
            pos = cb["frame_positions"]
            assert ca["clip"] == cb["clip"] and ca["frame_positions"] == pos, f"{it['video_id']} window {cb['clip']}: frame positions differ from the IPC video"
            assert ca["noise_sha256"] == cb["noise_sha256"], f"{it['video_id']} window {cb['clip']}: noise differs from the IPC video"
            fa = frame_scores(ca, blind.get(a_item["video_id"]) if blind else None, pos, False)
            fb = frame_scores(cb, blind.get(it["video_id"]) if blind else None, pos, True)
            if keys is None:
                keys = sorted(fa)
            assert sorted(fa) == keys and sorted(fb) == keys
            viol = np.array([bool(visible[i]) for i in pos]); clean = np.array([not labels[i] for i in pos])
            row = {"scene": it["pair_id"], "kind": it["kind"], "pos": cb["clip"], "n_viol": int(viol.sum()), "n_clean": int(clean.sum()),
                   "pixels": float(sum(pixels[i] for i in pos)) if pixels else np.nan,
                   "cls": {t: dframes_window_class(labels, visible, pos, t) for t in THRESHOLDS},
                   "hit": [], "rel_gap": [], "abs_gap": [], "c_auc": [], "c_rel": []}
            both = row["n_viol"] >= MIN_FRAMES_PER_SIDE and row["n_clean"] >= MIN_FRAMES_PER_SIDE
            order = np.arange(len(pos))
            row["time_group"] = None if not both else "all_later" if order[viol].min() > order[clean].max() else "all_earlier" if order[viol].max() < order[clean].min() else "interleaved"
            for k in keys:
                d = fb[k] - fa[k]; base = float(np.mean(fa[k])); m = float(np.mean(d))
                row["hit"].append(1.0 if m > 0 else 0.5 if m == 0 else 0.0); row["rel_gap"].append(m / base if base else np.nan); row["abs_gap"].append(abs(m))
                row["c_auc"].append(auc(d[viol], d[clean]) if both else np.nan)
                row["c_rel"].append((float(d[viol].mean() - d[clean].mean()) / base if base else np.nan) if both else np.nan)
            rows.append(row)
    return rows, keys


def stats(rows, keys):
    """All statistics for one set of windows: {name: array over keys}. Used for the point estimate and inside the bootstrap."""
    out = {}
    if not rows:
        return out
    A = lambda f: np.array([r[f] for r in rows], float)       # noqa: E731
    hit, rel, c_auc, c_rel = A("hit"), A("rel_gap"), A("c_auc"), A("c_rel")
    pos = np.array([r["pos"] for r in rows]); nv = np.array([r["n_viol"] for r in rows], float); px = np.array([r["pixels"] for r in rows], float)
    nan = np.full(len(keys), np.nan)
    with np.errstate(invalid="ignore"):
        ok = ~np.isnan(c_auc[:, 0])
        out["frame_contrast_auc"] = c_auc[ok].mean(0) if ok.any() else nan
        out["frame_contrast_rel"] = np.nanmean(c_rel[ok], 0) if ok.any() else nan
        tg = np.array([r["time_group"] or "" for r in rows])
        for g in TIME_GROUPS:
            out[f"frame_contrast_auc/{g}"] = c_auc[tg == g].mean(0) if (tg == g).any() else nan
        for t in THRESHOLDS:
            cls = np.array([r["cls"][t] for r in rows])
            for c in (("never", "clean_before", "clean_after", "mixed", "violating") if t == PRIMARY_THRESHOLD else ("violating",)):
                m = cls == c; name = f"acc/{c}" + ("" if t == PRIMARY_THRESHOLD else f"@threshold{t}")
                out[name] = hit[m].mean(0) if m.any() else nan
                if t == PRIMARY_THRESHOLD:
                    out[f"rel_gap/{c}"] = np.nanmean(rel[m], 0) if m.any() else nan
        cls = np.array([r["cls"][PRIMARY_THRESHOLD] for r in rows]); num = np.zeros(len(keys)); den = 0
        for p in np.unique(pos):
            v, c = (pos == p) & (cls == "violating"), (pos == p) & (cls == "clean_before")
            if v.any() and c.any():
                w = min(v.sum(), c.sum()); num += w * (hit[v].mean(0) - hit[c].mean(0)); den += w
        out["d_pos"] = num / den if den else nan
        for name, x in (("dose_frames", nv), ("dose_pixels", px)):
            num = np.zeros(len(keys)); den = np.zeros(len(keys))
            for p in np.unique(pos):
                m = (pos == p) & (cls != "never") & ~np.isnan(x)
                for j in range(len(keys)):
                    rho = spearman(x[m], rel[m, j]) if m.sum() >= 3 else np.nan
                    if not np.isnan(rho):
                        num[j] += m.sum() * rho; den[j] += m.sum()
            out[name] = np.where(den > 0, num / np.maximum(den, 1), np.nan)
    return out


def floor_of(name, values, blind_idx):
    """Direction-free floor over the blind scores for one statistic (values: array over keys)."""
    b = values[blind_idx]
    if np.all(np.isnan(b)):
        return np.nan
    centre = 0.5 if (name.startswith("acc/") or name.startswith("frame_contrast_auc")) else 0.0
    return centre + np.nanmax(np.abs(b - centre))


def analyse(rows, keys, rng, n_boot):
    scenes = sorted({r["scene"] for r in rows}); by = {s: [r for r in rows if r["scene"] == s] for s in scenes}
    point = stats(rows, keys)
    blind_idx = [j for j, k in enumerate(keys) if "/" not in k]; model_idx = [j for j, k in enumerate(keys) if "/" in k]
    boots = {n: [] for n in point}; fboots = {n: [] for n in point}
    for _ in range(n_boot):
        s = stats([r for j in rng.integers(0, len(scenes), len(scenes)) for r in by[scenes[j]]], keys)
        for n in point:
            v = s.get(n, np.full(len(keys), np.nan)); boots[n].append(v); fboots[n].append(v - floor_of(n, v, blind_idx))
    cls = [r["cls"][PRIMARY_THRESHOLD] for r in rows]; both = [r for r in rows if not np.isnan(r["c_auc"][0])]
    res = {"n_windows": len(rows), "n_scenes": len(scenes), "windows_by_class": {c: cls.count(c) for c in ("never", "clean_before", "clean_after", "mixed", "violating")},
           "scenes_by_class": {c: len({r["scene"] for r, k in zip(rows, cls) if k == c}) for c in ("never", "clean_before", "clean_after", "mixed", "violating")},
           "violating_windows_by_threshold": {t: sum(r["cls"][t] == "violating" for r in rows) for t in THRESHOLDS},
           "frame_contrast_windows": len(both), "frame_contrast_scenes": len({r["scene"] for r in both}),
           "frame_contrast_windows_by_time_group": {g: sum(r["time_group"] == g for r in both) for g in TIME_GROUPS},
           "median_abs_gap_violating_windows": {k: float(np.median([r["abs_gap"][j] for r, c in zip(rows, cls) if c == "violating"])) if "violating" in cls else None for j, k in enumerate(keys)},
           "acc_violating_by_position": {}, "stats": {}}
    for p in sorted({r["pos"] for r in rows}):
        sub = [r for r, c in zip(rows, cls) if r["pos"] == p and c == "violating"]
        res["acc_violating_by_position"][int(p)] = {"n": len(sub), **({k: float(np.mean([r["hit"][j] for r in sub])) for j, k in enumerate(keys)} if sub else {})}
    ci = lambda arr, j: [None, None] if not arr or np.all(np.isnan(np.array(arr)[:, j])) else [float(x) for x in np.nanpercentile(np.array(arr)[:, j], [2.5, 97.5])]  # noqa: E731
    val = lambda x: None if np.isnan(x) else float(x)         # noqa: E731
    for n, v in point.items():
        fl = floor_of(n, v, blind_idx)
        res["stats"][n] = {"blind_floor": val(fl), "scores": {k: {"value": val(v[j]), "ci": ci(boots[n], j)} for j, k in enumerate(keys)}}
        for j in model_idx:
            res["stats"][n]["scores"][keys[j]]["minus_floor"] = {"value": val(v[j] - fl), "ci": ci(fboots[n], j)}
    return res


def fmt(s, key, minus=False):
    e = s["scores"][key]["minus_floor"] if minus else s["scores"][key]
    if e["value"] is None:
        return "n/a"
    c = e["ci"]; return f"{e['value']:+.3f}" + (f" [{c[0]:+.3f}, {c[1]:+.3f}]" if c[0] is not None else "")


def dframes_main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True); ap.add_argument("--losses", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--frames-root", help="local folder holding the video folders named in the manifest; default: the manifest paths as they are")
    ap.add_argument("--blind-cache", help="JSON file for the per-frame blind scores (computed once from the PNG frames)")
    ap.add_argument("--no-frame-blind", action="store_true", help="skip the scores that need the PNG frames")
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    items = [it for it in json.load(open(a.manifest)) if it.get("frame_labels") is not None or it["role"] == "valid"]
    recs = {it["video_id"]: json.load(open(os.path.join(a.losses, it["video_id"] + ".json"))) for it in items}   # a missing video is an error
    blind = None
    if not a.no_frame_blind:
        blind = json.load(open(a.blind_cache)) if a.blind_cache and os.path.exists(a.blind_cache) else {}
        for it in items:
            if it["video_id"] not in blind:
                paths = it["frames"]
                if a.frames_root:                             # .../<video folder>/render_config/frames/<file>
                    paths = [os.path.join(a.frames_root, *p.split(os.sep)[-4:]) for p in paths]
                blind[it["video_id"]] = blind_frame_scores(paths)
        if a.blind_cache:
            json.dump(blind, open(a.blind_cache, "w"))
    rows, keys = build_windows(items, recs, blind)
    rng = np.random.default_rng(0)
    summary = {"keys": keys, "blind_keys": [k for k in keys if "/" not in k], "thresholds": list(THRESHOLDS), "primary_threshold": PRIMARY_THRESHOLD,
               "min_frames_per_side": MIN_FRAMES_PER_SIDE, "config": sorted({json.dumps(r["config"], sort_keys=True) for r in recs.values()}), "conditions": {}}
    kinds = sorted({r["kind"] for r in rows})
    conditions = {k: [r for r in rows if r["kind"] == k] for k in kinds}
    show = [k for k in ("official/guided", "rescaled/prompt", "corrected/prompt", "corrected/prompt@low_noise", "corrected/prompt@high_noise", "corrected/guided") if k in keys]
    for condition, rs in conditions.items():
        res = analyse(rs, keys, rng, a.n_boot); summary["conditions"][condition] = res
        print(f"\n== {condition}: {res['n_windows']} windows, {res['n_scenes']} scenes; by class {res['windows_by_class']}; violating by threshold {res['violating_windows_by_threshold']}")
        print(f"   per-frame contrast uses {res['frame_contrast_windows']} windows in {res['frame_contrast_scenes']} scenes; by time group {res['frame_contrast_windows_by_time_group']}")
        for n in ("frame_contrast_auc", "frame_contrast_auc/all_later", "frame_contrast_auc/all_earlier", "frame_contrast_auc/interleaved", "frame_contrast_rel", "acc/violating", "acc/violating@threshold1", "acc/violating@threshold8", "acc/clean_before", "acc/clean_after",
                  "acc/mixed", "acc/never", "d_pos", "dose_frames", "dose_pixels"):
            s = res["stats"].get(n)
            if s is None or all(e["value"] is None for e in s["scores"].values()):
                print(f"   {n:26s} no windows"); continue
            fl = "n/a" if s["blind_floor"] is None else f"{s['blind_floor']:.3f}"
            print(f"   {n:26s} blind floor {fl} (" + ", ".join(f"{k} {fmt(s, k).split(' ')[0]}" for k in summary["blind_keys"]) + ")")
            for k in show:
                print(f"   {'':26s} {k:18s} {fmt(s, k)}" + ("" if n in ("frame_contrast_rel", "dose_frames", "dose_pixels") else f"   minus floor {fmt(s, k, True)}"))
    json.dump(summary, open(a.out, "w"), indent=1)
    print(json.dumps({"out": a.out, "windows": len(rows), "conditions": {k: len(v) for k, v in conditions.items()}}))


COMMANDS = {"surprise": surprise_main, "mllm": mllm_main, "subset-predictions": subset_main, "diffusion-manifest": dmanifest_main, "diffusion-loss": dloss_main, "diffusion-pairs": dpairs_main, "diffusion-frames": dframes_main}


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        sys.exit("usage: python zero_shot.py {" + ", ".join(COMMANDS) + "} [args]")
    command = sys.argv.pop(1)
    sys.argv[0] = f"{sys.argv[0]} {command}"
    sys.exit(COMMANDS[command]())
