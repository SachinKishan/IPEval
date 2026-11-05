"""Sections:
  Zero-shot 1: V-JEPA 2 surprise
  Zero-shot 2: MLLM prompting
  Probe predictions subset to a zero-shot run's videos

Commands:
  python zero_shot.py surprise ...
  python zero_shot.py mllm ...
  python zero_shot.py subset-predictions ...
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


COMMANDS = {"surprise": surprise_main, "mllm": mllm_main, "subset-predictions": subset_main}


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        sys.exit("usage: python zero_shot.py {" + ", ".join(COMMANDS) + "} [args]")
    command = sys.argv.pop(1)
    sys.argv[0] = f"{sys.argv[0]} {command}"
    sys.exit(COMMANDS[command]())
