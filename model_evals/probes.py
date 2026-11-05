"""Sections:
  Dataset index, scene folds and slices
  Cube geometry from the simulator state
  Cube pixel geometry
  Probe heads: linear / MLP, mean pooled / token max
  Probe pipeline: extract, fit, score (Which frames)
  Patch maps and spatial scoring (Where in the frame)

Commands:
  python probes.py pixel-geometry ...
  python probes.py ladder ...
  python probes.py patch-maps ...
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


####################################################################################################
# Dataset index, scene folds and slices
####################################################################################################
# Dataset index, splits and evaluation slices.
#
# One simulation folder is one video. Two simulations sharing a seed are a matched
# pair, one with collisions enabled and one without, and the pair is the unit that
# splits: putting the two conditions of a seed on opposite sides of a split leaks the
# scene, since they share initial conditions.
#
# Slices, in increasing order of how much they can be trusted:
#
# - ``all``            every frame.
# - ``within_off``     frames of collisions-off videos. Removes the physics setting,
#                      which is otherwise almost identical to the label.
# - ``post_onset``     collisions-off frames after that video's first intersection.
#                      Weakens the time cue but leaves object count available.
# - ``interior``       PRIMARY. Positives, plus only those negatives bracketed by a
#                      positive both before and after in time, scored within each
#                      video. Condition, object count, scene and lighting are constant
#                      inside a video, and bracketing removes the time cue: frame
#                      index alone reads AUROC about 0.51 here against 1.00 on the
#                      post-onset frames of the same videos.

import csv
import os
import random
import re
from dataclasses import dataclass, field

SIM_NAME = re.compile(r"^(?P<family>.+?)_(?P<seed>\d+)_n(?P<n_objects>\d+)_collisions_(?P<condition>on|off)$")
# cloth_twist_v2: one scene simulated three ways. The scene is the grouping unit, so the
# three simulators of a scene always share a fold.
CLOTH_NAME = re.compile(r"^(?P<scene>.+)_(?P<condition>ipc|chaos_collisions_on|chaos_collisions_off)$")

# Conditions in which a violation can occur, per dataset. The other holds valid contact only.
VIOLATING_CONDITIONS = {"cubes": {"off"}, "cloth_twist": {"chaos_collisions_on", "chaos_collisions_off"}}
# Conditions the primary (interior) measure uses: collisions off only.
INTERIOR_CONDITIONS = {"cubes": {"off"}, "cloth_twist": {"chaos_collisions_off"}}
# Name of the slice restricted to the violating conditions.
VIOLATING_SLICE = {"cubes": "within_off", "cloth_twist": "within_chaos"}
GROUP_SIZE = {"cubes": 2, "cloth_twist": 3}
FRAME_NAME = re.compile(r"^frame_(?P<index>\d+)_(?P<label>[A-Za-z]+)\.png$")

POSITIVE = "INTERSECT"


class LabelDisagreement(RuntimeError):
    """The filename label and labels.csv disagree. Never silently resolved."""


@dataclass
class Video:
    name: str
    path: str
    family: str
    seed: int
    n_objects: int
    condition: str
    labels: dict  # frame index -> 0/1
    frame_paths: dict  # frame index -> absolute png path

    fold: int = -1
    kind: str = "cubes"

    @property
    def can_violate(self):
        return self.condition in VIOLATING_CONDITIONS[self.kind]

    @property
    def indices(self):
        return sorted(self.labels)

    @property
    def positives(self):
        return [i for i in self.indices if self.labels[i] == 1]

    @property
    def onset(self):
        positives = self.positives
        return positives[0] if positives else None

    @property
    def video_label(self):
        return 1 if self.positives else 0

    def intervals(self):
        runs = []
        for index in self.positives:
            if runs and index == runs[-1][1] + 1:
                runs[-1][1] = index
            else:
                runs.append([index, index])
        return [tuple(run) for run in runs]

    def interior_negatives(self):
        """Negatives with a positive strictly before and strictly after them."""
        positives = self.positives
        if len(positives) < 2:
            return []
        first, last = positives[0], positives[-1]
        return [
            i
            for i in self.indices
            if self.labels[i] == 0 and first < i < last
        ]

    def post_onset_negatives(self):
        onset = self.onset
        if onset is None:
            return []
        return [i for i in self.indices if self.labels[i] == 0 and i > onset]


def _read_labels_csv(path):
    labels = {}
    if not os.path.isfile(path):
        return labels
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            try:
                labels[int(row["frame_index"])] = row["label"].strip()
            except (KeyError, ValueError):
                continue
    return labels


def load_video(root, name, kind="cubes"):
    """Build one Video, asserting the two independent label sources agree."""
    match = (SIM_NAME if kind == "cubes" else CLOTH_NAME).match(name)
    if not match:
        return None
    path = os.path.join(root, name)
    frames_dir = os.path.join(path, "render_config", "frames")
    if not os.path.isdir(frames_dir):
        return None

    frame_labels, frame_paths = {}, {}
    for entry in os.listdir(frames_dir):
        parsed = FRAME_NAME.match(entry)
        if parsed:
            index = int(parsed.group("index"))
            frame_labels[index] = parsed.group("label")
            frame_paths[index] = os.path.join(frames_dir, entry)

    csv_labels = _read_labels_csv(os.path.join(path, "render_config", "labels.csv"))
    if set(csv_labels) != set(frame_labels):
        # Comparing only the shared keys would pass a video whose filenames carry no label.
        raise LabelDisagreement(
            name + ": " + str(len(frame_labels)) + " labelled frame files vs "
            + str(len(csv_labels)) + " labels.csv rows"
        )
    disagreements = [
        i for i in set(csv_labels) & set(frame_labels) if csv_labels[i] != frame_labels[i]
    ]
    if disagreements:
        raise LabelDisagreement(
            name + ": filename and labels.csv disagree on " + str(len(disagreements))
            + " frames, first at index " + str(sorted(disagreements)[0])
        )

    labels = {i: (1 if label == POSITIVE else 0) for i, label in frame_labels.items()}
    if kind == "cubes":
        return Video(
            name=name, path=path, family=match.group("family"), seed=int(match.group("seed")),
            n_objects=int(match.group("n_objects")), condition=match.group("condition"),
            labels=labels, frame_paths=frame_paths, kind=kind,
        )
    # Cloth: one object, and the scene name stands in for the seed as the grouping key.
    return Video(
        name=name, path=path, family=kind, seed=match.group("scene"), n_objects=1,
        condition=match.group("condition"), labels=labels, frame_paths=frame_paths, kind=kind,
    )


@dataclass
class Index:
    videos: list = field(default_factory=list)

    def by_seed(self):
        pairs = {}
        for video in self.videos:
            pairs.setdefault((video.family, video.seed), []).append(video)
        return pairs

    def assign_folds(self, n_folds=5, shuffle_seed=0):
        """Folds are assigned to seeds, so both conditions of a pair share a fold."""
        keys = sorted(self.by_seed())
        random.Random(shuffle_seed).shuffle(keys)
        fold_of = {key: position % n_folds for position, key in enumerate(keys)}
        for video in self.videos:
            video.fold = fold_of[(video.family, video.seed)]
        return fold_of

    def check_split_integrity(self):
        """A seed must never appear in two folds, and a video never in two splits."""
        seen = {}
        for video in self.videos:
            key = (video.family, video.seed)
            if key in seen and seen[key] != video.fold:
                raise RuntimeError(
                    "seed " + str(key) + " spans folds " + str(seen[key])
                    + " and " + str(video.fold) + "; pair-level split is broken"
                )
            seen[key] = video.fold
        expected = {GROUP_SIZE[v.kind] for v in self.videos} or {2}
        unpaired = [key for key, videos in self.by_seed().items() if len(videos) not in expected]
        return {"n_seeds": len(seen), "n_unpaired": len(unpaired), "unpaired": unpaired[:5]}


def load_index(root, names=None, kind="cubes"):
    index = Index()
    for name in sorted(names if names is not None else os.listdir(root)):
        if os.path.isdir(os.path.join(root, name)):
            video = load_video(root, name, kind)
            if video:
                index.videos.append(video)
    return index


def slice_membership(video, frame_index):
    """Which slices this frame belongs to. A frame can be in several."""
    label = video.labels[frame_index]
    slices = ["all"]
    if video.can_violate:
        slices.append(VIOLATING_SLICE[video.kind])
        onset = video.onset
        if onset is not None and frame_index >= onset:
            slices.append("post_onset")
        if video.condition not in INTERIOR_CONDITIONS[video.kind]:
            return slices
        interior = set(video.interior_negatives())
        if video.kind == "cloth_twist" and not interior:
            # No bracketed negatives: it would add positives only.
            return slices
        if label == 1 or frame_index in interior:
            # Positives are the positive class for the interior slice; only
            # bracketed negatives are its negative class.
            slices.append("interior")
    return slices


####################################################################################################
# Cube geometry from the simulator state
####################################################################################################
# Analytic overlap from the simulator state.
#
# The collisions-off condition is planar: every body sits on the plane perpendicular to
# the camera axis to within 6e-18. So an intersection there is exactly an overlap
# of the bodies' projected squares, and both the label and a graded overlap area
# are computable in closed form.
#
# Two uses:
#
# - ``overlap_area`` gives the graded axis the archive does not contain. The
#   simulator's ``step_minimum_distances`` is the -1.0 not-computed sentinel and
#   per-step ``min_distance`` is null, so penetration depth has to be derived.
# - ``analytic_detector`` is the ceiling reference for the ladder. Any encoder
#   result is reported as its distance below this, not as a bare number.

import json
import os

# cube.obj spans side length 1 centred on the origin.
DEFAULT_HALF_EXTENT_FACTOR = 0.5

# The camera looks down the y axis (location [0, 0, 12], zero rotation), so the
# image plane is (x, z).
PLANE_AXES = (0, 2)
DEPTH_AXIS = 1


def load_sim(video_path):
    with open(os.path.join(video_path, "sim", "sim.json")) as fh:
        return json.load(fh)


def body_half_extents(sim, half_extent_factor=DEFAULT_HALF_EXTENT_FACTOR):
    bodies = sim["args"]["rigid_body_problem"]["rigid_bodies"]
    return [
        tuple(component * half_extent_factor for component in body["scale"])
        for body in bodies
    ]


def states(sim):
    return sim["animation"]["state_sequence"]


def positions_at(sim, step):
    return [body["position"] for body in states(sim)[step]["rigid_bodies"]]


def rotations_at(sim, step):
    return [body["rotation"] for body in states(sim)[step]["rigid_bodies"]]


def _overlap_1d(centre_a, half_a, centre_b, half_b):
    return min(centre_a + half_a, centre_b + half_b) - max(centre_a - half_a, centre_b - half_b)


def rotation_matrix(rotation_vector):
    """Rodrigues rotation from an axis-angle 3-vector.

    Bodies rotate substantially, median magnitude around 2 rad, so treating the
    cubes as axis-aligned is an approximation rather than the exact predicate.
    """
    import numpy as np

    vector = np.asarray(rotation_vector, dtype=float)
    angle = float(np.linalg.norm(vector))
    if angle < 1e-12:
        return np.eye(3)
    axis = vector / angle
    cross = np.array(
        [[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]]
    )
    return np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * (cross @ cross)


def _obb_overlap(centre_a, half_a, rot_a, centre_b, half_b, rot_b, epsilon=1e-9):
    """Separating-axis test for two oriented boxes. True if they intersect."""
    import numpy as np

    centre_a = np.asarray(centre_a, dtype=float)
    centre_b = np.asarray(centre_b, dtype=float)
    half_a = np.asarray(half_a, dtype=float)
    half_b = np.asarray(half_b, dtype=float)
    delta = centre_b - centre_a

    axes_a = [rot_a[:, i] for i in range(3)]
    axes_b = [rot_b[:, i] for i in range(3)]
    candidates = list(axes_a) + list(axes_b)
    for axis_a in axes_a:
        for axis_b in axes_b:
            cross = np.cross(axis_a, axis_b)
            if np.linalg.norm(cross) > epsilon:
                candidates.append(cross / np.linalg.norm(cross))

    for axis in candidates:
        reach_a = sum(abs(float(axis @ axes_a[i])) * half_a[i] for i in range(3))
        reach_b = sum(abs(float(axis @ axes_b[i])) * half_b[i] for i in range(3))
        if abs(float(axis @ delta)) > reach_a + reach_b:
            return False
    return True


def penetration_depths_vectorised(sim, step, half_extent_factor=DEFAULT_HALF_EXTENT_FACTOR):
    """All-pairs oriented-box penetration depth, vectorised over pairs and axes.

    Depth is the smallest overlap over the separating-axis candidates, 0.0 when
    separated. With up to 50 bodies that is 1,225 pairs times 15 axes per frame,
    and over 100,000 frames a Python loop is too slow, so this broadcasts.
    """
    import numpy as np

    halves = np.asarray(body_half_extents(sim, half_extent_factor), dtype=float)
    centres = np.asarray(positions_at(sim, step), dtype=float)
    rotations = np.stack([rotation_matrix(r) for r in rotations_at(sim, step)])
    n = len(centres)
    if n < 2:
        return 0.0, 0.0, 0

    i_idx, j_idx = np.triu_indices(n, k=1)
    delta = centres[j_idx] - centres[i_idx]                 # (P, 3)
    rot_a = rotations[i_idx]                                # (P, 3, 3)
    rot_b = rotations[j_idx]
    half_a = halves[i_idx]
    half_b = halves[j_idx]

    # 15 candidate axes per pair: 3 from each box, plus their 9 cross products.
    axes_a = np.transpose(rot_a, (0, 2, 1))                 # (P, 3, 3) row k = axis k
    axes_b = np.transpose(rot_b, (0, 2, 1))
    crosses = np.cross(
        axes_a[:, :, None, :].repeat(3, axis=2).reshape(len(i_idx), 9, 3),
        axes_b[:, None, :, :].repeat(3, axis=1).reshape(len(i_idx), 9, 3),
    )
    norms = np.linalg.norm(crosses, axis=-1, keepdims=True)
    degenerate = norms[..., 0] < 1e-9
    crosses = np.where(norms > 1e-9, crosses / np.maximum(norms, 1e-12), 0.0)
    axes = np.concatenate([axes_a, axes_b, crosses], axis=1)  # (P, 15, 3)

    reach_a = np.abs(np.einsum("pad,pkd->pka", axes_a, axes)) @ half_a[:, :, None]
    reach_b = np.abs(np.einsum("pad,pkd->pka", axes_b, axes)) @ half_b[:, :, None]
    reach = (reach_a + reach_b)[..., 0]                      # (P, 15)
    separation = np.abs(np.einsum("pkd,pd->pk", axes, delta))

    overlap = reach - separation
    # A degenerate cross product is not a separating axis; exclude it by making
    # it never the minimum and never the one that reports separation.
    overlap = np.where(
        np.concatenate([np.zeros((len(i_idx), 6), dtype=bool), degenerate], axis=1),
        np.inf,
        overlap,
    )

    separated = (overlap <= 0).any(axis=1)
    depths = np.where(separated, 0.0, overlap.min(axis=1))
    depths = np.where(np.isfinite(depths), depths, 0.0)

    intersecting = depths > 0
    return float(depths.sum()), float(depths.max(initial=0.0)), int(intersecting.sum())


def overlap_area(sim, step, half_extent_factor=DEFAULT_HALF_EXTENT_FACTOR):
    """Total projected overlap area at this step, and the deepest single pair.

    Returns (total_area, max_pair_area, n_overlapping_pairs).
    """
    halves = body_half_extents(sim, half_extent_factor)
    centres = positions_at(sim, step)

    total, worst, count = 0.0, 0.0, 0
    for i in range(len(centres)):
        for j in range(i + 1, len(centres)):
            spans = []
            for axis in PLANE_AXES:
                spans.append(
                    _overlap_1d(centres[i][axis], halves[i][axis], centres[j][axis], halves[j][axis])
                )
            if all(span > 0 for span in spans):
                area = spans[0] * spans[1]
                total += area
                worst = max(worst, area)
                count += 1
    return total, worst, count


def analytic_detector(sim, step, half_extent_factor=DEFAULT_HALF_EXTENT_FACTOR):
    """Predicted intersection label at this step: any pair of squares overlapping."""
    _, _, count = overlap_area(sim, step, half_extent_factor)
    return 1 if count else 0


def find_step_alignment_from_flag(sim, labels, candidate_offsets=(-1, 0, 1)):
    """Alignment from the simulator's own per-step intersection flag.

    The right answer, and it is not the one a geometric reconstruction infers.
    `stats.step_has_intersections` matches labels.csv exactly at shift -1 on
    every frame tested: the label for frame i records the step that produced
    it, index i-1. Evaluating state_sequence[i] against label[i] instead reads
    the state one step late, which changes the answer precisely where the label
    is changing, and produced 25 spurious disagreements concentrated at label
    transitions.

    Returns (best_offset, {offset: agreement}), or (None, {}) when the flag is
    absent so the caller can fall back to the geometric estimate.
    """
    flags = sim.get("stats", {}).get("step_has_intersections")
    if not isinstance(flags, list) or not flags:
        return None, {}

    agreement = {}
    for offset in candidate_offsets:
        matched = total = 0
        for frame_index, label in sorted(labels.items()):
            index = frame_index + offset
            if 0 <= index < len(flags):
                total += 1
                matched += int(int(bool(flags[index])) == label)
        agreement[offset] = (matched / total) if total else 0.0
    best = max(agreement, key=agreement.get)
    return best, agreement


def find_step_alignment(sim, labels, half_extent_factor=DEFAULT_HALF_EXTENT_FACTOR,
                        candidate_offsets=(0, -1, 1)):
    """Work out which state index a 1-indexed frame corresponds to.

    Prefer the simulator's own flag, which settles this exactly; this geometric
    estimate is only a fallback for simulations that do not carry the flag. It
    scores its own predicate against the labels, so it can and did pick the
    wrong offset: it chose 0 at 0.995 agreement where the flag shows -1 at
    1.000.
    """
    from_flag, flag_agreement = find_step_alignment_from_flag(sim, labels)
    if from_flag is not None:
        return from_flag, {"source": "simulator_flag", **{str(k): round(v, 5)
                                                          for k, v in flag_agreement.items()}}

    n_states = len(states(sim))
    agreement = {}
    for offset in candidate_offsets:
        matched = total = 0
        for frame_index, label in sorted(labels.items()):
            state_index = frame_index + offset
            if 0 <= state_index < n_states:
                total += 1
                if analytic_detector(sim, state_index, half_extent_factor) == label:
                    matched += 1
        agreement[offset] = (matched / total) if total else 0.0
    best = max(agreement, key=agreement.get)
    return best, agreement


####################################################################################################
# Cube pixel geometry
####################################################################################################
# Derive the pixel-space figures from scratch, and test spatial ground truth.
#
# Three things, none of which should be taken on trust from earlier work:
#
# 1. Calibrate world coordinates to pixels by detecting cube centroids in rendered
#    frames and matching them to the stored positions. Reports the residual, so a
#    bad fit is visible rather than silent.
# 2. From that calibration: how many pixels a cube spans, at the render's 512 and
#    at the encoder's 256, and how far apart the near-miss frames actually are.
# 3. Rasterise the true silhouettes at each resolution and see how often mask
#    overlap reproduces the label. That is the ceiling for any model working from
#    an image at that resolution.
#
# Also emits, for positive frames, the image coordinates of the overlap between
# the intersecting pair. The dataset has no spatial label, so this is what a
# spatial target would have to be built from.
#
# Usage:
#     python probes.py pixel-geometry --root <dataset dir> --out <json>

import argparse
import itertools
import json
import os
import sys

import numpy as np
from PIL import Image




def blob_centroids(path, threshold=8):
    """Centroids of connected bright regions, in pixel coordinates."""
    grey = np.asarray(Image.open(path).convert("L"), dtype=np.int16)
    mask = grey > threshold
    if not mask.any():
        return []

    labels = np.zeros(mask.shape, dtype=np.int32)
    current = 0
    centroids = []
    for start_v in range(mask.shape[0]):
        for start_u in range(mask.shape[1]):
            if not mask[start_v, start_u] or labels[start_v, start_u]:
                continue
            current += 1
            stack = [(start_v, start_u)]
            labels[start_v, start_u] = current
            pixels = []
            while stack:
                v, u = stack.pop()
                pixels.append((v, u))
                for dv, du in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nv, nu = v + dv, u + du
                    if (0 <= nv < mask.shape[0] and 0 <= nu < mask.shape[1]
                            and mask[nv, nu] and not labels[nv, nu]):
                        labels[nv, nu] = current
                        stack.append((nv, nu))
            if len(pixels) >= 12:
                arr = np.array(pixels, dtype=float)
                centroids.append((arr[:, 1].mean(), arr[:, 0].mean(), len(pixels)))
    return centroids


def calibrate(root, max_videos=6, max_bodies=4):
    """Fit u = a*x + b and v = c*z + d from frames with few, separated cubes."""
    index = load_index(root)
    samples = []
    used = []

    for video in index.videos:
        if video.n_objects > max_bodies or len(used) >= max_videos:
            continue
        sim = load_sim(video.path)
        offset, _ = find_step_alignment(sim, video.labels, 0.5)
        for frame_index in sorted(video.frame_paths)[::40]:
            step = frame_index + offset
            if not (0 <= step < len(states(sim))):
                continue
            centroids = blob_centroids(video.frame_paths[frame_index])
            positions = positions_at(sim, step)
            if len(centroids) != len(positions) or len(positions) < 2:
                continue
            # Brute-force the correspondence; with <= 4 bodies this is trivial.
            # The cost is the residual of the linear fit that permutation implies,
            # so the chosen matching is the one the calibration actually explains.
            us = np.array([c[0] for c in centroids])
            vs = np.array([c[1] for c in centroids])
            best, best_cost = None, None
            for order in itertools.permutations(range(len(positions))):
                xs = np.array([positions[i][0] for i in order])
                zs = np.array([positions[i][2] for i in order])
                if np.ptp(xs) < 1e-6 or np.ptp(zs) < 1e-6:
                    continue
                au, bu = np.polyfit(xs, us, 1)
                av, bv = np.polyfit(zs, vs, 1)
                cost = float(np.sum((us - (au * xs + bu)) ** 2)
                             + np.sum((vs - (av * zs + bv)) ** 2))
                if best_cost is None or cost < best_cost:
                    best, best_cost = order, cost
            if best is None:
                continue
            xs = np.array([positions[i][0] for i in best])
            zs = np.array([positions[i][2] for i in best])
            for k, c in enumerate(centroids):
                samples.append((xs[k], zs[k], c[0], c[1], c[2]))
        used.append(video.name)

    if len(samples) < 8:
        return None

    arr = np.array(samples)
    a, b = np.polyfit(arr[:, 0], arr[:, 2], 1)
    c, d = np.polyfit(arr[:, 1], arr[:, 3], 1)
    u_res = float(np.std(arr[:, 2] - (a * arr[:, 0] + b)))
    v_res = float(np.std(arr[:, 3] - (c * arr[:, 1] + d)))
    return {
        "u_per_x": float(a), "u_offset": float(b),
        "v_per_z": float(c), "v_offset": float(d),
        "u_residual_px": round(u_res, 3), "v_residual_px": round(v_res, 3),
        "n_samples": len(samples), "videos": used,
        "median_blob_area_px": float(np.median(arr[:, 4])),
    }


def rasterise(positions, halves, calib, size, render_size=512):
    """Boolean masks for each body at the given output resolution."""
    scale = size / render_size
    masks = []
    for centre, half in zip(positions, halves):
        u = (calib["u_per_x"] * centre[0] + calib["u_offset"]) * scale
        v = (calib["v_per_z"] * centre[2] + calib["v_offset"]) * scale
        half_u = abs(calib["u_per_x"]) * half[0] * scale
        half_v = abs(calib["v_per_z"]) * half[2] * scale
        u0, u1 = int(round(u - half_u)), int(round(u + half_u))
        v0, v1 = int(round(v - half_v)), int(round(v + half_v))
        mask = np.zeros((size, size), dtype=bool)
        mask[max(0, v0): max(0, v1) + 1, max(0, u0): max(0, u1) + 1] = True
        masks.append(mask)
    return masks


def ceiling_at(root, calib, size, n_videos=25, stride=4):
    """How often does mask overlap at this resolution reproduce the label."""
    index = load_index(root)
    videos = [v for v in index.videos if v.condition == "off" and v.positives][:n_videos]
    matched = total = false_negative = false_positive = 0

    for video in videos:
        sim = load_sim(video.path)
        offset, _ = find_step_alignment(sim, video.labels, 0.5)
        halves = body_half_extents(sim, 0.5)
        for frame_index in sorted(video.labels)[::stride]:
            step = frame_index + offset
            if not (0 <= step < len(states(sim))):
                continue
            masks = rasterise(positions_at(sim, step), halves, calib, size)
            predicted = 0
            for i in range(len(masks)):
                for j in range(i + 1, len(masks)):
                    if (masks[i] & masks[j]).any():
                        predicted = 1
                        break
                if predicted:
                    break
            label = video.labels[frame_index]
            total += 1
            matched += int(predicted == label)
            false_negative += int(label == 1 and predicted == 0)
            false_positive += int(label == 0 and predicted == 1)

    return {
        "resolution": size,
        "frames": total,
        "agreement": round(matched / total, 4) if total else None,
        "false_negatives": false_negative,
        "false_positives": false_positive,
    }


def spatial_targets(root, calib, n_videos=5):
    """Image coordinates of the overlap, for frames that have one."""
    index = load_index(root)
    videos = [v for v in index.videos if v.condition == "off" and v.positives][:n_videos]
    out = []

    for video in videos:
        sim = load_sim(video.path)
        offset, _ = find_step_alignment(sim, video.labels, 0.5)
        halves = body_half_extents(sim, 0.5)
        for frame_index in video.positives[:3]:
            step = frame_index + offset
            if not (0 <= step < len(states(sim))):
                continue
            positions = positions_at(sim, step)
            rotations = [rotation_matrix(r) for r in rotations_at(sim, step)]
            found = None
            for i in range(len(positions)):
                for j in range(i + 1, len(positions)):
                    if _obb_overlap(positions[i], halves[i], rotations[i],
                                        positions[j], halves[j], rotations[j]):
                        found = (i, j)
                        break
                if found:
                    break
            if not found:
                continue
            i, j = found
            mid_x = (positions[i][0] + positions[j][0]) / 2
            mid_z = (positions[i][2] + positions[j][2]) / 2
            out.append({
                "video": video.name,
                "frame": frame_index,
                "pair": [i, j],
                "u_px_512": round(calib["u_per_x"] * mid_x + calib["u_offset"], 1),
                "v_px_512": round(calib["v_per_z"] * mid_z + calib["v_offset"], 1),
                "in_view": bool(
                    0 <= calib["u_per_x"] * mid_x + calib["u_offset"] <= 512
                    and 0 <= calib["v_per_z"] * mid_z + calib["v_offset"] <= 512
                ),
            })
    return out


def pixgeo_main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    calib = calibrate(args.root)
    if calib is None:
        raise SystemExit("calibration failed: too few usable frames")
    print(json.dumps(calib, indent=2), flush=True)

    index = load_index(args.root)
    sample = next(v for v in index.videos if v.condition == "off")
    sim = load_sim(sample.path)
    halves = body_half_extents(sim, 0.5)
    side_world = float(np.median([2 * h[0] for h in halves]))
    px_per_unit = abs(calib["u_per_x"])

    sizes = {
        "cube_side_world": round(side_world, 4),
        "pixels_per_world_unit": round(px_per_unit, 2),
        "cube_px_at_512": round(side_world * px_per_unit, 2),
        "cube_px_at_256": round(side_world * px_per_unit / 2, 2),
        "vjepa2_patch_px_at_256": 16,
        "dinov2_patch_px_at_224": 14,
    }
    print(json.dumps(sizes, indent=2), flush=True)

    ceilings = [ceiling_at(args.root, calib, size) for size in (512, 256, 128)]
    for entry in ceilings:
        print(json.dumps(entry), flush=True)

    targets = spatial_targets(args.root, calib)
    print("spatial targets, first few:", flush=True)
    for entry in targets[:6]:
        print("  " + json.dumps(entry), flush=True)

    with open(args.out, "w") as fh:
        json.dump({"calibration": calib, "sizes": sizes, "ceilings": ceilings,
                   "spatial_targets": targets}, fh, indent=2)
    print("wrote " + args.out)


####################################################################################################
# Probe heads: linear / MLP, mean pooled / token max
####################################################################################################
# Readout heads and the shortcut models that set the floor. Numpy only.
#
# Two heads, because pooling can decide the outcome. An intersection is a small
# local overlap in a 512x512 scene holding up to 50 cubes, so a mean-pooled probe
# can miss it and be misread as "the representation does not encode intersection".
#
# - ``MeanPooledHead``: logistic regression on the pooled feature vector.
# - ``TokenMaxHead``: scores every patch token with the same linear function and
#   takes the maximum, trained through that max. The gap between the two says
#   whether the signal is local.
#
# ``BinnedTimeModel`` matters as much as either. Frame index is not monotonically
# related to the label: the positive rate rises to a peak around frame 7 and decays
# as bodies separate. Scoring with the raw index therefore understates the floor by
# 0.10 to 0.16 AUROC. Fitting P(y | t) as a binned function on training seeds only
# gives the honest floor.

import numpy as np


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


class MeanPooledHead:
    """Logistic regression by full-batch gradient descent."""

    def __init__(self, max_iter=200, learning_rate=0.5, l2=1e-3):
        self.max_iter = max_iter
        self.learning_rate = learning_rate
        self.l2 = l2
        self.w = None
        self.b = 0.0

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)
        # Standardise so one learning rate works across encoders of different scale.
        self.mean_ = X.mean(axis=0)
        self.scale_ = X.std(axis=0) + 1e-8
        Z = (X - self.mean_) / self.scale_

        self.w = np.zeros(Z.shape[1])
        self.b = 0.0
        for _ in range(self.max_iter):
            p = _sigmoid(Z @ self.w + self.b)
            error = p - y
            grad_w = Z.T @ error / len(y) + self.l2 * self.w
            grad_b = error.mean()
            self.w -= self.learning_rate * grad_w
            self.b -= self.learning_rate * grad_b
        return self

    def decision(self, X):
        Z = (np.asarray(X, dtype=np.float32) - self.mean_) / self.scale_
        return Z @ self.w + self.b

    def predict_proba(self, X):
        return _sigmoid(self.decision(X))


class TokenMaxHead:
    """Linear score per patch token, maximum over tokens, trained through the max.

    X is (n_samples, n_tokens, n_features). Gradient flows only through the
    argmax token of each sample, which is the multiple-instance formulation.
    """

    def __init__(self, max_iter=200, learning_rate=0.5, l2=1e-3):
        self.max_iter = max_iter
        self.learning_rate = learning_rate
        self.l2 = l2

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)
        n_samples, n_tokens, n_features = X.shape

        flat = X.reshape(-1, n_features)
        self.mean_ = flat.mean(axis=0)
        self.scale_ = flat.std(axis=0) + 1e-8
        Z = (X - self.mean_) / self.scale_

        self.w = np.zeros(n_features)
        self.b = 0.0
        for _ in range(self.max_iter):
            token_scores = Z @ self.w + self.b
            argmax = token_scores.argmax(axis=1)
            chosen = Z[np.arange(n_samples), argmax]
            p = _sigmoid(token_scores.max(axis=1))
            error = p - y
            grad_w = chosen.T @ error / n_samples + self.l2 * self.w
            grad_b = error.mean()
            self.w -= self.learning_rate * grad_w
            self.b -= self.learning_rate * grad_b
        return self

    def decision(self, X):
        Z = (np.asarray(X, dtype=np.float32) - self.mean_) / self.scale_
        return (Z @ self.w + self.b).max(axis=1)

    def argmax_token(self, X):
        """Which patch fired. Stored per frame so a failure can be looked at."""
        Z = (np.asarray(X, dtype=np.float32) - self.mean_) / self.scale_
        return (Z @ self.w + self.b).argmax(axis=1)

    def predict_proba(self, X):
        return _sigmoid(self.decision(X))


class _MLPBase:
    """One hidden layer, ReLU, minibatch gradient descent with momentum.

    Deliberately small. The point of a probe is to ask what the frozen features
    already separate, not to see how much a head can learn on its own, so the
    hidden layer stays narrow and the same schedule is used for both pooling
    rules to keep that comparison matched.
    """

    def __init__(self, hidden=128, max_iter=40, learning_rate=0.05, l2=1e-4,
                 batch_size=4096, momentum=0.9, seed=0):
        self.hidden = hidden
        self.max_iter = max_iter
        self.learning_rate = learning_rate
        self.l2 = l2
        self.batch_size = batch_size
        self.momentum = momentum
        self.seed = seed

    def _init(self, n_features):
        rng = np.random.default_rng(self.seed)
        self.w1 = rng.normal(scale=np.sqrt(2.0 / n_features),
                             size=(n_features, self.hidden)).astype(np.float32)
        self.b1 = np.zeros(self.hidden, dtype=np.float32)
        self.w2 = rng.normal(scale=np.sqrt(2.0 / self.hidden),
                             size=self.hidden).astype(np.float32)
        self.b2 = np.float32(0.0)
        self.v1 = np.zeros_like(self.w1)
        self.v2 = np.zeros_like(self.w2)

    def _standardise_fit(self, flat):
        self.mean_ = flat.mean(axis=0)
        self.scale_ = flat.std(axis=0) + 1e-8

    def _forward(self, Z):
        pre = Z @ self.w1 + self.b1
        hidden = np.maximum(pre, 0.0)
        return pre, hidden, hidden @ self.w2 + self.b2


class MLPPooledHead(_MLPBase):
    """Non-linear probe on the pooled vector, matching MeanPooledHead's input."""

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)
        self._standardise_fit(X)
        Z = (X - self.mean_) / self.scale_
        self._init(Z.shape[1])

        rng = np.random.default_rng(self.seed)
        for _ in range(self.max_iter):
            order = rng.permutation(len(y))
            for start in range(0, len(order), self.batch_size):
                idx = order[start:start + self.batch_size]
                zb, yb = Z[idx], y[idx]
                pre, hidden, logit = self._forward(zb)
                error = (_sigmoid(logit) - yb) / len(idx)

                grad_w2 = hidden.T @ error + self.l2 * self.w2
                grad_b2 = error.sum()
                back = np.outer(error, self.w2) * (pre > 0)
                grad_w1 = zb.T @ back + self.l2 * self.w1
                grad_b1 = back.sum(axis=0)

                self.v2 = self.momentum * self.v2 - self.learning_rate * grad_w2
                self.w2 += self.v2
                self.b2 -= self.learning_rate * grad_b2
                self.v1 = self.momentum * self.v1 - self.learning_rate * grad_w1
                self.w1 += self.v1
                self.b1 -= self.learning_rate * grad_b1
        return self

    def predict_proba(self, X):
        Z = (np.asarray(X, dtype=np.float32) - self.mean_) / self.scale_
        return _sigmoid(self._forward(Z)[2])


class MLPTokenMaxHead(_MLPBase):
    """Non-linear probe scoring each token, maximum over tokens.

    The same multiple-instance rule as TokenMaxHead, with a non-linear scorer,
    so the gap between the two isolates what non-linearity buys rather than
    confounding it with the pooling rule.
    """

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)
        n_samples, n_tokens, n_features = X.shape
        self._standardise_fit(X.reshape(-1, n_features))
        self._init(n_features)

        # Standardise once. Doing it per minibatch re-read and re-allocated a
        # slice of a 5GB array every step, which with a batch of 256 rows meant
        # 12,480 scattered gathers per fold and a 30x cost overrun.
        Z = (X - self.mean_) / self.scale_

        rng = np.random.default_rng(self.seed)
        batch = self.batch_size
        for _ in range(self.max_iter):
            order = rng.permutation(n_samples)
            for start in range(0, n_samples, batch):
                idx = np.sort(order[start:start + batch])
                zb = Z[idx]
                yb = y[idx]

                pre = zb @ self.w1 + self.b1
                hidden = np.maximum(pre, 0.0)
                token_scores = hidden @ self.w2 + self.b2
                winner = token_scores.argmax(axis=1)

                rows = np.arange(len(idx))
                z_win = zb[rows, winner]
                pre_win = pre[rows, winner]
                hid_win = hidden[rows, winner]
                error = (_sigmoid(token_scores[rows, winner]) - yb) / len(idx)

                grad_w2 = hid_win.T @ error + self.l2 * self.w2
                grad_b2 = error.sum()
                back = np.outer(error, self.w2) * (pre_win > 0)
                grad_w1 = z_win.T @ back + self.l2 * self.w1
                grad_b1 = back.sum(axis=0)

                self.v2 = self.momentum * self.v2 - self.learning_rate * grad_w2
                self.w2 += self.v2
                self.b2 -= self.learning_rate * grad_b2
                self.v1 = self.momentum * self.v1 - self.learning_rate * grad_w1
                self.w1 += self.v1
                self.b1 -= self.learning_rate * grad_b1
        return self

    def _token_scores(self, X):
        Z = (np.asarray(X, dtype=np.float32) - self.mean_) / self.scale_
        hidden = np.maximum(Z @ self.w1 + self.b1, 0.0)
        return hidden @ self.w2 + self.b2

    def predict_proba(self, X):
        return _sigmoid(self._token_scores(X).max(axis=1))

    def argmax_token(self, X):
        return self._token_scores(X).argmax(axis=1)


class BinnedTimeModel:
    """P(y | frame index) as a binned function, fitted on training seeds only.

    Deliberately not a monotone score: the relationship peaks early and decays.
    """

    def __init__(self, n_bins=20, frames_per_video=200):
        self.n_bins = n_bins
        self.frames_per_video = frames_per_video

    def _bin(self, indices):
        edges = np.linspace(1, self.frames_per_video + 1, self.n_bins + 1)
        return np.clip(np.digitize(indices, edges) - 1, 0, self.n_bins - 1)

    def fit(self, indices, y):
        indices = np.asarray(indices)
        y = np.asarray(y, dtype=float)
        bins = self._bin(indices)
        self.rate_ = np.full(self.n_bins, y.mean() if len(y) else 0.5)
        for b in range(self.n_bins):
            mask = bins == b
            if mask.sum() > 0:
                self.rate_[b] = y[mask].mean()
        return self

    def predict_proba(self, indices):
        return self.rate_[self._bin(np.asarray(indices))]


class BinnedFeatureModel:
    """P(y | one scalar feature), binned on quantiles of the training data.

    Used for the object-count, foreground-area and file-size shortcuts, none of
    which is guaranteed monotone either.
    """

    def __init__(self, n_bins=10):
        self.n_bins = n_bins

    def fit(self, values, y):
        values = np.asarray(values, dtype=float)
        y = np.asarray(y, dtype=float)
        quantiles = np.linspace(0, 1, self.n_bins + 1)[1:-1]
        self.edges_ = np.unique(np.quantile(values, quantiles)) if len(values) else np.array([])
        bins = np.digitize(values, self.edges_)
        self.rate_ = np.full(len(self.edges_) + 1, y.mean() if len(y) else 0.5)
        for b in range(len(self.rate_)):
            mask = bins == b
            if mask.sum() > 0:
                self.rate_[b] = y[mask].mean()
        return self

    def predict_proba(self, values):
        bins = np.digitize(np.asarray(values, dtype=float), self.edges_)
        return self.rate_[np.clip(bins, 0, len(self.rate_) - 1)]


class JointShortcutModel:
    """P(y | several scalar shortcuts) by logistic regression on those scalars.

    The real floor: count and time together read about 0.95 on the post-onset
    slice, far above either alone.
    """

    def __init__(self, max_iter=400, learning_rate=0.5, l2=1e-3):
        self.head = MeanPooledHead(max_iter=max_iter, learning_rate=learning_rate, l2=l2)

    def fit(self, features, y):
        self.head.fit(np.asarray(features, dtype=float), y)
        return self

    def predict_proba(self, features):
        return self.head.predict_proba(np.asarray(features, dtype=float))


####################################################################################################
# Probe pipeline: extract, fit, score (Which frames)
####################################################################################################
# The full difficulty ladder on dataset v1.
#
# Runs in stages so each stage can be resumed from whatever finished.
# Extraction shards by video, so a killed run costs at most one shard.
#
#     --stage extract   one encoder, a slice of the videos, writes feature shards
#     --stage fit       every rung, cross-validated by seed, writes predictions
#     --stage evaluate  metrics on all four slices, bootstrap CIs, writes summary
#
# What this run can and cannot show is settled in advance. The primary slice runs
# from a model-free floor near 0.89, foreground pixel count, to a pixel-space
# ceiling near 0.95 at the encoders' 256 input, inside a noise band of about 0.04
# over 47 videos. So the ladder is calibration: it places each rung against the
# floors, and a rung that fails to clear them is the reportable result.
#
# Usage:
#     python probes.py ladder --config configs/full.yaml --stage extract --encoder vjepa2 --shard-index 0 --n-shards 3

import argparse
import gc
import json
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np


import metrics as M  # noqa: E402

def slices_for(config):
    kind = dataset_kind(config)
    return ("all", VIOLATING_SLICE[kind], "post_onset", "interior")


def dataset_kind(config):
    return config["dataset"].get("kind", "cubes")


def load_config(path):
    import yaml

    with open(path) as fh:
        return yaml.safe_load(fh)


def build_index(config):
    index = load_index(config["dataset"]["root"], kind=dataset_kind(config))
    only = config["dataset"].get("only_groups")
    if only:
        # Subset: whole groups only, so the three simulators of a scene stay together.
        index.videos = [v for v in index.videos if v.seed in set(only)]
        missing = set(only) - {v.seed for v in index.videos}
        if missing:
            raise RuntimeError("only_groups not found: " + str(sorted(missing)))
    index.assign_folds(config["splits"]["n_folds"], config["splits"]["shuffle_seed"])
    integrity = index.check_split_integrity()
    if integrity["n_unpaired"]:
        raise RuntimeError("unpaired seeds in the split: " + str(integrity["unpaired"]))
    n_frames = config["dataset"]["frames_per_video"]
    # Cloth face arrays are indexed by frame - 1, so cloth must number frames from 1.
    first = 1 if dataset_kind(config) == "cloth_twist" else None
    wrong_length = [
        v.name for v in index.videos
        if sorted(v.labels) != list(range(first or min(v.labels), (first or min(v.labels)) + n_frames))
    ]
    if wrong_length:
        raise RuntimeError(str(len(wrong_length)) + " videos are not " + str(n_frames)
                           + " contiguous frames, first " + wrong_length[0])
    if dataset_kind(config) == "cloth_twist":
        require_cloth_label_gate(config, index)
    return index


def label_gate_exceptions(config):
    """(simulation, frame) pairs where recomputed intersection and labels.csv are known to differ.

    labels.csv stays the label everywhere; these frames are listed so that any new
    disagreement still fails the gate.
    """
    return {(name, int(frame)) for name, frame in config["dataset"].get("label_gate_exceptions", [])}


def require_cloth_label_gate(config, index):
    """Refuse to run unless recomputed mesh intersection reproduced labels.csv everywhere."""
    path = os.path.join(os.path.dirname(config["dataset"]["intersections_dir"].rstrip("/")), "cloth_label_check.json")
    with open(path) as fh:
        check = json.load(fh)
    names = {v.name for v in index.videos}
    problems = []
    if names - set(check["per_sim"]):
        problems.append(str(len(names - set(check["per_sim"]))) + " indexed simulations missing from the label check")
    accepted = label_gate_exceptions(config)
    found = {(name, frame) for name in names & set(check["per_sim"])
             for frame in check["per_sim"][name].get("disagree_frames", [])}
    unexpected = sorted(found - accepted)
    errors = sorted(n for n in names & set(check["per_sim"]) if check["per_sim"][n].get("error"))
    if unexpected or errors:
        problems.append("disagreements outside the accepted list " + str(unexpected[:5]) + ", errors " + str(errors[:5]))
    if problems:
        raise RuntimeError("cloth label gate failed (" + path + "): " + "; ".join(problems))


def shard_path(config, encoder, video_name):
    return os.path.join(config["output"]["dir"], "features", encoder, video_name + ".npz")


# ---------------------------------------------------------------------------
# stage: extract
# ---------------------------------------------------------------------------

def stage_extract(config, index, encoder_name, shard_index, n_shards):
    from PIL import Image

    import models as enc

    spec = config["encoders"][encoder_name]
    if spec.get("kind") in enc.PROBE_KINDS:
        # VideoMAE V2, ResNet-18, V-JEPA 2.1.
        return stage_extract_probe(config, index, encoder_name, shard_index, n_shards)
    kind = spec.get("kind") or (
        "video" if "vjepa" in spec["model_id"].lower() else "image"
    )
    batch_size = (
        config["extraction"]["batch_size"]
        if kind == "video"
        else config["extraction"]["batch_size_image_encoder"]
    )
    frames_per_clip = config["encoders"]["vjepa2"]["frames_per_clip"]

    # A static clip's temporal positions are identical, so they collapse to one
    # spatial grid. The tubelet size sets how many there are.
    tubelet = config["extraction"].get("tubelet_size", 2)
    n_temporal = max(1, frames_per_clip // tubelet) if kind == "video" else 1

    videos = [v for i, v in enumerate(index.videos) if i % n_shards == shard_index]
    if kind == "slots":
        model, pin = enc.load_videosaur(spec["pin"], spec["repo_root"], spec["checkpoint_path"])
        processor = None
        slot_input = pin["input"]
        slot_frames = spec.get("clip_frames", 8)
    else:
        model, processor, _ = enc.load_encoder(
            spec["model_id"],
            pretrained=spec.get("pretrained", True),
            image_size=spec.get("image_size"),
            init_seed=spec.get("init_seed", 0),
        )
    # A larger input gives a finer token grid, which multiplies storage. Pooling
    # it back to the standard grid keeps the budget while the encoder still sees
    # the extra pixels.
    spatial_pool = spec.get("spatial_pool", 1)

    done, skipped, frames_total = 0, 0, 0
    started = time.time()
    for video in videos:
        path = shard_path(config, encoder_name, video.name)
        if os.path.exists(path):
            skipped += 1
            continue
        os.makedirs(os.path.dirname(path), exist_ok=True)

        indices = sorted(video.frame_paths)
        pooled_rows, token_scores, kept = [], [], []
        for start in range(0, len(indices), batch_size):
            chunk = indices[start:start + batch_size]
            frames = [Image.open(video.frame_paths[i]).convert("RGB") for i in chunk]
            if kind == "video":
                pooled, tokens = enc.static_clip_features_batch(
                    model, processor, frames, frames_per_clip, assert_static=True
                )
            elif kind == "slots":
                # Slot attention is recurrent, so each frame is its own forward.
                results = [
                    enc.videosaur_features(model, frame, slot_input, slot_frames)
                    for frame in frames
                ]
                pooled = np.stack([r[0] for r in results])
                tokens = np.stack([r[1] for r in results])
            else:
                pooled, tokens = enc.image_features_batch(model, processor, frames)
            for position, frame_index in enumerate(chunk):
                pooled_rows.append(pooled[position])
                # Tokens are scored later but never stored: keeping them would be
                # 66GB for DINOv2 and about 1.7TB for V-JEPA 2. A fixed random
                # projection keeps enough signal for the token-max head while
                # costing a few hundred megabytes.
                frame_tokens = tokens[position]
                if kind == "video":
                    frame_tokens = collapse_temporal(frame_tokens, n_temporal)
                if spatial_pool > 1:
                    frame_tokens = pool_grid(frame_tokens, spatial_pool)
                token_scores.append(project_tokens(frame_tokens, config))
                kept.append(frame_index)
            frames_total += len(chunk)

        # Written atomically so a run killed mid-write leaves no half shard that
        # a resume would then trust. The suffix ends in .npz because savez
        # appends it otherwise.
        tmp = path + ".partial.npz"
        np.savez_compressed(
            tmp,
            pooled=np.stack(pooled_rows).astype(np.float32),
            tokens=np.stack(token_scores).astype(np.float32),
            frame_index=np.array(kept),
            label=np.array([video.labels[i] for i in kept]),
        )
        os.replace(tmp, path)
        done += 1

    elapsed = time.time() - started
    written = [
        os.path.getsize(shard_path(config, encoder_name, v.name))
        for v in videos
        if os.path.exists(shard_path(config, encoder_name, v.name))
    ]
    return {
        "encoder": encoder_name,
        "shard_index": shard_index,
        "n_shards": n_shards,
        "videos_written": done,
        "videos_skipped": skipped,
        "frames": frames_total,
        "seconds": round(elapsed, 1),
        "frames_per_second": round(frames_total / elapsed, 2) if elapsed and frames_total else None,
        "shard_megabytes_each": round(np.mean(written) / 1e6, 1) if written else None,
        "projected_total_gigabytes": round(np.mean(written) * len(index.videos) / 1e9, 1) if written else None,
        # Drift monitor, not a leakage check: positional encodings make the
        # temporal positions differ (0.89 measured) even on an identical frame.
        "temporal_spread_relative": round(float(np.mean(_COLLAPSE_DEVIATION)), 6)
        if _COLLAPSE_DEVIATION
        else None,
    }


def stage_extract_probe(config, index, encoder_name, shard_index, n_shards):
    """Extraction for the encoders in models.PROBE_KINDS.

    Same shard format as stage_extract: pooled (n, D), tokens projected to (n, N, 64),
    frame_index and label, written atomically, skipped on resume. Each encoder hands
    back one spatial grid per frame (video encoders have averaged their identical
    temporal copies already), so nothing here depends on the encoder family.
    """
    from PIL import Image

    import models as enc

    spec = config["encoders"][encoder_name]
    batch_size = spec.get("batch_size") or config["extraction"]["batch_size_image_encoder"]
    videos = [v for i, v in enumerate(index.videos) if i % n_shards == shard_index]
    load_started = time.time()
    encoder = enc.load_probe_encoder(spec)
    load_seconds = time.time() - load_started
    n_tokens = encoder.grid[0] * encoder.grid[1]

    done, skipped, frames_total = 0, 0, 0
    started = time.time()
    for video in videos:
        path = shard_path(config, encoder_name, video.name)
        if os.path.exists(path):
            skipped += 1
            continue
        os.makedirs(os.path.dirname(path), exist_ok=True)
        indices = sorted(video.frame_paths)
        pooled_rows, token_rows = [], []
        for start in range(0, len(indices), batch_size):
            chunk = indices[start:start + batch_size]
            frames = [Image.open(video.frame_paths[i]).convert("RGB") for i in chunk]
            pooled, tokens = encoder.features_batch(frames)
            if tokens.shape[1] != n_tokens:
                raise RuntimeError(encoder_name + ": " + str(tokens.shape[1]) + " tokens, grid says " + str(n_tokens))
            pooled_rows.extend(pooled)
            token_rows.extend(project_tokens(t, config) for t in tokens)
            frames_total += len(chunk)
        tmp = path + ".partial.npz"
        np.savez_compressed(
            tmp,
            pooled=np.stack(pooled_rows).astype(np.float32),
            tokens=np.stack(token_rows).astype(np.float32),
            frame_index=np.array(indices),
            label=np.array([video.labels[i] for i in indices]),
            grid=np.array(encoder.grid),
        )
        os.replace(tmp, path)
        done += 1

    elapsed = time.time() - started
    written = [os.path.getsize(shard_path(config, encoder_name, v.name))
               for v in videos if os.path.exists(shard_path(config, encoder_name, v.name))]
    spreads = encoder.temporal_spreads
    return {
        "encoder": encoder_name,
        "spec": encoder.describe(),
        "shard_index": shard_index,
        "n_shards": n_shards,
        "videos_written": done,
        "videos_skipped": skipped,
        "frames": frames_total,
        "batch_size": batch_size,
        "load_seconds": round(load_seconds, 1),
        "seconds": round(elapsed, 1),
        "frames_per_second": round(frames_total / elapsed, 2) if elapsed and frames_total else None,
        "projected_gpu_hours_this_index": round(
            sum(len(v.frame_paths) for v in index.videos) / (frames_total / elapsed) / 3600, 3)
        if elapsed and frames_total else None,
        "shard_megabytes_each": round(np.mean(written) / 1e6, 1) if written else None,
        "projected_total_gigabytes": round(np.mean(written) * len(index.videos) / 1e9, 1) if written else None,
        "temporal_spread_relative": round(float(np.mean(spreads)), 6) if spreads else None,
    }


_PROJECTION = {}
_COLLAPSE_DEVIATION = []


def collapse_temporal(tokens, n_temporal):
    """Average a static clip's identical temporal positions into one grid.

    V-JEPA 2 returns 32 temporal positions x 256 spatial tokens for a 64-frame
    clip. The clip is one frame repeated, so the temporal axis carries nothing,
    and keeping it made a single video's shard 389MB, or 194GB over the dataset.

    The spread across temporal positions is recorded, but it is NOT a leakage
    check. Measured at 0.89 of mean magnitude: the encoder applies positional
    encodings per temporal position, so its outputs differ even though every
    position saw the identical frame. Leakage is ruled out by the bitwise
    assertion on the input tensor, not by this number. It is kept as a drift
    monitor: a sudden change would mean the clip construction changed.

    Averaging stays correct regardless, since each spatial index is averaged
    over copies that all saw the same content.
    """
    if n_temporal <= 1 or tokens.shape[0] % n_temporal != 0:
        return tokens
    grouped = tokens.reshape(n_temporal, tokens.shape[0] // n_temporal, tokens.shape[-1])
    scale = float(np.abs(grouped).mean()) + 1e-8
    _COLLAPSE_DEVIATION.append(float(grouped.std(axis=0).mean() / scale))
    return grouped.mean(axis=0)


def pool_grid(tokens, factor):
    """Average-pool a square token grid by an integer factor.

    Keeps the token budget fixed when the encoder runs at a larger input, so
    the comparison across resolutions is about what the encoder saw rather than
    about how many tokens a head was handed.
    """
    n_tokens = tokens.shape[0]
    side = int(round(np.sqrt(n_tokens)))
    if side * side != n_tokens or side % factor:
        return tokens
    grid = tokens.reshape(side, side, tokens.shape[-1])
    grid = grid.reshape(side // factor, factor, side // factor, factor, tokens.shape[-1])
    return grid.mean(axis=(1, 3)).reshape(-1, tokens.shape[-1])


def project_tokens(tokens, config):
    """Fixed random projection of patch tokens, seeded so every shard agrees."""
    dim = config["extraction"].get("token_projection_dim", 64)
    key = (tokens.shape[-1], dim)
    if key not in _PROJECTION:
        rng = np.random.default_rng(config["splits"]["shuffle_seed"])
        _PROJECTION[key] = rng.normal(size=(tokens.shape[-1], dim)) / np.sqrt(dim)
    return tokens @ _PROJECTION[key]


# ---------------------------------------------------------------------------
# stage: fit
# ---------------------------------------------------------------------------

def rows_path(config, video_name):
    return os.path.join(config["output"]["dir"], "rows", video_name + ".json")


def foreground_pixels(grey, background=None, tolerance=8):
    """Pixels that differ from the background grey level.

    Cubes render on black and cloth on white, so a fixed brightness threshold counts
    the wrong side on one of them. ``background`` comes from the config when the
    renderer's background is known (cloth: 255), because a zoomed-in cloth can cover
    most of the border; otherwise it is the median of the frame border, which on the
    cubes' black background equals ``grey > 8``.
    """
    grey = grey.astype(np.int16)
    if background is None:
        background = np.median(np.concatenate([grey[0], grey[-1], grey[:, 0], grey[:, -1]]))
    return int((np.abs(grey - background) > tolerance).sum())


def stage_rows(config, index, shard_index, n_shards):
    """Per-video static features, one file per video, resumable and shardable.

    Foreground pixel count and the analytic overlap depth are the expensive
    per-frame quantities: the first decodes every PNG, the second runs an
    all-pairs box test. Computing them inside the fit stage made that stage a
    silent multi-hour block with nothing on disk if it timed out.
    """
    from PIL import Image

    size = config["extraction"].get("foreground_size", 128)
    cubes = dataset_kind(config) == "cubes"
    factor = config["dataset"].get("cube_half_extent_factor")
    videos = [v for i, v in enumerate(index.videos) if i % n_shards == shard_index]

    written, skipped = 0, 0
    started = time.time()
    for position, video in enumerate(videos):
        path = rows_path(config, video.name)
        if os.path.exists(path):
            skipped += 1
            continue
        os.makedirs(os.path.dirname(path), exist_ok=True)

        if cubes:
            sim = load_sim(video.path)
            offset, _ = find_step_alignment(sim, video.labels, factor)
            n_states = len(states(sim))
        else:
            # Cloth: per-frame intersecting faces from metrics.py check-labels, one state per frame.
            faces = np.load(os.path.join(config["dataset"]["intersections_dir"], video.name + ".npz"))["faces"]
            with open(os.path.join(video.path, "render_config.json")) as fh:
                cam = json.load(fh)["camera"]
            camera = {"camera_elevation": cam["elevation_deg"], "camera_azimuth": cam["azimuth_deg"],
                      "camera_sweep": cam["azimuth_end_deg"] - cam["azimuth_deg"], "camera_zoom": cam["zoom"]}
            truth = np.array([video.labels[i] for i in range(1, len(faces) + 1)], dtype=bool)
            differ = {(video.name, int(i) + 1) for i in np.nonzero(faces.any(axis=1) != truth)[0]}
            if len(faces) != len(video.labels) or differ - label_gate_exceptions(config):
                raise RuntimeError(video.name + ": intersecting faces disagree with labels at "
                                   + str(sorted(differ - label_gate_exceptions(config))[:5]))

        rows = []
        for frame_index in sorted(video.frame_paths):
            frame_path = video.frame_paths[frame_index]
            grey = np.asarray(Image.open(frame_path).convert("L").resize((size, size)))
            row = {
                "video": video.name,
                "seed": video.seed,
                "condition": video.condition,
                "n_objects": video.n_objects,
                "fold": video.fold,
                "frame_index": frame_index,
                "label": video.labels[frame_index],
                "png_bytes": os.path.getsize(frame_path),
                "foreground": foreground_pixels(grey, config["dataset"].get("background_grey")),
                "slices": slice_membership(video, frame_index),
            }
            if not cubes:
                row["overlap_n_faces"] = int(faces[frame_index - 1].sum())  # labels.csv is 1-based
                row.update(camera)
            elif 0 <= frame_index + offset < n_states:
                state_index = frame_index + offset
                total, worst, count = penetration_depths_vectorised(
                    sim, state_index, factor
                )
                row["overlap_depth_total"] = total
                row["overlap_depth_max_pair"] = worst
                row["overlap_n_pairs"] = count
            rows.append(row)

        write_json(path, {"video": video.name, "rows": rows})
        written += 1
        if written % 10 == 0:
            rate = written / max(time.time() - started, 1e-9)
            remaining = (len(videos) - position - 1) / max(rate, 1e-9)
            print(
                "rows: " + str(written) + " written, " + str(skipped) + " skipped, "
                + format(rate * 60, ".1f") + " videos/min, ~"
                + format(remaining / 60, ".0f") + " min left",
                flush=True,
            )

    return {
        "stage": "rows",
        "shard_index": shard_index,
        "n_shards": n_shards,
        "videos_written": written,
        "videos_skipped": skipped,
        "seconds": round(time.time() - started, 1),
    }


def load_rows(config, index):
    rows = []
    missing = []
    for video in index.videos:
        path = rows_path(config, video.name)
        if not os.path.exists(path):
            missing.append(video.name)
            continue
        with open(path) as fh:
            rows.extend(json.load(fh)["rows"])
    if missing:
        raise RuntimeError(
            str(len(missing)) + " videos have no row file; run --stage rows first. "
            "First few: " + ", ".join(missing[:3])
        )
    return rows


def shortcut_features(config, rows):
    """Shortcut cues per dataset, as (scalar, vector) dicts of row -> feature.

    Cubes keep the v1 set. Cloth has one object, so object count is a constant and
    is dropped; the simulator and the per-video camera take its place.
    """
    scalar = {"png_bytes": lambda r: r["png_bytes"], "foreground": lambda r: r["foreground"]}
    vector = {}
    if dataset_kind(config) == "cubes":
        scalar["object_count"] = lambda r: r["n_objects"]
    else:
        condition_code = {c: i for i, c in enumerate(sorted({r["condition"] for r in rows}))}
        scalar["condition"] = lambda r: condition_code[r["condition"]]
        vector["camera"] = lambda r: [r["camera_elevation"], r["camera_azimuth"],
                                      r["camera_sweep"], r["camera_zoom"]]
    return scalar, vector


def fit_all_rungs(config, index, rows):
    """Cross-validated by seed. Every rung predicts on its held-out fold only."""
    n_folds = config["splits"]["n_folds"]
    frames_per_video = config["dataset"]["frames_per_video"]
    by_key = {(r["video"], r["frame_index"]): r for r in rows}

    # Encoders are loaded one at a time, not both up front. Holding both token
    # tables at once, in float64, would need about 100 GB.
    scalar_shortcuts, vector_shortcuts = shortcut_features(config, rows)
    for fold in range(n_folds):
        fold_started = time.time()
        train = [r for r in rows if r["fold"] != fold]
        test = [r for r in rows if r["fold"] == fold]
        if not train or not test:
            continue
        print("fold " + str(fold) + ": " + str(len(train)) + " train, "
              + str(len(test)) + " test", flush=True)

        # Rung 0. P(y|t) is binned rather than monotone on purpose: an isotonic
        # or raw-index fit has the AUROC of the raw index by construction.
        time_model = BinnedTimeModel(frames_per_video=frames_per_video).fit(
            [r["frame_index"] for r in train], [r["label"] for r in train]
        )
        labels = [r["label"] for r in train]
        binned = {name: BinnedFeatureModel().fit([get(r) for r in train], labels)
                  for name, get in scalar_shortcuts.items()}
        multi = {name: JointShortcutModel().fit([get(r) for r in train], labels)
                 for name, get in vector_shortcuts.items()}
        # The joint floor sees every shortcut this dataset has, together with time.
        joint_features = lambda r: ([r["frame_index"]] + [get(r) for get in scalar_shortcuts.values()]
                                    + [x for get in vector_shortcuts.values() for x in get(r)])
        joint = JointShortcutModel().fit([joint_features(r) for r in train], labels)

        for r in test:
            r["p_shortcut_frame_index"] = float(time_model.predict_proba([r["frame_index"]])[0])
            for name, model in binned.items():
                r["p_shortcut_" + name] = float(model.predict_proba([scalar_shortcuts[name](r)])[0])
            for name, model in multi.items():
                r["p_shortcut_" + name] = float(model.predict_proba([vector_shortcuts[name](r)])[0])
            r["p_shortcut_joint"] = float(joint.predict_proba([joint_features(r)])[0])

        # Rungs 2 and 3, both heads, regularisation chosen on the training folds
        # rather than hardcoded: on a small subset the mean-pooled head was
        # 87.5% saturated at 0 or 1, which makes its probabilities meaningless.
        print("fold " + str(fold) + " shortcuts done in "
              + format(time.time() - fold_started, ".0f") + "s", flush=True)

    # Resume: predictions already written by an earlier attempt are carried in,
    # and any fold that already has them is skipped. The token-max head takes
    # about ten minutes per fold, so ten folds can be interrupted and a
    # timeout without this would discard every completed fold.
    restored = restore_partial(config, by_key)
    if restored:
        print("resumed " + str(restored) + " predictions from a previous attempt",
              flush=True)

    # One encoder at a time, all folds, then the table is freed before the next.
    for encoder in config["encoders"]:
        table = load_features(config, index, encoder)
        if not table:
            print("no features for " + encoder + "; skipping", flush=True)
            continue
        print(encoder + ": " + str(len(table)) + " frames of features", flush=True)

        for fold in range(n_folds):
            started = time.time()
            train = [r for r in rows if r["fold"] != fold]
            test = [r for r in rows if r["fold"] == fold]
            if not train or not test:
                continue
            # A fold counts as done only when every head has written to it, so
            # adding a head does not get silently skipped by an older partial.
            expected = ["p_" + encoder + suffix
                        for suffix in ("_mean", "_tokenmax", "_mlp_mean", "_mlp_tokenmax")]
            if all(all(column in r for column in expected) for r in test):
                print("  " + encoder + " fold " + str(fold) + " already done, skipping",
                      flush=True)
                continue
            fit_encoder_heads(config, encoder, table, train, test, by_key)
            print("  " + encoder + " fold " + str(fold) + " in "
                  + format(time.time() - started, ".0f") + "s", flush=True)
            # Written after every fold so a kill keeps what is already fitted.
            write_json(
                os.path.join(config["output"]["dir"], "predictions_partial.json"),
                {"encoder": encoder, "folds_done": fold + 1, "rows": serialise_rows(rows)},
            )

        del table
        gc.collect()

    return rows


def restore_partial(config, by_key):
    """Copy predictions from an earlier attempt's partial file into the rows.

    Only prediction columns are taken; labels, folds and slice membership are
    recomputed from the dataset every run so a stale partial cannot poison them.
    """
    path = os.path.join(config["output"]["dir"], "predictions_partial.json")
    if not os.path.exists(path):
        return 0
    try:
        with open(path) as fh:
            payload = json.load(fh)
    except (ValueError, OSError):
        return 0

    restored = 0
    for record in payload.get("rows", []):
        key = (record.get("video"), record.get("frame_index"))
        row = by_key.get(key)
        if row is None:
            continue
        if record.get("fold") != row["fold"]:
            raise RuntimeError(path + ": " + str(key) + " is in fold " + str(record.get("fold"))
                               + ", now " + str(row["fold"]) + "; delete it to refit")
        for name, value in record.items():
            if (name.startswith("p_") or name.startswith("argmax_token_")
                    or name.startswith("l2_")) and value is not None:
                row[name] = value
                restored += 1
    return restored


def serialise_rows(rows):
    out = []
    for row in rows:
        record = dict(row)
        if isinstance(record.get("slices"), list):
            record["slices"] = ",".join(record["slices"])
        out.append(record)
    return out


def load_features(config, index, encoder):
    """Frame features keyed by (video, frame index).

    Two things here are deliberate and keep memory bounded.

    Each array is pulled out of the npz ONCE. Indexing ``blob["tokens"]`` inside
    the loop re-reads and re-decompresses the whole array on every iteration,
    and the row taken from it is a view that keeps that entire copy alive, so
    200 frames of one video held 200 separate 13MB arrays instead of one.

    Each row is then copied, so no stored value is a view onto a parent array
    that would otherwise stay resident for the life of the table.
    """
    table = {}
    for video in index.videos:
        path = shard_path(config, encoder, video.name)
        if not os.path.exists(path):
            continue
        with np.load(path) as blob:
            pooled = blob["pooled"]
            tokens = blob["tokens"]
            frame_indices = blob["frame_index"]
            for position, frame_index in enumerate(frame_indices):
                table[(video.name, int(frame_index))] = (
                    pooled[position].copy(),
                    tokens[position].copy(),
                )
    return table


def fit_encoder_heads(config, encoder, table, train, test, by_key):
    train_keys = [(r["video"], r["frame_index"]) for r in train]
    test_keys = [(r["video"], r["frame_index"]) for r in test]
    train_keys = [k for k in train_keys if k in table]
    test_keys = [k for k in test_keys if k in table]
    if not train_keys or not test_keys:
        return

    y_train = [by_key[k]["label"] for k in train_keys]
    if len(set(y_train)) < 2:
        return

    pooled_train = np.stack([table[k][0] for k in train_keys])
    pooled_test = np.stack([table[k][0] for k in test_keys])
    tokens_train = np.stack([table[k][1] for k in train_keys])
    tokens_test = np.stack([table[k][1] for k in test_keys])

    l2 = select_l2(config, pooled_train, y_train, [by_key[k]["seed"] for k in train_keys])
    params = head_params(config, l2)

    mean_head = MeanPooledHead(**params).fit(pooled_train, y_train)
    token_head = TokenMaxHead(**params).fit(tokens_train, y_train)

    mean_scores = mean_head.predict_proba(pooled_test)
    token_scores = token_head.predict_proba(tokens_test)
    argmax = token_head.argmax_token(tokens_test)

    # Non-linear probes on the same two inputs, so the linear-versus-MLP gap is
    # not confounded with the pooling rule.
    mlp_config = dict(config.get("mlp", {}))
    token_overrides = mlp_config.pop("token", {})
    mlp_mean = MLPPooledHead(**mlp_config).fit(pooled_train, y_train)
    # The token head runs over 256 tokens per sample, so its width and batch
    # size are set separately; the pooled head is cheap at any size.
    mlp_token = MLPTokenMaxHead(**{**mlp_config, **token_overrides}).fit(
        tokens_train, y_train
    )
    mlp_mean_scores = mlp_mean.predict_proba(pooled_test)
    mlp_token_scores = mlp_token.predict_proba(tokens_test)
    mlp_argmax = mlp_token.argmax_token(tokens_test)

    for position, key in enumerate(test_keys):
        row = by_key[key]
        row["p_" + encoder + "_mean"] = float(mean_scores[position])
        row["p_" + encoder + "_tokenmax"] = float(token_scores[position])
        row["p_" + encoder + "_mlp_mean"] = float(mlp_mean_scores[position])
        row["p_" + encoder + "_mlp_tokenmax"] = float(mlp_token_scores[position])
        row["argmax_token_" + encoder] = int(argmax[position])
        row["argmax_token_mlp_" + encoder] = int(mlp_argmax[position])
        row["l2_" + encoder] = l2


# Only these reach a head constructor. The config's heads block also carries
# selection settings, which belong to select_l2 and not to the head.
HEAD_ARGS = ("max_iter", "learning_rate", "l2")


def head_params(config, l2, **overrides):
    """Head constructor arguments, taken by allowlist.

    An allowlist keeps selection-only keys out of the head.
    """
    params = {
        key: value for key, value in config["heads"].items() if key in HEAD_ARGS
    }
    params["l2"] = l2
    params.update(overrides)
    return params


def select_l2(config, X, y, groups, inner_folds=2):
    """Pick L2 on the training data by an inner split of groups. Never on the test fold.

    Selection runs on a subsample with fewer iterations than the final fit: on
    80,000 rows at full iterations it took about 41 minutes per fold, which
    across two encoders and five folds each is some seven hours for a
    hyperparameter that only needs to be picked to the right order of magnitude.
    """
    grid = config["heads"].get("l2_grid", [1e-4, 1e-3, 1e-2, 1e-1, 1.0])
    X = np.asarray(X)
    y = np.asarray(y)
    groups = np.asarray([str(g) for g in groups])

    cap = config["heads"].get("l2_selection_rows", 20000)
    rng = np.random.default_rng(0)
    if len(y) > cap:
        keep = rng.choice(len(y), cap, replace=False)
        X = X[keep]
        y = y[keep]
        groups = groups[keep]

    unique = np.unique(groups)
    order = unique[rng.permutation(len(unique))]
    folds = [np.nonzero(np.isin(groups, part))[0] for part in np.array_split(order, inner_folds)]

    best, best_score = grid[0], -1.0
    for l2 in grid:
        scores = []
        for held in folds:
            mask = np.ones(len(y), dtype=bool)
            mask[held] = False
            if len(set(y[mask])) < 2 or len(set(y[held])) < 2:
                continue
            params = head_params(config, l2)
            params["max_iter"] = config["heads"].get("l2_selection_iters", 100)
            head = MeanPooledHead(**params).fit(X[mask], y[mask])
            value = M.auroc(head.predict_proba(X[held]), y[held])
            if value is not None:
                scores.append(value)
        if scores and float(np.mean(scores)) > best_score:
            best, best_score = l2, float(np.mean(scores))
    return best


# ---------------------------------------------------------------------------
# stage: evaluate
# ---------------------------------------------------------------------------

def score_columns(rows):
    keys = set()
    for row in rows:
        keys.update(k for k in row if k.startswith("p_"))
    return sorted(keys)


def honest_task_metrics(config, index, rows, thresholds=None):
    """Both tasks with the threshold chosen out of fold.

    Picking the threshold on the scores being scored is an oracle, and inflates
    every number. Here each fold's threshold is chosen on the other folds'
    out-of-fold predictions and then applied to this fold, so a video never
    informs the threshold used to judge it. The folds are by seed, so a matched
    pair cannot leak across either.
    """
    if thresholds is None:
        thresholds = [round(0.05 * i, 2) for i in range(1, 20)]

    truth = {v.name: v for v in index.videos}
    by_video = {}
    for row in rows:
        by_video.setdefault(row["video"], []).append(row)

    out = {}
    for column in score_columns(rows):
        # Per video, per threshold: was detection right, and what was the IoU.
        detection_ok = {}
        iou_at = {}
        folds = {}
        actual_positive = {}
        empty_truth = 0

        for name, video_rows in by_video.items():
            scored = [r for r in video_rows if r.get(column) is not None]
            video = truth.get(name)
            if not scored or video is None:
                continue
            folds[name] = video.fold
            # Truth from the index, not the rows: under --require-column the rows
            # start after the first frames, and a video whose violation sits only
            # there is still a positive video.
            actual = 1 if video.positives else 0
            actual_positive[name] = actual

            scored.sort(key=lambda r: r["frame_index"])
            indices = [r["frame_index"] for r in scored]
            values = [r[column] for r in scored]
            true_flags = [r["label"] == 1 for r in scored]
            true_intervals = M.intervals_from_binary(true_flags, indices)
            peak = max(values)

            detection_ok[name] = {}
            iou_at[name] = {}
            if actual == 1 and not true_intervals:
                # Every positive precedes the scored frames: no truth to localise.
                empty_truth += 1
            for threshold in thresholds:
                detection_ok[name][threshold] = int((1 if peak > threshold else 0) == actual)
                if actual == 1 and true_intervals:
                    predicted = M.intervals_from_binary(
                        [v > threshold for v in values], indices
                    )
                    iou_at[name][threshold] = M.temporal_iou(predicted, true_intervals)

        if not folds:
            continue

        all_folds = sorted(set(folds.values()))
        chosen_detection, chosen_localisation = {}, {}
        for fold in all_folds:
            others = [n for n in folds if folds[n] != fold]
            if not others:
                continue
            chosen_detection[fold] = max(
                thresholds,
                key=lambda t: np.mean([detection_ok[n][t] for n in others]),
            )
            positive_others = [n for n in others if iou_at[n]]
            if positive_others:
                chosen_localisation[fold] = max(
                    thresholds,
                    key=lambda t: np.mean([iou_at[n][t] for n in positive_others]),
                )

        detection_scores = [
            detection_ok[n][chosen_detection[folds[n]]]
            for n in folds if folds[n] in chosen_detection
        ]
        localisation_scores = [
            iou_at[n][chosen_localisation[folds[n]]]
            for n in folds
            if iou_at[n] and folds[n] in chosen_localisation
        ]

        out[column] = {
            "detection_accuracy": round(float(np.mean(detection_scores)), 4)
            if detection_scores else None,
            "localisation_iou": round(float(np.mean(localisation_scores)), 4)
            if localisation_scores else None,
            "n_videos": len(detection_scores),
            "n_positive_videos": len(localisation_scores),
            "n_empty_truth": empty_truth,
            "thresholds_by_fold": {
                "detection": chosen_detection,
                "localisation": chosen_localisation,
            },
        }
    return out


def sweep_task_metrics(config, index, rows, thresholds=None):
    """Each method at its own best threshold, for both tasks.

    A single fixed threshold is not a fair comparison: at 0.5 the binned
    frame-index and object-count models never fire at all, so they score zero on
    localisation for a reason that has nothing to do with what they encode.
    Every method is given its best threshold, which is generous to all of them
    equally and is an upper bound on each.
    """
    if thresholds is None:
        thresholds = [round(0.05 * i, 2) for i in range(1, 20)]

    best = {}
    for threshold in thresholds:
        metrics = task_metrics(config, index, rows, threshold=threshold)
        for column, block in metrics.items():
            if column == "baseline_condition_only":
                best.setdefault(column, block)
                continue
            accuracy = block["detection"]["accuracy"]
            iou = block["localisation"].get("temporal_iou_mean") or 0.0
            entry = best.setdefault(column, {"detection": None, "localisation": None})
            if entry["detection"] is None or accuracy > entry["detection"]["accuracy"]:
                entry["detection"] = dict(block["detection"], threshold=threshold)
            if entry["localisation"] is None or iou > (
                entry["localisation"].get("temporal_iou_mean") or 0.0
            ):
                entry["localisation"] = dict(block["localisation"], threshold=threshold)
    return best


def task_metrics(config, index, rows, threshold=0.5):
    """The two tasks as originally posed, reported as accuracies.

    Detection: does this video contain a violation at all. The video score is
    the maximum frame probability, which is the definition the task uses,
    y_V = max_t y_t. Reported next to a condition-only baseline, because 243 of
    250 collisions-off videos contain one and none of the collisions-on videos
    do, so naming the condition answers it without locating anything.

    Localisation: for videos that do contain a violation, which frames. Scored
    as temporal intersection over union against the true interval set, as frame
    accuracy inside those videos, and as onset latency in frames.
    """
    by_video = {}
    for row in rows:
        by_video.setdefault(row["video"], []).append(row)

    truth = {v.name: v for v in index.videos}
    columns = score_columns(rows)
    out = {}

    for column in columns:
        video_true, video_pred = [], []
        ious, latencies, frame_accuracies = [], [], []
        empty_truth = 0

        for name, video_rows in by_video.items():
            scored = [r for r in video_rows if r.get(column) is not None]
            if not scored:
                continue
            video = truth.get(name)
            if video is None:
                continue

            # Truth from the index, not the rows: under --require-column the rows
            # start after the first frames, and a video whose violation sits only
            # there is still a positive video.
            actual = 1 if video.positives else 0
            predicted = 1 if max(r[column] for r in scored) > threshold else 0
            video_true.append(actual)
            video_pred.append(predicted)

            if actual != 1:
                continue

            scored.sort(key=lambda r: r["frame_index"])
            indices = [r["frame_index"] for r in scored]
            predicted_flags = [r[column] > threshold for r in scored]
            true_flags = [r["label"] == 1 for r in scored]

            if any(true_flags):
                ious.append(
                    M.temporal_iou(
                        M.intervals_from_binary(predicted_flags, indices),
                        M.intervals_from_binary(true_flags, indices),
                    )
                )
            else:
                # Every positive precedes the scored frames: no truth to localise.
                empty_truth += 1
            latency = M.onset_latency(
                M.intervals_from_binary(predicted_flags, indices),
                M.intervals_from_binary(true_flags, indices),
            )
            if latency is not None:
                latencies.append(abs(latency))
            frame_accuracies.append(
                float(np.mean([p == t for p, t in zip(predicted_flags, true_flags)]))
            )

        if not video_true:
            continue

        video_true = np.array(video_true)
        video_pred = np.array(video_pred)
        positives = video_true == 1
        negatives = ~positives
        out[column] = {
            "detection": {
                "accuracy": round(float((video_true == video_pred).mean()), 4),
                "n_videos": int(len(video_true)),
                "positive_rate": round(float(positives.mean()), 4),
                "recall": round(float((video_pred[positives] == 1).mean()), 4)
                if positives.any() else None,
                "specificity": round(float((video_pred[negatives] == 0).mean()), 4)
                if negatives.any() else None,
            },
            "localisation": {
                "temporal_iou_mean": round(float(np.mean(ious)), 4) if ious else None,
                "temporal_iou_median": round(float(np.median(ious)), 4) if ious else None,
                "frame_accuracy_in_positive_videos": round(float(np.mean(frame_accuracies)), 4)
                if frame_accuracies else None,
                "onset_latency_median_frames": round(float(np.median(latencies)), 1)
                if latencies else None,
                "n_videos": len(ious),
                "n_empty_truth": empty_truth,
            },
        }

    # The baseline that makes the detection number readable: predict a violation
    # whenever the video is a collisions-off one, using nothing else.
    condition_true, condition_pred = [], []
    for video in index.videos:
        condition_true.append(1 if video.positives else 0)
        condition_pred.append(1 if video.can_violate else 0)
    condition_true = np.array(condition_true)
    condition_pred = np.array(condition_pred)
    out["baseline_condition_only"] = {
        "detection": {
            "accuracy": round(float((condition_true == condition_pred).mean()), 4),
            "n_videos": int(len(condition_true)),
            "positive_rate": round(float((condition_true == 1).mean()), 4),
            "note": "predicts a violation for every video from a condition that can violate, nothing else",
        },
        "localisation": {"note": "not applicable, this baseline locates nothing"},
    }
    return out


def evaluate(config, index, rows):
    """Pooled metrics on every slice, plus per-video on the primary one."""
    min_negatives = config["evaluation"].get("min_interior_negatives", 3)
    by_video = {v.name: v for v in index.videos}
    eligible = {
        v.name for v in index.videos
        if v.condition in INTERIOR_CONDITIONS[v.kind] and len(v.interior_negatives()) >= min_negatives
    }

    summary = {"slices": {}, "primary": {}, "ci_resampling_unit": "group (cube seed pair / cloth scene)"}
    group_of = {v.name: v.seed for v in index.videos}
    slice_resamples = config["evaluation"].get("slice_bootstrap_resamples", 200)

    for slice_name in slices_for(config):
        subset = [r for r in rows if slice_name in r["slices"]]
        if not subset:
            continue
        block = {
            "n_frames": len(subset),
            "n_videos": len({r["video"] for r in subset}),
            "positive_rate": round(float(np.mean([r["label"] for r in subset])), 4),
            "scores": {},
        }
        for column in score_columns(subset):
            scored = [r for r in subset if r.get(column) is not None]
            if len(scored) < 20:
                continue
            block["scores"][column] = {
                "auroc": M.auroc([r[column] for r in scored], [r["label"] for r in scored]),
                "average_precision": M.average_precision(
                    [r[column] for r in scored], [r["label"] for r in scored]
                ),
                "n": len(scored),
                "auroc_ci": M.grouped_bootstrap_metric(
                    [r[column] for r in scored], [r["label"] for r in scored],
                    [group_of[r["video"]] for r in scored], n_resamples=slice_resamples,
                    seed=config["evaluation"].get("bootstrap_seed", 0),
                ),
                "saturated_fraction": round(
                    float(
                        np.mean(
                            [
                                (r[column] < 1e-6) or (r[column] > 1 - 1e-6)
                                for r in scored
                            ]
                        )
                    ),
                    4,
                ),
            }
        summary["slices"][slice_name] = block

    # The primary measurement: per-video on the interior slice, videos with
    # fewer than min_negatives excluded because their AUROC is quantised.
    primary = [r for r in rows if "interior" in r["slices"] and r["video"] in eligible]
    summary["primary"] = {
        "n_videos": len({r["video"] for r in primary}),
        "n_groups": len({group_of[r["video"]] for r in primary}),
        # Fixed in advance: fewer qualifying groups than this is reported as
        # underpowered, never as support or refutation.
        "underpowered": len({group_of[r["video"]] for r in primary})
        < config["evaluation"].get("min_primary_groups", 10),
        "n_frames": len(primary),
        "min_interior_negatives": min_negatives,
        "scores": {},
    }
    for column in score_columns(primary):
        scored = [dict(r, score=r[column]) for r in primary if r.get(column) is not None]
        if not scored:
            continue
        per_video = M.per_video_auroc(scored)
        if per_video:
            summary["primary"]["scores"][column] = M.grouped_bootstrap_ci(
                per_video.values(), [group_of[v] for v in per_video],
                n_resamples=config["evaluation"].get("bootstrap_resamples", 2000),
                seed=config["evaluation"].get("bootstrap_seed", 0),
            )

    # Time as a score, the pixel-free reference, computed the same way.
    reference = [dict(r, score=-r["frame_index"]) for r in primary]
    per_video = M.per_video_auroc(reference)
    if per_video:
        summary["primary"]["scores"]["reference_negative_frame_index"] = M.grouped_bootstrap_ci(
            per_video.values(), [group_of[v] for v in per_video],
            n_resamples=config["evaluation"].get("bootstrap_resamples", 2000),
            seed=config["evaluation"].get("bootstrap_seed", 0),
        )

    summary["tasks"] = task_metrics(config, index, rows)
    summary["tasks_best_threshold"] = sweep_task_metrics(config, index, rows)
    summary["tasks_honest"] = honest_task_metrics(config, index, rows)
    summary["videos_excluded_for_few_negatives"] = sorted(
        {
            v.name
            for v in index.videos
            if v.condition in INTERIOR_CONDITIONS[v.kind] and v.interior_negatives() and v.name not in eligible
        }
    )
    return summary


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------

def write_json(path, payload):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".partial"
    with open(tmp, "w") as fh:
        json.dump(payload, fh, indent=2, default=str)
    os.replace(tmp, path)


def ladder_main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--stage", required=True,
                        choices=["extract", "rows", "fit", "evaluate"])
    parser.add_argument("--encoder", default="vjepa2")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--n-shards", type=int, default=1)
    parser.add_argument("--predictions", default=None,
                        help="Evaluate this predictions file instead of the default")
    parser.add_argument("--summary-name", default="summary.json")
    parser.add_argument("--require-column", default=None,
                        help="Evaluate only rows where this score exists, so every column is compared on the "
                             "same frames (the surprise readout cannot score the first context window)")
    args = parser.parse_args()

    config = load_config(args.config)
    if config.get("extract_only") and args.stage != "extract":
        # A config that lists only some encoders but shares another config's output
        # dir would overwrite that config's predictions and summary.
        print("config " + args.config + " is extract_only; stage " + args.stage + " refused")
        return 2
    out_dir = config["output"]["dir"]
    os.makedirs(out_dir, exist_ok=True)
    index = build_index(config)
    print("dataset " + dataset_kind(config) + ", " + str(len(index.videos)) + " videos, root "
          + config["dataset"]["root"] + ", output " + out_dir, flush=True)

    stamp = datetime.now(timezone.utc).isoformat()

    if args.stage == "extract":
        result = stage_extract(config, index, args.encoder, args.shard_index, args.n_shards)
        result["generated"] = stamp
        write_json(
            os.path.join(out_dir, "extract_" + args.encoder + "_" + str(args.shard_index) + ".json"),
            result,
        )
        print(json.dumps(result, indent=2))
        return 0

    if args.stage == "rows":
        result = stage_rows(config, index, args.shard_index, args.n_shards)
        result["generated"] = stamp
        write_json(
            os.path.join(out_dir, "rows_" + str(args.shard_index) + ".json"), result
        )
        print(json.dumps(result, indent=2))
        return 0

    if args.stage == "fit":
        # Static per-frame features come off disk; this stage only fits.
        rows = load_rows(config, index)
        print("loaded " + str(len(rows)) + " rows", flush=True)
        rows = fit_all_rungs(config, index, rows)
        for row in rows:
            row["slices"] = ",".join(row["slices"]) if isinstance(row["slices"], list) else row["slices"]
        write_json(os.path.join(out_dir, "predictions.json"),
                   {"generated": stamp, "config": config, "rows": rows})
        print("wrote predictions for " + str(len(rows)) + " frames")
        return 0

    if args.stage == "evaluate":
        # A partial is a legitimate input: one encoder's folds can all be done
        # while another's are still fitting, and its numbers are final.
        source = args.predictions or os.path.join(out_dir, "predictions.json")
        if not os.path.exists(source):
            source = os.path.join(out_dir, "predictions_partial.json")
        print("evaluating " + os.path.basename(source), flush=True)
        with open(source) as fh:
            payload = json.load(fh)
        rows = payload["rows"]
        if args.require_column:
            rows = [r for r in rows if r.get(args.require_column) is not None]
            print("restricted to " + str(len(rows)) + " rows with " + args.require_column, flush=True)
        for row in rows:
            if isinstance(row["slices"], str):
                row["slices"] = row["slices"].split(",")
        summary = evaluate(config, index, rows)
        summary["required_column"] = args.require_column
        if args.require_column:
            # Localisation is scored on the frames that remain, so a violation that
            # starts before scoring begins has a truncated true interval.
            first = {}
            for r in rows:
                first[r["video"]] = min(first.get(r["video"], r["frame_index"]), r["frame_index"])
            summary["videos_with_positives_before_scoring"] = sorted(
                v.name for v in index.videos if v.name in first and any(f < first[v.name] for f in v.positives))
        summary["generated"] = stamp
        summary["source"] = os.path.basename(source)
        write_json(os.path.join(out_dir, args.summary_name), summary)
        print("\n=== TASK 1, detection: does this video contain a violation ===", flush=True)
        print("=== TASK 2, localisation: which frames, in videos that do ===\n", flush=True)
        for column, block in sorted(summary["tasks"].items()):
            detection = block["detection"]
            localisation = block["localisation"]
            print(column.ljust(34)
                  + " detect_acc=" + format(detection["accuracy"], ".4f")
                  + " recall=" + str(detection.get("recall"))
                  + " spec=" + str(detection.get("specificity"))
                  + " | loc_iou=" + str(localisation.get("temporal_iou_mean"))
                  + " frame_acc=" + str(localisation.get("frame_accuracy_in_positive_videos"))
                  + " onset=" + str(localisation.get("onset_latency_median_frames")),
                  flush=True)

        print("\n=== threshold chosen OUT OF FOLD, the honest numbers ===", flush=True)
        for column, block in sorted(summary["tasks_honest"].items()):
            print(column.ljust(30)
                  + " detect_acc=" + str(block["detection_accuracy"])
                  + " loc_iou=" + str(block["localisation_iou"])
                  + " n=" + str(block["n_videos"])
                  + "/" + str(block["n_positive_videos"]), flush=True)

        print("\n=== each method at its own best threshold, an upper bound ===", flush=True)
        for column, block in sorted(summary["tasks_best_threshold"].items()):
            detection = block["detection"] or {}
            localisation = block["localisation"] or {}
            print(column.ljust(30)
                  + " detect_acc=" + str(detection.get("accuracy"))
                  + "@t=" + str(detection.get("threshold"))
                  + " recall=" + str(detection.get("recall"))
                  + " spec=" + str(detection.get("specificity"))
                  + " | loc_iou=" + str(localisation.get("temporal_iou_mean"))
                  + "@t=" + str(localisation.get("threshold"))
                  + " frame_acc=" + str(localisation.get("frame_accuracy_in_positive_videos"))
                  + " onset=" + str(localisation.get("onset_latency_median_frames")),
                  flush=True)

        print("\n" + json.dumps(summary["primary"], indent=2))
        for slice_name, block in summary["slices"].items():
            print("\n== " + slice_name + "  n=" + str(block["n_frames"])
                  + "  positive_rate=" + str(block["positive_rate"]), flush=True)
            for column, stats in sorted(block["scores"].items()):
                print("  " + column.ljust(34)
                      + " auroc=" + format(stats["auroc"] or 0.0, ".4f")
                      + " ap=" + format(stats["average_precision"] or 0.0, ".4f")
                      + " n=" + str(stats["n"])
                      + " saturated=" + format(stats["saturated_fraction"], ".3f"))
        return 0


####################################################################################################
# Patch maps and spatial scoring (Where in the frame)
####################################################################################################
# Spatial localisation of the token-max probes, scored against ground-truth masks.
#
# The token-max heads score every patch and keep the maximum, but the ladder stores
# only that maximum and its argmax. This keeps the whole map and scores it as a
# violation mask. Nothing here is trained on a spatial label: the heads are the
# frame-label heads of the ladder, refitted on the same folds with the same L2, so
# the question is whether a probe trained to say *when* also says *where*.
#
# Three stages, each resumable, plus a cube check:
#
#   truth  per video, ground-truth pixel counts per encoder patch (cloth:
#          visible_512 from metrics.py build-masks; cubes: overlap of the
#          intersecting pair's rasterised silhouettes; valid-contact conditions: empty),
#          foreground counts per cell for the baselines, and the truth's boxes.
#   maps   refit TokenMaxHead and MLPTokenMaxHead per fold exactly as
#          fit_encoder_heads does, and write every token's logit for the
#          test fold (float32, so saturated probabilities do not tie). The refit
#          must reproduce the ladder's stored p_<enc>_tokenmax, or the fold goes to
#          a _failed file that the score stage refuses.
#   score  mask IoU, box IoU, spatio-temporal IoU, a threshold-free spatial AUROC
#          and a pointing-game hit rate, against centre, foreground, random, a
#          training-fold prior of where violations sit, and prior x foreground,
#          all on the encoder's own grid and crop; an oracle that knows the truth
#          but is limited to that grid; paired probe-minus-baseline intervals; and
#          the area selected on valid-contact videos (spatial false firing).
#   cube_alignment  rendered foreground vs rasterised silhouettes at step offsets
#          -1, 0, +1, to show the cube truth sits on the pixels it claims to.
#
# Geometry. A patch is mapped to the pixels of the 512 render that the encoder saw.
# The cloth encoders all see the whole frame. On cubes (v1) V-JEPA 2 and DINOv2 used their processors'
# resize-then-centre-crop, so the grid covers the central ~88% of the frame and
# truth outside it is unreachable; that is counted, not dropped.
#
# Masks come from two rules, each with its parameter chosen on the other folds
# (mean per-frame mask IoU), never on the frames being scored, for probes and
# baselines alike: an absolute threshold, and the top-k cells of each frame, which
# does not depend on the probability scale of the fold's model.
#
# Usage:
#     python probes.py patch-maps --config configs/cloth_twist_v2.yaml --stage truth
#     python probes.py patch-maps --config configs/cloth_twist_v2.yaml --stage maps [--encoder dinov2]
#     python probes.py patch-maps --config configs/cloth_twist_v2.yaml --stage score

import argparse
import glob
import json
import os
import sys
import time
from datetime import datetime, timezone
from multiprocessing import Pool

import numpy as np
from PIL import Image
from scipy import ndimage


import metrics as M  # noqa: E402

RENDER = 512
# Candidate thresholds are quantiles of the training folds' cell scores on positive frames.
THRESHOLD_QUANTILES = [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97, 0.98, 0.99, 0.995]
HEADS = ("linear", "mlp")


def out_dir(config, *parts):
    """patch_maps.dir in the config if set, else <output>/patch_maps."""
    base = config.get("patch_maps", {}).get("dir") or os.path.join(config["output"]["dir"], "patch_maps")
    return os.path.join(base, *parts)


# ---------------------------------------------------------------------------
# geometry: which pixels of the render each patch covers
# ---------------------------------------------------------------------------

def crop_fraction(spec):
    """Share of the square frame's side the encoder saw.

    An explicit image_size means resize-only (models.match_crop_to_size or
    preprocess_probe_frames), so the whole frame. Otherwise the checkpoint's own
    processor ran, and its centre crop is read from the cached processor config.
    """
    if spec.get("image_size") is not None or spec.get("kind") in ("cnn", "videomae_v2", "vjepa2_1"):
        return 1.0
    org, name = spec["model_id"].split("/")
    hub = os.path.join(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "hub")
    found = sorted(glob.glob(os.path.join(hub, "models--" + org + "--" + name, "snapshots", "*",
                                          "*preprocessor_config.json")))
    if not found:
        raise FileNotFoundError("no cached processor config for " + spec["model_id"])
    cfg = json.load(open(found[0]))
    if not cfg.get("do_center_crop", False):
        return 1.0
    return float(cfg["crop_size"]["height"]) / float(cfg["size"]["shortest_edge"])


def pixel_to_cell(grid, fraction):
    """Cell index of each of the 512 pixel rows (or columns); -1 outside the crop."""
    width = RENDER * fraction
    origin = (RENDER - width) / 2.0
    centres = np.arange(RENDER) + 0.5
    cell = np.floor((centres - origin) * grid / width).astype(int)
    cell[(cell < 0) | (cell >= grid)] = -1
    return cell


def cell_ids(lookup, grid):
    """Flat cell id of every pixel of the render; -1 outside the crop."""
    rows, cols = lookup[:, None], lookup[None, :]
    return np.where((rows >= 0) & (cols >= 0), rows * grid + cols, -1)


def cell_counts(mask, ids, grid):
    """Pixels of a (512, 512) mask per cell, and the pixels outside the crop."""
    hit = ids[mask]
    counts = np.bincount(hit[hit >= 0], minlength=grid * grid).reshape(grid, grid)
    return counts.astype(np.int32), int((hit < 0).sum())


def cell_areas(lookup, grid):
    return cell_counts(np.ones((RENDER, RENDER), dtype=bool), cell_ids(lookup, grid), grid)


def view_key(grid, fraction):
    return "g" + str(grid) + "_c" + format(fraction, ".4f")


def encoder_views(config, encoders):
    views = {}
    for name in encoders:
        spec = config["encoders"][name]
        with np.load(first_shard(config, name)) as blob:
            n_tokens = blob["tokens"].shape[1]
        grid = int(round(n_tokens ** 0.5))
        if grid * grid != n_tokens:
            raise ValueError(name + ": " + str(n_tokens) + " tokens is not a square grid")
        views[name] = (grid, crop_fraction(spec))
    return views




def first_shard(config, encoder):
    return sorted(glob.glob(os.path.join(config["output"]["dir"], "features", encoder, "*.npz")))[0]


def fitted_encoders(config, rows):
    """Encoders with a patch grid that the ladder fitted on every row (slots have no layout)."""
    out = []
    for name, spec in config["encoders"].items():
        if spec.get("kind") == "slots":
            continue
        present = sum(("l2_" + name) in r for r in rows)
        if present == len(rows):
            out.append(name)
        elif present:
            raise RuntimeError(name + " was fitted on " + str(present) + " of " + str(len(rows)) + " rows")
    return out


# ---------------------------------------------------------------------------
# stage: truth
# ---------------------------------------------------------------------------

def cloth_truth(config, video):
    path = os.path.join(config["output"]["dir"], "masks", video.name + ".npz")
    with np.load(path) as blob:
        visible = blob["visible_512"]
    # Masks are 0-based; dataset frame indices are 1-based for cloth.
    return {index: visible[index - 1] for index in sorted(video.labels) if 0 < index <= len(visible)}


def cube_silhouettes(config, video, calib):
    """Per frame: every body's rasterised silhouette and the intersecting pairs."""
    sim = load_sim(video.path)
    factor = config["dataset"].get("cube_half_extent_factor", 0.5)
    offset, _ = find_step_alignment(sim, video.labels, factor)
    halves = body_half_extents(sim, factor)
    n_steps = len(states(sim))

    def at(step):
        if not 0 <= step < n_steps:
            return None, []
        centres = positions_at(sim, step)
        rotations = [rotation_matrix(r) for r in rotations_at(sim, step)]
        pairs = [(i, j) for i in range(len(centres)) for j in range(i + 1, len(centres))
                 if _obb_overlap(centres[i], halves[i], rotations[i], centres[j], halves[j], rotations[j])]
        return rasterise(centres, halves, calib, RENDER), pairs

    return offset, at


def cube_truth(config, video, calib):
    """Overlap of the rasterised silhouettes of every intersecting pair.

    The silhouettes are axis-aligned boxes from the calibrated top-down projection
    (rasterise), so a rotated cube's mask is its box.
    """
    offset, at = cube_silhouettes(config, video, calib)
    out = {}
    for index in sorted(video.labels):
        mask = np.zeros((RENDER, RENDER), dtype=bool)
        if video.labels[index] == 1:
            silhouettes, pairs = at(index + offset)
            for i, j in pairs:
                mask |= silhouettes[i] & silhouettes[j]
        out[index] = mask
    return out


def foreground_mask(video, index, background):
    """Same rule as foreground_pixels: configured background, else the border median."""
    grey = np.asarray(Image.open(video.frame_paths[index]).convert("L"), dtype=np.int16)
    if grey.shape != (RENDER, RENDER):
        raise ValueError(video.name + " frame " + str(index) + " is " + str(grey.shape))
    if background is None:
        background = np.median(np.concatenate([grey[0], grey[-1], grey[:, 0], grey[:, -1]]))
    return np.abs(grey - background) > 8


def truth_one(task):
    config, video, views, calib = task
    dest = out_dir(config, "truth", video.name + ".npz")
    if os.path.exists(dest):
        return video.name, "skipped", 0
    if not video.can_violate:
        # Valid contact only: no violation to find; kept for the false-firing rate.
        masks = {i: np.zeros((RENDER, RENDER), dtype=bool) for i in sorted(video.labels)}
    elif dataset_kind(config) == "cloth_twist":
        masks = cloth_truth(config, video)
    else:
        masks = cube_truth(config, video, calib)
    dropped = len(video.labels) - len(masks)
    background = config["dataset"].get("background_grey")

    frames = sorted(masks)
    payload = {"frame_index": np.array(frames), "label": np.array([video.labels[i] for i in frames]),
               "truth_px": np.array([int(masks[i].sum()) for i in frames]),
               "can_violate": np.array(video.can_violate), "dropped_frames": np.array(dropped)}
    ids = {key: (cell_ids(pixel_to_cell(g, f), g), g) for key, (g, f) in views.items()}
    fg_cells = {key: [] for key in views}
    for i in frames:
        fg = foreground_mask(video, i, background)
        for key, (cid, g) in ids.items():
            fg_cells[key].append(cell_counts(fg, cid, g)[0])
    for key, (cid, g) in ids.items():
        counts = [cell_counts(masks[i], cid, g) for i in frames]
        payload["cells_" + key] = np.stack([c for c, _ in counts])
        payload["outside_" + key] = np.array([o for _, o in counts])
        payload["foreground_" + key] = np.stack(fg_cells[key])
    boxes = []
    for position, i in enumerate(frames):
        labelled, _ = ndimage.label(masks[i])
        for found in ndimage.find_objects(labelled):
            boxes.append((position, found[0].start, found[1].start, found[0].stop - 1, found[1].stop - 1))
    payload["boxes"] = np.array(boxes, dtype=np.int32).reshape(-1, 5)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    np.savez_compressed(dest, **payload)
    return video.name, "written", dropped


def stage_truth(config, index, rows, workers, calibration=None, max_videos=None):
    encoders = fitted_encoders(config, rows)
    views = {view_key(g, f): (g, f) for g, f in encoder_views(config, encoders).values()}
    calib = json.load(open(calibration))["calibration"] if dataset_kind(config) == "cubes" else None
    videos = index.videos[:max_videos] if max_videos else index.videos
    with Pool(workers) as pool:
        done = pool.map(truth_one, [(config, v, views, calib) for v in videos], chunksize=1)
    return {"videos": len(videos), "written": sum(s == "written" for _, s, _ in done),
            "dropped_frames": {name: d for name, _, d in done if d},
            "views": {k: list(v) for k, v in views.items()}, "encoders": encoders}


def stage_cube_alignment(config, index, calibration, max_videos=10, stride=10, shifts=(-1, 0, 1)):
    """Rendered foreground vs the union of rasterised silhouettes at step offsets around the label alignment.

    The label alignment picks the simulator step for each frame; this checks that the
    same step is the one the pixels show. If a neighbouring step fits better, or the
    fit is poor, the cube truth is not trustworthy.
    """
    calib = json.load(open(calibration))["calibration"]
    videos = [v for v in index.videos if v.can_violate and v.positives][:max_videos]
    by_shift = {shift: [] for shift in shifts}
    for video in videos:
        offset, at = cube_silhouettes(config, video, calib)
        for i in sorted(video.labels)[::stride]:
            fg = foreground_mask(video, i, config["dataset"].get("background_grey"))
            for shift in by_shift:
                silhouettes, _ = at(i + offset + shift)
                if silhouettes is None:
                    continue
                union = np.zeros_like(fg)
                for s in silhouettes:
                    union |= s
                value = M.mask_iou(union, fg)
                if value is not None:
                    by_shift[shift].append(value)
    return {"videos": [v.name for v in videos],
            "silhouette_vs_foreground_iou": {str(k): {"median": round(float(np.median(v)), 4),
                                                      "mean": round(float(np.mean(v)), 4), "n": len(v)}
                                             for k, v in by_shift.items() if v}}


# ---------------------------------------------------------------------------
# stage: maps
# ---------------------------------------------------------------------------

# A map file is written only when the refit reproduces the ladder's stored frame
# scores. The linear head is full-batch from zeros, so it should agree to float
# precision; the MLP is minibatch with momentum and gets a looser bound.
REPRODUCTION = {"linear": {"max_abs_diff": 1e-4, "pearson": 0.99999},
                "mlp": {"max_abs_diff": 1e-3, "pearson": 0.9999}}


def token_logits(head, tokens):
    Z = (np.asarray(tokens, dtype=np.float32) - head.mean_) / head.scale_
    if isinstance(head, MLPTokenMaxHead):
        return np.maximum(Z @ head.w1 + head.b1, 0.0) @ head.w2 + head.b2
    return Z @ head.w + head.b


def reproduction_passes(check):
    return all(check[h]["max_abs_diff"] <= REPRODUCTION[h]["max_abs_diff"]
               and check[h]["pearson"] >= REPRODUCTION[h]["pearson"] for h in REPRODUCTION)


def stage_maps(config, index, rows, encoders):
    """Refit the two token-max heads per fold, as fit_encoder_heads does."""
    by_key = {(r["video"], r["frame_index"]): r for r in rows}
    n_folds = config["splits"]["n_folds"]
    mlp_config = dict(config.get("mlp", {}))
    token_overrides = mlp_config.pop("token", {})
    report, failed = {}, []
    for encoder in encoders:
        if all(os.path.exists(out_dir(config, "maps", encoder, "fold" + str(k) + ".npz")) for k in range(n_folds)):
            print(encoder + ": maps already written", flush=True)
            continue
        table = load_features(config, index, encoder)
        report[encoder] = {}
        for fold in range(n_folds):
            dest = out_dir(config, "maps", encoder, "fold" + str(fold) + ".npz")
            if os.path.exists(dest):
                continue
            started = time.time()
            train = [r for r in rows if r["fold"] != fold]
            test = [r for r in rows if r["fold"] == fold]
            train_keys = [k for k in ((r["video"], r["frame_index"]) for r in train) if k in table]
            test_keys = [k for k in ((r["video"], r["frame_index"]) for r in test) if k in table]
            if len(test_keys) != len(test):
                raise RuntimeError(encoder + " fold " + str(fold) + ": " + str(len(test) - len(test_keys))
                                   + " test frames have no features")
            y_train = [by_key[k]["label"] for k in train_keys]
            l2_values = {by_key[k]["l2_" + encoder] for k in test_keys}
            if len(l2_values) != 1:
                raise RuntimeError(encoder + " fold " + str(fold) + ": L2 not unique " + str(l2_values))
            l2 = l2_values.pop()
            tokens_train = np.stack([table[k][1] for k in train_keys])
            tokens_test = np.stack([table[k][1] for k in test_keys])

            linear = TokenMaxHead(**head_params(config, l2)).fit(tokens_train, y_train)
            mlp = MLPTokenMaxHead(**{**mlp_config, **token_overrides}).fit(tokens_train, y_train)
            logits = {"linear": token_logits(linear, tokens_test).astype(np.float32),
                      "mlp": token_logits(mlp, tokens_test).astype(np.float32)}
            del tokens_train, tokens_test

            check = {}
            for head, column in (("linear", "p_" + encoder + "_tokenmax"),
                                 ("mlp", "p_" + encoder + "_mlp_tokenmax")):
                stored = np.array([by_key[k][column] for k in test_keys])
                refit = 1.0 / (1.0 + np.exp(-logits[head].astype(np.float64).max(axis=1)))
                check[head] = {"max_abs_diff": float(np.abs(stored - refit).max()),
                               "pearson": float(np.corrcoef(stored, refit)[0, 1])}
            passed = reproduction_passes(check)
            report[encoder][fold] = {**check, "passed": passed, "l2": l2}
            if not passed:
                failed.append((encoder, fold))
                dest = dest.replace(".npz", "_failed.npz")
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            np.savez_compressed(dest, video=np.array([k[0] for k in test_keys]),
                                frame_index=np.array([k[1] for k in test_keys]),
                                linear=logits["linear"], mlp=logits["mlp"], check=json.dumps(check))
            print("  " + encoder + " fold " + str(fold) + " in " + format(time.time() - started, ".0f")
                  + "s, " + ("PASS " if passed else "FAIL ") + json.dumps(check), flush=True)
        del table
    report["failed"] = [list(f) for f in failed]
    return report


# ---------------------------------------------------------------------------
# stage: score
# ---------------------------------------------------------------------------

TOP_K = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64]


def weighted_auroc(scores, positive, negative):
    """Pixel AUROC when each cell's pixels share one score. Ties count half."""
    order = np.argsort(scores, kind="mergesort")
    s, p, n = scores[order], positive[order].astype(float), negative[order].astype(float)
    total_p, total_n = p.sum(), n.sum()
    if total_p == 0 or total_n == 0:
        return None
    _, starts = np.unique(s, return_index=True)
    p_group = np.add.reduceat(p, starts)
    n_group = np.add.reduceat(n, starts)
    below = np.concatenate([[0.0], np.cumsum(n_group)[:-1]])
    return float((p_group * (below + 0.5 * n_group)).sum() / (total_p * total_n))


def box_mask_from_cells(selected, lookup):
    """Pixel mask of the component boxes of a selected-cell grid."""
    labelled, _ = ndimage.label(selected)
    out = np.zeros((RENDER, RENDER), dtype=bool)
    for found in ndimage.find_objects(labelled):
        r0, r1 = found[0].start, found[0].stop - 1
        c0, c1 = found[1].start, found[1].stop - 1
        rows = np.nonzero((lookup >= r0) & (lookup <= r1))[0]
        cols = np.nonzero((lookup >= c0) & (lookup <= c1))[0]
        out[rows.min():rows.max() + 1, cols.min():cols.max() + 1] = True
    return out


def iou_of(selected, truth, areas, outside):
    """Per-frame mask IoU from cell sums. selected, truth: (F, cells)."""
    inter = (selected * truth).sum(axis=1)
    union = (selected * areas).sum(axis=1) + truth.sum(axis=1) + outside - inter
    return np.where(union > 0, inter / np.maximum(union, 1), 0.0), inter, union


def top_k_mask(scores, k):
    k = min(k, scores.shape[1])
    order = np.argsort(-scores, axis=1, kind="mergesort")[:, :k]
    selected = np.zeros(scores.shape, dtype=bool)
    np.put_along_axis(selected, order, True, axis=1)
    return selected


def oracle_iou(truth, areas, outside):
    """Best mask IoU any set of cells can reach: the best prefix by truth share (optimal for a ratio)."""
    share = truth / areas
    order = np.argsort(-share, axis=1, kind="mergesort")
    t = np.take_along_axis(truth, order, axis=1).cumsum(axis=1)
    a = np.take_along_axis(np.broadcast_to(areas, truth.shape), order, axis=1).cumsum(axis=1)
    total = truth.sum(axis=1, keepdims=True) + outside[:, None]
    return (t / (a + total - t)).max(axis=1)


def select(scores, rule, parameter):
    return scores >= parameter if rule == "absolute" else top_k_mask(scores, int(parameter))


def choose_parameters(scores, truth, areas, outside, pos_idx, folds, n_folds, rule):
    """Per fold, the threshold (or k) maximising mean mask IoU on the other folds' positive frames."""
    chosen = {}
    for fold in range(n_folds):
        train = pos_idx[folds[pos_idx] != fold]
        candidates = (np.quantile(scores[train], THRESHOLD_QUANTILES) if rule == "absolute" else TOP_K)
        chosen[fold] = float(max(candidates, key=lambda c: iou_of(
            select(scores[train], rule, c), truth[train], areas, outside[train])[0].mean()))
    return chosen


def score_method(scores, view, ctx):
    """Every spatial metric for one map family on one view."""
    truth, areas, outside, lookup, grid = view["truth"], view["areas"], view["outside"], view["lookup"], view["grid"]
    pos_idx, folds, groups = ctx["pos_idx"], ctx["folds"], ctx["groups"]
    out, per_frame = {}, {}

    # Threshold-free, on positive frames.
    auroc = np.empty(len(pos_idx))
    for n, i in enumerate(pos_idx):
        value = weighted_auroc(np.append(scores[i], -np.inf), np.append(truth[i], outside[i]),
                               np.append(areas - truth[i], 0))
        auroc[n] = 0.5 if value is None else value
    pointing = (np.take_along_axis(truth[pos_idx], scores[pos_idx].argmax(axis=1)[:, None], axis=1)[:, 0] > 0)
    per_frame["spatial_auroc"], per_frame["pointing_game"] = auroc, pointing.astype(float)
    out["spatial_auroc"] = M.grouped_bootstrap_ci(auroc, groups[pos_idx])
    out["pointing_game"] = M.grouped_bootstrap_ci(pointing.astype(float), groups[pos_idx])

    for rule in ("absolute", "top_k"):
        chosen = choose_parameters(scores, truth, areas, outside, pos_idx, folds, ctx["n_folds"], rule)
        parameter = np.array([chosen[f] for f in folds])
        if rule == "absolute":
            selected = scores >= parameter[:, None]
        else:
            selected = np.zeros(scores.shape, dtype=bool)
            for k in set(parameter.astype(int)):
                rows_k = parameter.astype(int) == k
                selected[rows_k] = top_k_mask(scores[rows_k], k)
        frame_iou, inter, union = iou_of(selected, truth, areas, outside)
        boxes = np.empty(len(pos_idx))
        for n, i in enumerate(pos_idx):
            boxes[n] = M.mask_iou(box_mask_from_cells(selected[i].reshape(grid, grid), lookup),
                                  ctx["boxes_of"](i)) or 0.0

        # Spatio-temporal IoU per violating video; frames labelled positive with no
        # visible truth (occluded) are left out rather than counted as negatives.
        keep = ~ctx["occluded"]
        st, st_groups = [], []
        for rows_v in ctx["positive_video_rows"]:
            rows_v = rows_v[keep[rows_v]]
            u = union[rows_v].sum()
            st.append(inter[rows_v].sum() / u if u else 0.0)
            st_groups.append(groups[rows_v[0]])

        # top_k always selects k cells, so its valid-contact share is not a false firing.
        valid = ctx["valid_idx"] if rule == "absolute" else []
        selected_share = (selected * areas).sum(axis=1) / float(RENDER * RENDER)
        out[rule] = {
            "parameter_by_fold": chosen,
            "mask_iou": M.grouped_bootstrap_ci(frame_iou[pos_idx], groups[pos_idx]),
            "box_iou": M.grouped_bootstrap_ci(boxes, groups[pos_idx]),
            "spatiotemporal_iou": M.grouped_bootstrap_ci(st, st_groups),
            "selected_share_on_positive_frames": round(float(selected_share[pos_idx].mean()), 5),
            # Valid contact (cloth IPC, cubes collisions on): any selected area is a false firing.
            "valid_contact_selected_share": (round(float(selected_share[valid].mean()), 5) if len(valid) else None),
            "valid_contact_frames_any_selected": (round(float(selected[valid].any(axis=1).mean()), 4)
                                                  if len(valid) else None),
        }
        per_frame[rule + "_mask_iou"] = frame_iou[pos_idx]
        per_frame[rule + "_box_iou"] = boxes
    return out, per_frame


def severity_breakdown(frame_iou, severities):
    """Mean mask IoU per tercile of the frame's truth share (IoU_GT of that frame)."""
    edges = np.quantile(severities, [1 / 3, 2 / 3])
    bins = np.digitize(severities, edges)
    return {name: {"mean_mask_iou": round(float(frame_iou[bins == b].mean()), 4),
                   "n_frames": int((bins == b).sum()),
                   "truth_share_range": [round(float(severities[bins == b].min()), 5),
                                         round(float(severities[bins == b].max()), 5)]}
            for b, name in enumerate(["small", "medium", "large"]) if (bins == b).any()}


def load_maps(config, encoder, n_folds):
    """Logit maps keyed by frame, refusing any fold whose reproduction check failed."""
    maps = {}
    for k in range(n_folds):
        path = out_dir(config, "maps", encoder, "fold" + str(k) + ".npz")
        if not os.path.exists(path):
            raise FileNotFoundError(encoder + ": no maps for fold " + str(k))
        with np.load(path) as blob:
            if not reproduction_passes(json.loads(str(blob["check"]))):
                raise RuntimeError(encoder + " fold " + str(k) + ": reproduction check failed")
            videos, indices = blob["video"], blob["frame_index"]
            linear, mlp = blob["linear"], blob["mlp"]
        for n in range(len(videos)):
            maps[(str(videos[n]), int(indices[n]))] = (linear[n], mlp[n])
    return maps


def write_overlays(config, index, encoder, frames, view, scores, pos_idx, dest_dir, n=3):
    """Frame | truth (red) | probe map | foreground baseline, for n positive frames, by eye."""
    videos = {v.name: v for v in index.videos}
    picks = pos_idx[np.linspace(0, len(pos_idx) - 1, n).astype(int)]
    grid, lookup = view["grid"], view["lookup"]
    os.makedirs(dest_dir, exist_ok=True)
    for i in picks:
        video, frame_index = frames[i]
        rgb = np.asarray(Image.open(videos[video].frame_paths[frame_index]).convert("RGB"), dtype=np.uint8)

        def paint(cell_values):
            img = np.zeros((RENDER, RENDER), dtype=float)
            values = cell_values.reshape(grid, grid)
            inside = (lookup[:, None] >= 0) & (lookup[None, :] >= 0)
            img[inside] = values[np.clip(lookup, 0, None)[:, None].repeat(RENDER, 1)[inside],
                                 np.clip(lookup, 0, None)[None, :].repeat(RENDER, 0)[inside]]
            lo, hi = img[inside].min(), img[inside].max()
            img = (img - lo) / (hi - lo + 1e-12)
            img[~inside] = 0
            return np.repeat((img * 255).astype(np.uint8)[:, :, None], 3, axis=2)

        truth_rgb = rgb.copy()
        truth_rgb[ctx_truth_mask(view, i, lookup, grid)] = (220, 30, 30)
        panels = [rgb, truth_rgb, paint(scores[i]), paint(view["foreground"][i] / view["areas"])]
        Image.fromarray(np.concatenate(panels, axis=1)).resize((4 * 256, 256)).save(
            os.path.join(dest_dir, encoder + "_" + video + "_f" + str(frame_index) + ".png"))


def ctx_truth_mask(view, i, lookup, grid):
    """Cells holding any truth pixel, painted at pixel resolution (for the overlay only)."""
    has = (view["truth"][i] > 0).reshape(grid, grid)
    inside = (lookup[:, None] >= 0) & (lookup[None, :] >= 0)
    out = np.zeros((RENDER, RENDER), dtype=bool)
    rr = np.clip(lookup, 0, None)[:, None].repeat(RENDER, 1)
    cc = np.clip(lookup, 0, None)[None, :].repeat(RENDER, 0)
    out[inside] = has[rr[inside], cc[inside]]
    return out


def stage_score(config, index, rows, encoders, overlays=0):
    views_by_encoder = encoder_views(config, encoders)
    by_key = {(r["video"], r["frame_index"]): r for r in rows}
    group_of = {v.name: v.seed for v in index.videos}
    n_folds = config["splits"]["n_folds"]

    truth = {}
    for path in sorted(glob.glob(out_dir(config, "truth", "*.npz"))):
        with np.load(path) as blob:
            truth[os.path.basename(path)[:-4]] = {k: blob[k] for k in blob.files}
    expected = {v.name for v in index.videos}
    if set(truth) != expected:
        raise RuntimeError("truth missing for " + str(len(expected - set(truth))) + " videos")
    frames = [(video, int(i)) for video in sorted(truth) for i in truth[video]["frame_index"]]
    not_in_rows = [k for k in frames if k not in by_key]
    if not_in_rows:
        raise RuntimeError(str(len(not_in_rows)) + " truth frames have no prediction row")
    position = {video: {int(i): n for n, i in enumerate(truth[video]["frame_index"])} for video in truth}

    def gather(field):
        return np.stack([truth[v][field][position[v][i]] for v, i in frames])

    labels = np.array([by_key[k]["label"] for k in frames])
    can_violate = np.array([bool(truth[v]["can_violate"]) for v, _ in frames])
    truth_px = np.array([truth[v]["truth_px"][position[v][i]] for v, i in frames])
    positive = can_violate & (labels == 1) & (truth_px > 0)
    occluded = can_violate & (labels == 1) & (truth_px == 0)
    pos_idx = np.nonzero(positive)[0]
    folds = np.array([by_key[k]["fold"] for k in frames])
    groups = np.array([group_of[v] for v, _ in frames])
    video_of = np.array([v for v, _ in frames])
    positive_videos = sorted(set(video_of[pos_idx]))
    ctx = {
        "pos_idx": pos_idx, "folds": folds, "groups": groups, "n_folds": n_folds, "occluded": occluded,
        "valid_idx": np.nonzero(~can_violate)[0],
        "positive_video_rows": [np.nonzero(video_of == v)[0] for v in positive_videos],
    }

    def boxes_of(row):
        video, index_ = frames[row]
        boxes = truth[video]["boxes"]
        mine = boxes[boxes[:, 0] == position[video][index_]][:, 1:]
        return M.box_mask([tuple(b) for b in mine], (RENDER, RENDER))

    ctx["boxes_of"] = boxes_of
    share = truth_px[pos_idx] / float(RENDER * RENDER)
    summary = {
        "dataset": dataset_kind(config), "generated": datetime.now(timezone.utc).isoformat(),
        "n_frames": int(len(frames)), "n_positive_frames": int(len(pos_idx)),
        "n_positive_frames_occluded_excluded": int(occluded.sum()),
        "n_valid_contact_frames": int(len(ctx["valid_idx"])),
        "n_positive_videos": len(positive_videos), "n_groups": int(len(set(groups[pos_idx]))),
        "dropped_frames": {v: int(truth[v]["dropped_frames"]) for v in truth if int(truth[v]["dropped_frames"])},
        "truth_share_of_frame": {"median": float(np.median(share)), "mean": float(share.mean())},
        "views": {}, "methods": {}, "paired_vs_baselines": {}, "sanity": {},
    }

    view_cache = {}
    for encoder in encoders:
        grid, fraction = views_by_encoder[encoder]
        key = view_key(grid, fraction)
        if key not in view_cache:
            lookup = pixel_to_cell(grid, fraction)
            areas = cell_areas(lookup, grid)[0].ravel().astype(float)
            view = {"grid": grid, "lookup": lookup, "areas": areas,
                    "truth": gather("cells_" + key).reshape(len(frames), -1).astype(float),
                    "outside": gather("outside_" + key).astype(float),
                    "foreground": gather("foreground_" + key).reshape(len(frames), -1).astype(float)}
            oracle = oracle_iou(view["truth"][pos_idx], areas, view["outside"][pos_idx])
            in_cells = (view["truth"][pos_idx] > 0)
            summary["views"][key] = {
                "grid": grid, "crop_fraction": round(fraction, 4),
                "truth_outside_crop_share": round(float(view["outside"][pos_idx].sum() / truth_px[pos_idx].sum()), 4),
                "oracle_mask_iou": M.grouped_bootstrap_ci(oracle, groups[pos_idx]),
                "chance_pointing": round(float((in_cells * areas).sum(axis=1).mean() / areas.sum()), 4),
            }
            view["oracle"] = oracle

            # Baselines on this view's own grid and crop, thresholds chosen the same way.
            centres = (np.arange(grid) + 0.5) - grid / 2
            centre_map = -np.hypot(centres[:, None], centres[None, :]).ravel()
            rng = np.random.default_rng(0)
            prior = np.zeros(view["truth"].shape)
            for fold in range(n_folds):
                train = pos_idx[folds[pos_idx] != fold]
                prior[folds == fold] = (view["truth"][train] / areas).mean(axis=0)
            fg_share = view["foreground"] / areas
            baseline_maps = {
                "centre": np.tile(centre_map, (len(frames), 1)) + rng.normal(0, 1e-9, view["truth"].shape),
                "foreground": fg_share + rng.normal(0, 1e-9, view["truth"].shape),
                "random": rng.random(view["truth"].shape),
                # Where violations usually are, learned on the training folds only.
                "prior": prior + rng.normal(0, 1e-9, view["truth"].shape),
                "prior_x_foreground": prior * fg_share + rng.normal(0, 1e-9, view["truth"].shape),
            }
            view["baselines"] = {}
            for name, scores in baseline_maps.items():
                result, per_frame = score_method(scores, view, ctx)
                result["severity"] = severity_breakdown(per_frame["absolute_mask_iou"], share)
                summary["methods"][key + "/baseline_" + name] = result
                view["baselines"][name] = per_frame
                print(key + " baseline " + name + " done", flush=True)
            view_cache[key] = view
        view = view_cache[key]

        maps = load_maps(config, encoder, n_folds)
        for h, head in enumerate(HEADS):
            scores = np.stack([maps[k][h] for k in frames]).astype(np.float64)
            result, per_frame = score_method(scores, view, ctx)
            result["severity"] = severity_breakdown(per_frame["absolute_mask_iou"], share)
            result["view"] = key
            name = encoder + "_" + head
            summary["methods"][name] = result
            above = {rule: int((per_frame[rule + "_mask_iou"] > view["oracle"] + 1e-9).sum())
                     for rule in ("absolute", "top_k")}
            summary["sanity"][name + "_frames_above_oracle"] = above
            top = np.sort(scores[pos_idx], axis=1)[:, -2:]
            summary["sanity"][name + "_frames_with_tied_top_cell"] = int((top[:, 0] == top[:, 1]).sum())
            # Paired: probe minus each baseline on the same frames, same group draws.
            summary["paired_vs_baselines"][name] = {
                base: {metric: M.grouped_bootstrap_ci(per_frame[metric] - other[metric], groups[pos_idx])
                       for metric in ("absolute_mask_iou", "top_k_mask_iou", "pointing_game", "spatial_auroc")}
                for base, other in view["baselines"].items()}
            if overlays and head == "mlp":
                write_overlays(config, index, encoder, frames, view, scores, pos_idx,
                               out_dir(config, "overlays"), overlays)
        print(encoder + " done", flush=True)
    return summary


def maps_main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--stage", required=True, choices=["truth", "maps", "score", "cube_alignment"])
    parser.add_argument("--encoder", default=None, help="maps / score: only these encoders, comma-separated")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--calibration", default=None, help="cubes: pixel_geometry.json")
    parser.add_argument("--max-videos", type=int, default=None, help="truth / cube_alignment: first N videos")
    parser.add_argument("--overlays", type=int, default=0, help="score: overlay PNGs per encoder")
    parser.add_argument("--summary-name", default="spatial_summary.json")
    parser.add_argument("--shifts", default="-1,0,1", help="cube_alignment: step offsets to test")
    args = parser.parse_args()

    config = load_config(args.config)
    index = build_index(config)
    if args.stage == "cube_alignment":
        shifts = [int(x) for x in args.shifts.split(",")]
        result = stage_cube_alignment(config, index, args.calibration, args.max_videos or 10, shifts=shifts)
        write_json(out_dir(config, "cube_alignment_" + "_".join(args.shifts.split(",")) + ".json"), result)
        print(json.dumps(result, indent=2))
        return 0
    payload = json.load(open(os.path.join(config["output"]["dir"], "predictions.json")))
    rows = payload["rows"]
    encoders = fitted_encoders(config, rows)
    if args.encoder:
        wanted = args.encoder.split(",")
        unknown = set(wanted) - set(encoders)
        if unknown:
            raise SystemExit("not fitted encoders with a patch grid: " + ", ".join(sorted(unknown)))
        encoders = [e for e in encoders if e in wanted]
    print("dataset " + dataset_kind(config) + ", encoders " + ", ".join(encoders), flush=True)

    if args.stage == "truth":
        result = stage_truth(config, index, rows, args.workers, args.calibration, args.max_videos)
    elif args.stage == "maps":
        result = stage_maps(config, index, rows, encoders)
        write_json(out_dir(config, "maps_check" + ("_" + args.encoder.replace(",", "_") if args.encoder else "") + ".json"), result)
        if result["failed"]:
            print(json.dumps(result, indent=2, default=str))
            return 1
    else:
        result = stage_score(config, index, rows, encoders, args.overlays)
        write_json(out_dir(config, args.summary_name), result)
    print(json.dumps(result, indent=2, default=str))
    return 0


COMMANDS = {"pixel-geometry": pixgeo_main, "ladder": ladder_main, "patch-maps": maps_main}


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        sys.exit("usage: python probes.py {" + ", ".join(COMMANDS) + "} [args]")
    command = sys.argv.pop(1)
    sys.argv[0] = f"{sys.argv[0]} {command}"
    sys.exit(COMMANDS[command]())
