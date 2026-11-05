"""Sections:
  Frozen encoders
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


####################################################################################################
# Frozen encoders
####################################################################################################
# Frozen encoder loading and feature extraction.
#
# V-JEPA 2 consumes 64-frame clips, which creates the central trap of this
# experiment: if the feature for frame t is taken from a window centred on t, the
# "single frame" model has already seen its neighbours, and the frame-versus-video
# comparison measures nothing. ``static_clip_features_batch`` therefore repeats
# frame t to fill the clip: no temporal context by construction, asserted by
# checking every temporal slice is bitwise identical.
#
# It returns the pooled vector and the patch tokens. Tokens are returned for
# scoring but are not meant to be persisted: at 64-frame clips they run to roughly
# 17MB per clip, about 1.7TB over the dataset. Persist the pooled vector, the
# token-max score and the argmax token index instead.

import os
import sys

import numpy as np
from PIL import Image
import torch


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def default_dtype(device=None):
    """bfloat16 on CUDA, float32 elsewhere.

    Halves memory traffic on GPU at no cost to a frozen forward pass.
    MPS and CPU keep float32, where bf16 support is uneven.
    """
    device = device or pick_device()
    return torch.bfloat16 if device == "cuda" else torch.float32


def match_crop_to_size(processor, image_size):
    """Resize and crop to the same size, so a square frame is never centre-cropped.

    DINOv2 interpolates its position embeddings, so a larger input gives finer
    patches over the same scene rather than an error.
    """
    for attribute in ("size", "crop_size"):
        current = getattr(processor, attribute, None)
        if isinstance(current, dict):
            updated = {key: image_size for key in current
                       if key in ("height", "width", "shortest_edge")}
            if updated:
                setattr(processor, attribute, {**current, **updated})
    return processor


def load_encoder(model_id, device=None, dtype=None, pretrained=True, image_size=None, init_seed=0):
    """Load a frozen encoder and its processor. Returns (model, processor, kind)."""
    from transformers import AutoModel

    device = device or pick_device()
    dtype = dtype or default_dtype(device)
    kind = "video" if "vjepa" in model_id.lower() else "image"

    processor = None
    if kind == "video":
        try:
            from transformers import AutoVideoProcessor

            processor = AutoVideoProcessor.from_pretrained(model_id)
        except Exception:
            processor = None
    if processor is None:
        from transformers import AutoImageProcessor

        processor = AutoImageProcessor.from_pretrained(model_id)

    if pretrained:
        model = AutoModel.from_pretrained(model_id, torch_dtype=dtype).to(device)
    else:
        # Same architecture, untrained weights. The control that separates
        # "the pretraining encodes this" from "any high dimensional nonlinear
        # feature map encodes this".
        from transformers import AutoConfig

        config = AutoConfig.from_pretrained(model_id)
        torch.manual_seed(init_seed)  # initialised on CPU, so device-independent
        model = AutoModel.from_config(config).to(device=device, dtype=dtype)

    if image_size is not None and processor is not None:
        match_crop_to_size(processor, image_size)

    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, processor, kind


def _to_video_tensor(processor, frames):
    """Preprocess a list of PIL frames into (1, T, C, H, W)."""
    try:
        batch = processor(videos=[frames], return_tensors="pt")
    except TypeError:
        batch = processor(images=frames, return_tensors="pt")
    for key in ("pixel_values_videos", "pixel_values"):
        if key in batch:
            tensor = batch[key]
            break
    else:
        raise RuntimeError("processor returned no pixel values: " + str(list(batch.keys())))

    if tensor.dim() == 4:  # (T, C, H, W) from an image processor
        tensor = tensor.unsqueeze(0)
    return tensor


def preprocess_frame(processor, frame):
    """One frame to a (C, H, W) tensor, preprocessed exactly once."""
    tensor = _to_video_tensor(processor, [frame])
    return tensor[0, 0]


def build_static_clip(processor, frame, frames_per_clip):
    """Frame repeated to fill a clip, as (1, T, C, H, W).

    Preprocess once and expand, so temporal slices are identical by construction.
    """
    single = preprocess_frame(processor, frame)
    return single.unsqueeze(0).unsqueeze(0).expand(1, frames_per_clip, *single.shape).contiguous()


def build_static_clip_batch(processor, frames, frames_per_clip):
    """A batch of static clips, as (B, T, C, H, W), one clip per frame."""
    singles = torch.stack([preprocess_frame(processor, frame) for frame in frames])
    return singles.unsqueeze(1).expand(len(frames), frames_per_clip, *singles.shape[1:]).contiguous()


def assert_no_temporal_context(clip):
    """Every temporal slice identical. Fails loudly rather than warning."""
    if clip.dim() != 5:
        raise RuntimeError("expected (B, T, C, H, W), got " + str(tuple(clip.shape)))
    reference = clip[:, 0:1]
    if not torch.equal(clip, reference.expand_as(clip)):
        differing = int((clip != reference.expand_as(clip)).any(dim=(0, 2, 3, 4)).sum())
        raise RuntimeError(
            "static clip is not static: " + str(differing) + " of "
            + str(clip.shape[1]) + " temporal slices differ from the first"
        )
    return True


@torch.no_grad()
def encode_clip_batch(model, clips, device=None):
    """Run a batch of clips. Returns (pooled, tokens) as numpy, batch-first.

    pooled is (B, D); tokens is (B, N, D). Float32 on the way out regardless of
    the compute dtype, so downstream heads see stable numbers.
    """
    device = device or next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    clips = clips.to(device=device, dtype=dtype)

    try:
        outputs = model(pixel_values_videos=clips)
    except TypeError:
        batch, frames = clips.shape[0], clips.shape[1]
        flat = clips.reshape(batch * frames, *clips.shape[2:])
        outputs = model(pixel_values=flat)

    tokens = getattr(outputs, "last_hidden_state", None)
    if tokens is None:
        tokens = outputs[0]
    tokens = tokens.float().cpu()
    if tokens.dim() == 2:
        tokens = tokens.unsqueeze(0)
    pooled = tokens.mean(dim=1)
    return pooled.numpy(), tokens.numpy()


def static_clip_features_batch(model, processor, frames, frames_per_clip, assert_static=True):
    """Batched static-clip features. Returns (pooled (B, D), tokens (B, N, D))."""
    clips = build_static_clip_batch(processor, frames, frames_per_clip)
    if assert_static:
        assert_no_temporal_context(clips)
    return encode_clip_batch(model, clips)


@torch.no_grad()
def image_features_batch(model, processor, frames, device=None):
    """Batched image-encoder features, for DINOv2 and anything else patch-based."""
    device = device or next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    batch = processor(images=list(frames), return_tensors="pt")
    pixel_values = batch["pixel_values"].to(device=device, dtype=dtype)
    outputs = model(pixel_values=pixel_values)
    tokens = getattr(outputs, "last_hidden_state", outputs[0]).float().cpu()
    pooled = tokens.mean(dim=1)
    patch_tokens = tokens[:, 1:] if tokens.shape[1] > 1 else tokens
    return pooled.numpy(), patch_tokens.numpy()


VIDEOSAUR_MEAN = (0.485, 0.456, 0.406)
VIDEOSAUR_STD = (0.229, 0.224, 0.225)

# MOVi-C checkpoint from the HF repo andriizadaianchuk/videosaur-movi-c; cfg is relative
# to a clone of github.com/martius-lab/videosaur at 7a9f85d9388fdeb44eb729ce7ada31569a2e77a2.
VIDEOSAUR_PINS = {
    "videosaur": dict(
        ckpt="videosaur-movi-c.ckpt", hf_repo="andriizadaianchuk/videosaur-movi-c",
        cfg=os.path.join("configs", "videosaur", "movi_c.yml"),
        sha256="4c425757726fe7c9821a5fad5a6666c7530a451470a5e05a1ea67b5633acf690",
        K=11, D=128, input=224, grid=28),
}


def sha256_file(path):
    import hashlib

    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_videosaur(pin_name, repo_root, checkpoint_path, device=None):
    """Load a pinned VideoSAUR checkpoint. Returns (model, pin).

    repo_root is the VideoSAUR clone. Object-centric rather than patch-based: the
    frame is represented by K slots, each meant to bind to one object. That is the
    closest thing available to a representation in which "are these two objects
    overlapping" is a question about two named things rather than about a patch grid.
    """
    pin = VIDEOSAUR_PINS[pin_name]
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from videosaur import configuration, models

    got = sha256_file(checkpoint_path)
    if got != pin["sha256"]:
        raise RuntimeError("checkpoint " + checkpoint_path + " has sha256 " + got + ", expected " + pin["sha256"])
    config = configuration.load_config(os.path.join(repo_root, pin["cfg"]), [])
    model = models.build(config.model, config.optimizer)
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = state["state_dict"] if isinstance(state, dict) and "state_dict" in state else state
    model.load_state_dict(state, strict=True)
    if int(config.globals.NUM_SLOTS) != pin["K"] or int(config.globals.SLOT_DIM) != pin["D"]:
        raise RuntimeError("VideoSAUR config does not match the pinned slot shape")

    model.eval().to(device or pick_device())
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, pin


def build_videosaur_clip(frame, input_px, n_frames):
    """One frame repeated into a clip, resized and normalised as the pin expects.

    Slot attention is recurrent over the clip, so feeding a real window would
    give this encoder temporal context the others do not get. Repeating one
    frame keeps the frame-level comparison matched, and because the input is
    static the slots settle in far fewer steps than a real clip needs.
    """
    resized = frame.resize((input_px, input_px), Image.BICUBIC)
    array = np.asarray(resized, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1)
    mean = torch.tensor(VIDEOSAUR_MEAN).view(3, 1, 1)
    std = torch.tensor(VIDEOSAUR_STD).view(3, 1, 1)
    tensor = (tensor - mean) / std
    clip = tensor.unsqueeze(0).expand(n_frames, *tensor.shape).contiguous()
    return clip.unsqueeze(0)


@torch.no_grad()
def videosaur_features(model, frame, input_px, n_frames=8, device=None):
    """Slots for one frame. Returns (pooled (D,), slots (K, D))."""
    device = device or next(model.parameters()).device
    clip = build_videosaur_clip(frame, input_px, n_frames).to(device)
    out = model({"video": clip})
    slots = out["processor"]["state"][0].float().cpu().numpy()
    # The clip is static, so the final step is the settled representation.
    final = slots[-1]
    return final.mean(axis=0), final


# ---------------------------------------------------------------------------
# Probe encoders (VideoMAE V2, ResNet-18, V-JEPA 2.1), selected by an explicit `kind`.
#
# Every encoder here gets the same preprocessing: the frame is resized straight to
# image_size x image_size (no centre crop, the cloth frames are square so nothing is
# distorted) and normalised with the ImageNet statistics all three were trained with.
# Doing it here rather than through each checkpoint's own processor keeps the no-crop
# guarantee in one testable function (preprocess_probe_frames) instead of relying on
# three processors' crop semantics, one of which (ResNet's crop_pct) crops by default.
# ---------------------------------------------------------------------------

PROBE_KINDS = ("videomae_v2", "cnn", "vjepa2_1")

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# The V-JEPA 2.1 ViT-L entry of the official torch.hub (src/hub/backbones.py,
# vjepa2_1_vit_large_384) at facebookresearch/vjepa2 204698b. Distilled from the 2B
# ViT-G teacher, as the file name says.
VJEPA2_1_CHECKPOINTS = {
    "vjepa2_1_vit_large_384": {
        "url": "https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitl_dist_vitG_384.pt",
        "arch": "vit_large",
        "checkpoint_key": "ema_encoder",
    },
}

_RESAMPLE = {"bilinear": Image.BILINEAR, "bicubic": Image.BICUBIC}


def preprocess_probe_frames(frames, image_size, resample="bicubic"):
    """PIL frames to (B, 3, S, S): resize to S x S, scale to [0, 1], ImageNet-normalise.

    Resize only, never a crop, so every pixel of a square frame reaches the encoder.
    """
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    out = []
    for frame in frames:
        resized = frame.convert("RGB").resize((image_size, image_size), _RESAMPLE[resample])
        array = np.asarray(resized, dtype=np.float32) / 255.0
        out.append((torch.from_numpy(array).permute(2, 0, 1) - mean) / std)
    return torch.stack(out)


def static_clips_from_images(images, n_frames):
    """(B, C, H, W) to (B, T, C, H, W), each image repeated T times, asserted static."""
    clips = images.unsqueeze(1).expand(images.shape[0], n_frames, *images.shape[1:]).contiguous()
    assert_no_temporal_context(clips)
    return clips


class ProbeEncoder:
    """One frozen encoder behind a uniform per-frame interface.

    features_batch(frames) returns (pooled (B, D), tokens (B, N, D)) as float32 numpy,
    where tokens is one spatial grid of N = grid[0] * grid[1] tokens in row-major order.
    Video encoders have already averaged their identical temporal positions away, so a
    caller treats every encoder the same.
    """

    kind = None
    temporal_spread = None  # per batch, mean relative std across temporal positions

    def __init__(self, spec, device=None, dtype=None):
        self.spec = spec
        self.device = device or pick_device()
        self.dtype = dtype or default_dtype(self.device)
        self.image_size = int(spec["image_size"])
        self.resample = spec.get("resample", "bicubic")
        self.temporal_spreads = []

    def preprocess(self, frames):
        return preprocess_probe_frames(frames, self.image_size, self.resample)

    def describe(self):
        return {"kind": self.kind, "model_id": self.spec["model_id"], "image_size": self.image_size,
                "grid": list(self.grid), "resample": self.resample}

    def _collapse(self, tokens, n_temporal):
        """(B, T'*N, D) to (B, N, D) by averaging the T' copies of each spatial index."""
        batch, total, dim = tokens.shape
        grouped = tokens.reshape(batch, n_temporal, total // n_temporal, dim)
        scale = grouped.abs().mean() + 1e-8
        self.temporal_spreads.append(float(grouped.std(dim=1).mean() / scale))
        return grouped.mean(dim=1)

    def _freeze(self, model):
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        return model


class VideoMAEv2Probe(ProbeEncoder):
    """VideoMAE V2 encoder (OpenGVLab remote code), on a static clip.

    The released forward pools (fc_norm of the token mean), so tokens are taken by
    running the same modules without the pooling: patch_embed, the fixed sinusoidal
    position table, the 24 blocks, then fc_norm applied per token. fc_norm is the
    checkpoint's only final norm. The position table is fixed for 16 frames at 224,
    so neither may change: 8 temporal x 14 x 14 = 196 spatial tokens.
    """

    kind = "videomae_v2"

    def __init__(self, spec, device=None, dtype=None):
        super().__init__(spec, device, dtype)
        from transformers import AutoConfig, AutoModel

        revision = spec.get("revision")
        config = AutoConfig.from_pretrained(spec["model_id"], trust_remote_code=True, revision=revision)
        model_config = config.model_config
        self.n_frames = int(spec.get("frames_per_clip", model_config["num_frames"]))
        if self.n_frames != model_config["num_frames"] or self.image_size != model_config["img_size"]:
            raise ValueError("VideoMAE V2's position table is fixed at "
                             + str(model_config["num_frames"]) + " frames x " + str(model_config["img_size"])
                             + " px; got " + str(self.n_frames) + " x " + str(self.image_size))
        self.tubelet = int(model_config["tubelet_size"])
        side = self.image_size // int(model_config["patch_size"])
        self.grid = (side, side)
        model, info = AutoModel.from_pretrained(spec["model_id"], config=config, trust_remote_code=True,
                                                revision=revision, torch_dtype=self.dtype,
                                                output_loading_info=True)
        # Every checkpoint tensor must land in the model and vice versa.
        self.loading_info = {k: sorted(map(str, v)) for k, v in info.items() if k != "error_msgs"}
        problems = {k: v for k, v in self.loading_info.items() if v}
        if problems:
            raise RuntimeError("VideoMAE V2 load is incomplete: " + str(problems)[:500])
        self.model = self._freeze(model.to(self.device))

    @torch.no_grad()
    def forward_tokens(self, clips):
        """clips (B, T, C, H, W) to all tokens (B, T'*N, D) after fc_norm, plus the
        released pooled feature, for the wiring check."""
        vit = self.model.model
        x = clips.permute(0, 2, 1, 3, 4).to(device=self.device, dtype=self.dtype)  # B, C, T, H, W
        h = vit.patch_embed(x)
        h = h + vit.pos_embed.type_as(h).to(h.device)
        for block in vit.blocks:
            h = block(h)
        released = vit.fc_norm(h.mean(1))
        return vit.fc_norm(h), released

    @torch.no_grad()
    def features_batch(self, frames):
        clips = static_clips_from_images(self.preprocess(frames), self.n_frames)
        tokens, _ = self.forward_tokens(clips)
        tokens = self._collapse(tokens.float(), self.n_frames // self.tubelet)
        return tokens.mean(dim=1).cpu().numpy(), tokens.cpu().numpy()


class ResNetProbe(ProbeEncoder):
    """ImageNet ResNet (HF transformers ResNetModel). Not a token model.

    Tokens are the final conv stage's feature map, one 512-d vector per cell (7 x 7 at
    224, 16 x 16 at 512), row-major. Pooled is their mean, which equals the network's
    own global average pool (pooler_output) fed to the ImageNet classifier.
    """

    kind = "cnn"

    def __init__(self, spec, device=None, dtype=None):
        # Float32 always: ResNet-18 is 11M parameters, so bf16 saves nothing, and the
        # pooler-equivalence check below wants full precision.
        super().__init__(spec, device, torch.float32)
        from transformers import AutoModel

        model = AutoModel.from_pretrained(spec["model_id"], revision=spec.get("revision"),
                                          torch_dtype=self.dtype)
        self.model = self._freeze(model.to(self.device))
        stride = 32
        if self.image_size % stride:
            raise ValueError("ResNet image_size must be a multiple of 32, got " + str(self.image_size))
        self.grid = (self.image_size // stride, self.image_size // stride)

    @torch.no_grad()
    def features_batch(self, frames):
        pixels = self.preprocess(frames).to(device=self.device, dtype=self.dtype)
        out = self.model(pixel_values=pixels)
        fmap = out.last_hidden_state.float()  # B, C, h, w
        if tuple(fmap.shape[-2:]) != self.grid:
            raise RuntimeError("feature map " + str(tuple(fmap.shape)) + " is not the expected grid " + str(self.grid))
        tokens = fmap.flatten(2).transpose(1, 2)  # B, h*w, C
        pooled = tokens.mean(dim=1)
        reference = out.pooler_output.float().flatten(1)
        if not torch.allclose(pooled, reference, rtol=1e-3, atol=1e-3):
            raise RuntimeError("token mean does not reproduce the ResNet pooler output")
        return pooled.cpu().numpy(), tokens.cpu().numpy()


def build_vjepa2_1_encoder(name="vjepa2_1_vit_large_384", checkpoint_path=None):
    """The V-JEPA 2.1 encoder exactly as the official hub entry builds it, weights loaded
    strictly from the official checkpoint's EMA encoder."""
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from third_party.vjepa2_1 import vision_transformer as vit

    entry = VJEPA2_1_CHECKPOINTS[name]
    # The kwargs of src/hub/backbones.py _make_vjepa2_1_model plus the vit_large entry.
    encoder = vit.__dict__[entry["arch"]](
        patch_size=16, img_size=(384, 384), num_frames=64, tubelet_size=2, use_sdpa=True,
        use_SiLU=False, wide_SiLU=True, uniform_power=False, use_rope=True,
        img_temporal_dim_size=1, interpolate_rope=True,
    )
    if checkpoint_path is not None:
        try:  # mmap reads only the ema_encoder tensors of a 5GB file
            state = torch.load(checkpoint_path, map_location="cpu", mmap=True, weights_only=False)
        except (RuntimeError, TypeError):  # older torch has no mmap
            state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        weights = {k.replace("module.", "").replace("backbone.", ""): v
                   for k, v in state[entry["checkpoint_key"]].items()}
        encoder.load_state_dict(weights, strict=True)
    return encoder


class VJEPA21Probe(ProbeEncoder):
    """V-JEPA 2.1 ViT-L, official Meta weights through the vendored encoder code.

    input_mode "static_clip": the frame repeated to frames_per_clip, with the same
    resolution, normalisation and clip length as the V-JEPA 2 row (the resize differs
    slightly: PIL bilinear here, the HF fast video processor there), so the two rows
    differ in training recipe rather than in protocol.
    input_mode "image": one frame as a T = 1 input, which the 2.1 encoder routes
    through its own image patch embedding and image modality embedding; it was trained
    jointly on images this way, so this is the model's native single-frame path.

    RoPE positions are interpolated to a 16 x 16 grid (pretrained_grid_size = 256/16)
    whatever the input, so image_size 256 gives exactly the grid the rotary positions
    were defined on, and the same 16 x 16 tokens as the V-JEPA 2 row.
    """

    kind = "vjepa2_1"

    def __init__(self, spec, device=None, dtype=None):
        super().__init__(spec, device, dtype)
        encoder = build_vjepa2_1_encoder(spec.get("checkpoint_name", "vjepa2_1_vit_large_384"),
                                         spec["checkpoint_path"])
        # Float32 weights under bf16 autocast, as the official evaluation code runs it: the
        # vendored rotary embedding computes q and k in float32, so bf16 weights leave v in
        # a different dtype and scaled_dot_product_attention refuses the mix.
        self.model = self._freeze(encoder.to(device=self.device, dtype=torch.float32))
        self.input_mode = spec.get("input_mode", "static_clip")
        if self.input_mode not in ("static_clip", "image"):
            raise ValueError("input_mode must be static_clip or image, got " + self.input_mode)
        self.n_frames = int(spec.get("frames_per_clip", 64)) if self.input_mode == "static_clip" else 1
        self.tubelet = 2
        side = self.image_size // 16
        self.grid = (side, side)

    def describe(self):
        return {**super().describe(), "input_mode": self.input_mode, "frames_per_clip": self.n_frames}

    @torch.no_grad()
    def features_batch(self, frames):
        images = self.preprocess(frames)
        if self.input_mode == "image":
            x = images.unsqueeze(2)  # B, C, 1, H, W: the encoder's image path
            n_temporal = 1
        else:
            clips = static_clips_from_images(images, self.n_frames)  # B, T, C, H, W
            x = clips.permute(0, 2, 1, 3, 4)
            n_temporal = self.n_frames // self.tubelet
        with torch.autocast(device_type="cuda", dtype=self.dtype,
                            enabled=self.device == "cuda" and self.dtype != torch.float32):
            tokens = self.model(x.to(device=self.device, dtype=torch.float32)).float()
        expected = n_temporal * self.grid[0] * self.grid[1]
        if tokens.shape[1] != expected:
            raise RuntimeError("V-JEPA 2.1 returned " + str(tokens.shape[1]) + " tokens, expected " + str(expected))
        if n_temporal > 1:
            tokens = self._collapse(tokens, n_temporal)
        return tokens.mean(dim=1).cpu().numpy(), tokens.cpu().numpy()


def load_probe_encoder(spec, device=None, dtype=None):
    """Build a ProbeEncoder from a config spec whose `kind` is one of PROBE_KINDS."""
    kind = spec.get("kind")
    if kind == "videomae_v2":
        return VideoMAEv2Probe(spec, device, dtype)
    if kind == "cnn":
        return ResNetProbe(spec, device, dtype)
    if kind == "vjepa2_1":
        return VJEPA21Probe(spec, device, dtype)
    raise ValueError("not a probe encoder kind: " + repr(kind) + " (expected one of " + str(PROBE_KINDS) + ")")
