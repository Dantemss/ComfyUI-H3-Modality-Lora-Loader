"""H3 Modality LoRA Loader.

Applies multiple MiniMax H3 LoRAs (including LoKr files) as masked additive
deltas with per-row LoRA strength plus global audio/video/text strengths.

Each supported Linear target gets a forward wrapper that adds the batched
LoRA delta: attention/MLP projections (``qkv_proj``/``out_proj``/``fc1``/
``fc2``) are scaled per packed-sequence row by a modality mask, block and
final-layer ``adaln_proj.linear`` targets by a mask over the unique-
timestep rows of their ``t_emb`` input, token-refiner targets by the
scalar text strength, and the modality-dedicated projections (``video_patch_proj``/
``audio_patch_proj``/``video_out``/``audio_out``/``condition_proj``) by
their single global strength.  A single top-level ``diffusion_model.forward``
wrapper publishes the row mask and the timestep mask by re-deriving the same
packed-sequence layout and unique timesteps the model embeds, and shares them
with the Linear wrappers through a per-node ``MaskContext`` that keeps each
mask on the device it is applied on.  Strengths that are equal across every
modality a mask would separate are constant for that target, so they fold into
the scalar scale and skip publishing a mask for it.  Chained loaders compose
additively because every wrapper wraps the previous object patch of the patcher
chain instead of overwriting it, and an untouched target is wrapped around the
class ``forward`` so a previous run's still-applied wrapper can never end up
nested inside the new one.
"""

import json
import logging

import torch
import folder_paths
import comfy.utils
from comfy.patcher_extension import CallbacksMP

try:
    from comfy.model_prefetch import pause_malloc_graph as _pause_malloc_graph
except ImportError:  # a ComfyUI without the model compiler
    import contextlib
    _pause_malloc_graph = contextlib.nullcontext
from comfy.ldm.minimax.model import (
    AUDIO_COND_TIMESTEP,
    PackedLayout,
    VISUAL_COND_TIMESTEP,
    time_shift_sigma,
)


# mod_segments adaln_row tag -> global strength slot order
_TAG_VIDEO, _TAG_TEXT, _TAG_AUDIO = 0, 1, 2

# packed-sequence segment kind -> global strength slot order
_SEG_TAG = {
    "cond": _TAG_VIDEO,
    "ref_img": _TAG_VIDEO,
    "video": _TAG_VIDEO,
    "text": _TAG_TEXT,
    "cond_audio": _TAG_AUDIO,
    "ref_audio": _TAG_AUDIO,
    "audio": _TAG_AUDIO,
}

_LORA_DOWN_SUFFIX = ".lora_down.weight"
_PEFT_DOWN_SUFFIX = ".lora_A.weight"
_LORA_UP_SUFFIX = ".lora_up.weight"
_PEFT_UP_SUFFIX = ".lora_B.weight"
_LOKR_W1_SUFFIX = ".lokr_w1"
_LOKR_W2_SUFFIX = ".lokr_w2"
_ALPHA_SUFFIX = ".alpha"

_SUPPORTED_LINEAR_NAMES = {"qkv_proj", "out_proj", "fc1", "fc2", "linear",
                           "video_patch_proj", "audio_patch_proj", "video_out",
                           "audio_out", "condition_proj"}

# LoRA target kinds
_KIND_ROWS = "rows"
_KIND_T_EMB = "t_emb"
_KIND_REFINER = "refiner"
_KIND_VIDEO_UNIFORM = "video_uniform"
_KIND_AUDIO_UNIFORM = "audio_uniform"
_KIND_TEXT_UNIFORM = "text_uniform"
# target whose global strengths are all equal, so the mask is a constant that
# folds into the delta and no mask is published for it
_KIND_UNIFORM = "uniform"

# kinds that scale per row of their input and therefore need a published mask
_MASKED_KINDS = (_KIND_ROWS, _KIND_T_EMB)


def _pristine_forward(module):
    """Return ``module``'s class ``forward`` bound to the instance.

    ``ModelPatcher.patch_model`` writes object patches straight onto the shared
    model modules and a replaced clone is detached with ``unpatch_all=False``,
    so between two runs a module attribute still holds the previous run's
    wrapper.  Reading ``module.forward`` would then nest the new LoRA inside
    that stale wrapper, which would keep another full set of LoRA factors alive
    on the device for every strength edit and keep applying the old strengths
    through the stale wrapper's own ``MaskContext``.  Binding the class
    implementation keeps a wrapper chain exactly as deep as the loaders in the
    current patcher chain.
    """
    return type(module).forward.__get__(module)


def _mask_runtime(cached, mask, x):
    """Return ``(mask, key, device_mask)``, reusing ``cached`` when applicable.

    ``Tensor.to`` is a no-op that returns the same tensor when device and dtype
    already match, so the lookup stays cheap while a real device or dtype change
    costs exactly one copy.  The entry is keyed on the identity of the published
    mask tensor as well, which is what drops a cache entry once the mask is
    refilled, and the device and dtype come from ``x`` -- the tensor the delta is
    added to -- so the mask can never be prepared for a device the add is not
    happening on.
    """
    key = (x.device.type, x.device.index, x.dtype)
    if cached is not None and cached[0] is mask and cached[1] == key:
        return cached
    # The mask copy outlives the block it is made in, so keep it out of the
    # model compiler's per-block allocation plan.
    with _pause_malloc_graph():
        device_mask = mask.to(device=x.device, dtype=x.dtype)
    return (mask, key, device_mask)


class MaskContext:
    """Per-node holder for the LoRA scaling masks.

    Written by the top-level ``diffusion_model.forward`` wrapper and read by
    the Linear-forward wrappers.  ``mask`` is a 1-D float tensor with one
    entry per packed-sequence row (attention/MLP targets) and
    ``timestep_mask`` is a 1-D float tensor with one entry per unique
    timestep row of the ``t_emb`` input consumed by the block and final-layer
    adaln, in the sorted order the model embeds them; each entry holds the
    global strength of the modality family that row modulates.  Both stay
    ``None`` until the first wrapped forward runs, and stay unset for targets
    whose strengths folded into the delta.

    ``rows`` and ``timestep`` hand the Linear wrappers the mask matched to the
    tensor they are scaling and keep the one device-resident copy those
    wrappers share, so the copy to the compute device happens once per device
    or dtype change instead of once per masked Linear per step.
    """

    def __init__(self):
        self.mask = None
        self.timestep_mask = None
        self._rows = None
        self._timestep = None

    def rows(self, x):
        if self.mask is None:
            return None
        self._rows = _mask_runtime(self._rows, self.mask, x)
        return self._rows[2]

    def timestep(self, x):
        if self.timestep_mask is None:
            return None
        self._timestep = _mask_runtime(self._timestep, self.timestep_mask, x)
        return self._timestep[2]


def _parse_stack_data(stack_data):
    """Parse the ``stack_data`` JSON into enabled LoRA slot specs."""
    if not stack_data:
        return []
    try:
        raw = json.loads(stack_data)
    except (json.JSONDecodeError, TypeError, ValueError) as e:
        logging.warning("H3 Modality LoRA Loader: failed to parse stack_data JSON: %s", e)
        return []
    if not isinstance(raw, list):
        logging.warning("H3 Modality LoRA Loader: stack_data JSON is not a list, ignoring.")
        return []
    slots = []
    for entry in raw:
        if not isinstance(entry, dict):
            continue
        if not entry.get("on", False):
            continue
        lora = entry.get("lora")
        if not lora or lora == "None":
            continue
        try:
            strength = float(entry.get("str", 1.0))
        except (TypeError, ValueError):
            strength = 1.0
        slots.append({"lora": lora, "str": strength})
    return slots


def _lora_module_paths(sd):
    """Group LoRA and LoKr tensors by their target Linear module path.

    Accepts the ``lora_down``/``lora_up`` and ``lora_A``/``lora_B`` key
    conventions plus LoKr files (``lokr_w1``/``lokr_w2``).  Returns a dict
    mapping module path (e.g.
    ``diffusion_model.blocks.0.attn.qkv_proj``) to a tagged spec:

    - LoRA: ``("lora", down, up, alpha)`` where ``down`` has shape
      ``[rank, in]`` and ``up`` has shape ``[out, rank]``.
    - LoKr: ``("lokr", w1, w2)`` where ``w1`` has shape ``[r, r]`` and
      ``w2`` has shape ``[out/r, in/r]``; the true delta is
      ``kron(w1, w2)`` and the stored ``alpha`` is ignored (it is
      uninitialized memory in LoKr files).
    """
    grouped = {}
    for key, value in sd.items():
        if key.endswith(_LORA_DOWN_SUFFIX):
            path = key[: -len(_LORA_DOWN_SUFFIX)]
            grouped.setdefault(path, {})["down"] = value
        elif key.endswith(_PEFT_DOWN_SUFFIX):
            path = key[: -len(_PEFT_DOWN_SUFFIX)]
            grouped.setdefault(path, {})["down"] = value
        elif key.endswith(_LORA_UP_SUFFIX):
            path = key[: -len(_LORA_UP_SUFFIX)]
            grouped.setdefault(path, {})["up"] = value
        elif key.endswith(_PEFT_UP_SUFFIX):
            path = key[: -len(_PEFT_UP_SUFFIX)]
            grouped.setdefault(path, {})["up"] = value
        elif key.endswith(_LOKR_W1_SUFFIX):
            path = key[: -len(_LOKR_W1_SUFFIX)]
            grouped.setdefault(path, {})["lokr_w1"] = value
        elif key.endswith(_LOKR_W2_SUFFIX):
            path = key[: -len(_LOKR_W2_SUFFIX)]
            grouped.setdefault(path, {})["lokr_w2"] = value
        elif key.endswith(_ALPHA_SUFFIX):
            path = key[: -len(_ALPHA_SUFFIX)]
            grouped.setdefault(path, {})["alpha"] = value
    specs = {}
    for path, parts in grouped.items():
        if "lokr_w1" in parts and "lokr_w2" in parts:
            w1 = parts["lokr_w1"]
            w2 = parts["lokr_w2"]
            if not torch.is_tensor(w1) or not torch.is_tensor(w2):
                continue
            if w1.ndim != 2 or w2.ndim != 2:
                continue
            specs[path] = ("lokr", w1, w2)
            continue
        if "down" not in parts or "up" not in parts:
            continue
        down = parts["down"]
        up = parts["up"]
        if not torch.is_tensor(down) or not torch.is_tensor(up):
            continue
        if down.ndim != 2 or up.ndim != 2:
            continue
        alpha = parts.get("alpha")
        if torch.is_tensor(alpha):
            alpha = float(alpha.detach().flatten()[0].item())
        elif alpha is not None:
            alpha = float(alpha)
        else:
            alpha = float(down.shape[0])
        specs[path] = ("lora", down, up, alpha)
    return specs


def _lokr_delta(x, w2, w1):
    """Apply the compact LoKr delta ``x @ kron(w1, w2).T`` without
    materializing the full ``[out, in]`` Kronecker matrix.

    ``w1`` has shape ``[r, r]`` and ``w2`` has shape ``[out/r, in/r]``; the
    result has shape ``[n, out]`` where ``out = r * out/r`` and
    ``in = r * in/r``.  The Kronecker order matches the official LoKr loader
    (``torch.kron(w1, w2)``), so the spatial pattern of the delta is identical.
    """
    r = w1.shape[0]
    out_r, in_r = w2.shape
    n = x.shape[0]
    xr = x.reshape(n, r, in_r)
    m1 = torch.einsum("njl,ij->nil", xr, w1)
    res = torch.einsum("nil,kl->nik", m1, w2)
    return res.reshape(n, r * out_r)


def _build_rows_mask(layout, video, text, audio):
    """Build the per-position modality mask from the packed-sequence layout.

    ``layout.segments`` is a list of ``(start, end, kind)`` tuples covering
    ``[0, seq_len)``.  Every segment's rows take the global strength of the
    modality mapped from its kind.
    """
    strengths = (video, text, audio)
    mask = torch.zeros(layout.seq_len, dtype=torch.float32)
    for start, end, kind in layout.segments:
        mask[start:end] = strengths[_SEG_TAG[kind]]
    return mask


def _build_timestep_mask(dit, timestep, layout, video, audio, transformer_options=None, payload=None):
    """Build the mask over the unique-timestep rows of the block and final adaln.

    The block and final ``adaln_proj.linear`` consume one row per unique timestep, in
    the sorted order the model embeds them (row i <-> ``unique_t[i]``).  Each
    row modulates exactly one modality family: the video target rows at
    ``t_v``, the audio target rows at ``t_a``, the visual condition rows at
    ``max(t_v, vis_aug)`` and the audio condition rows at ``max(t_a,
    aud_aug)``, so each row is scaled by that family's global strength.
    """
    if timestep is None:
        return None
    transformer_options = transformer_options or {}
    payload = payload or {}
    shift_v = float(transformer_options.get("minimax_h3_sigma_shift_video", dit.sigma_shift_video))
    shift_a = float(transformer_options.get("minimax_h3_sigma_shift_audio", dit.sigma_shift_audio))
    sigma_v = max(float(timestep.flatten()[0]) / 1000.0, 1e-6)
    t_v = 1.0 - sigma_v
    t_a = 1.0 - time_shift_sigma(sigma_v, shift_v, shift_a)
    vis_aug = float(payload.get("visual_cond_noise_aug", VISUAL_COND_TIMESTEP))
    aud_aug = float(payload.get("audio_cond_noise_aug", AUDIO_COND_TIMESTEP))
    has_vis_cond = layout is not None and any(k in ("cond", "ref_img") for _, _, k in layout.segments)
    has_aud_cond = layout is not None and any(k in ("cond_audio", "ref_audio") for _, _, k in layout.segments)
    per_value = [(t_v, video), (t_a, audio)]
    if has_vis_cond:
        per_value.append((max(t_v, vis_aug), video))
    if has_aud_cond:
        per_value.append((max(t_a, aud_aug), audio))
    rows = dict(per_value)
    return torch.tensor([rows[v] for v in sorted(rows)], dtype=torch.float32)


def _make_forward_wrapper(prev_forward, mask_context, dit, video, text, audio,
                          need_rows=True, need_timestep=True):
    """Wrap ``diffusion_model.forward`` to publish the LoRA scaling masks.

    Re-derives the packed-sequence layout exactly the way the model does, so
    the row mask and the final-layer timestep mask always match the tensors
    the wrapped Linear targets consume.  Masks with no remaining target are
    never built, the row mask is only rebuilt when the layout it was built
    from is no longer the one being embedded, and the timestep mask is
    rebuilt every step because which unique timesteps it holds depends on the
    step's sigma.
    """
    layout_used = []

    def wrapper(x, timestep, context, transformer_options={}, minimax_payload=None, **kwargs):
        payload = minimax_payload or {}
        if need_rows or need_timestep:
            video_x, audio_x = x[0], x[1]
            # round t/h/w up the way the model's patch padding does, so the layout
            # signature matches the one the model embeds
            pt, ph, pw = dit.patch_size
            dims = tuple(int(d + (p - d % p) % p) for d, p in zip(video_x.shape[2:5], (pt, ph, pw)))
            signature = (context.shape[1], *dims, audio_x.shape[-1])
            layout = payload.get("layout")
            if layout is None or layout.signature != signature:
                layout = PackedLayout(*signature, keyframes=payload.get("keyframes"), refs=payload.get("refs"))
            if need_rows and (not layout_used or layout_used[0] is not layout):
                mask_context.mask = _build_rows_mask(layout, video, text, audio)
                layout_used[:] = [layout]
            if need_timestep:
                mask_context.timestep_mask = _build_timestep_mask(dit, timestep, layout, video, audio, transformer_options, payload)
        return prev_forward(x, timestep, context, transformer_options=transformer_options,
                            minimax_payload=minimax_payload, **kwargs)
    return wrapper


def _make_linear_wrapper(prev_forward, mask_context, a_cat, b_cat, lokr_specs, kind, scale):
    """Wrap a supported Linear forward to add the scaled LoRA and LoKr deltas.

    ``a_cat`` has shape ``[sum(rank), in]`` (down matrices scaled by
    ``alpha/rank * row_strength``) and ``b_cat`` has shape ``[out, sum(rank)]``;
    either may be ``None`` when the target has no LoRA specs.  ``lokr_specs``
    is a list of ``(w1, w2)`` pairs (``w1`` pre-scaled by the slot strength)
    or ``None``/empty when the target has no LoKr specs.

    The LoRA delta is accumulated with ``addmm_`` on the ``[rows, sum(rank)]``
    bottleneck; the LoKr delta is accumulated with the compact Kronecker
    einsum from :func:`_lokr_delta`.  Both honor the same kind/mask/scale
    contract:

    - ``_KIND_ROWS`` scales per packed-sequence row by ``mask_context.mask``.
    - ``_KIND_T_EMB`` scales per unique-timestep row of the ``t_emb`` input
      (block and final-layer adaln) by ``mask_context.timestep_mask``.
    - every other kind scales the whole delta by the single global ``scale``
      of the modality whose rows the Linear consumes.

    ``prev_forward`` is always a ``comfy.ops.Linear`` forward or another one of
    these wrappers, so ``base`` is a freshly allocated tensor that is safe to
    accumulate into in place.
    """
    cache = {}
    lokr_cache = {}

    def wrapper(x):
        base = prev_forward(x)
        if a_cat is None and not lokr_specs:
            return base
        key = (x.device.type, x.device.index, x.dtype)
        if kind in _MASKED_KINDS:
            if kind == _KIND_ROWS:
                mask = mask_context.rows(x)
            else:
                mask = mask_context.timestep(x)
            if mask is None or mask.shape[0] != x.shape[0]:
                return base
        else:
            mask = None
        if a_cat is not None:
            runtime = cache.get(key)
            if runtime is None:
                # A new device or dtype means the cached copy is on a device the
                # delta is no longer added to, so drop it before allocating the
                # replacement; the dict then holds one device's worth at most.
                cache.clear()
                # The copies live for the whole run, so keep them out of the
                # model compiler's per-block allocation plan.
                with _pause_malloc_graph():
                    runtime = (a_cat.to(device=x.device, dtype=x.dtype).T,
                               b_cat.to(device=x.device, dtype=x.dtype).T)
                cache[key] = runtime
            a_t, b_t = runtime
            if mask is None:
                base.addmm_(x @ a_t, b_t, alpha=scale)
            else:
                base.addmm_((x @ a_t).mul_(mask[:, None]), b_t)
        if lokr_specs:
            cached = lokr_cache.get(key)
            if cached is None:
                lokr_cache.clear()
                with _pause_malloc_graph():
                    cached = [(w1.to(device=x.device, dtype=x.dtype),
                               w2.to(device=x.device, dtype=x.dtype))
                              for w1, w2 in lokr_specs]
                lokr_cache[key] = cached
            if mask is None:
                for w1, w2 in cached:
                    base.add_(scale * _lokr_delta(x, w2, w1))
            else:
                x_masked = x * mask[:, None]
                for w1, w2 in cached:
                    base.add_(_lokr_delta(x_masked, w2, w1))
        return base

    def clear_caches():
        cache.clear()
        lokr_cache.clear()

    wrapper.clear_caches = clear_caches
    return wrapper


def _get_lora_path(lora_name):
    if hasattr(folder_paths, "get_full_path_or_raise"):
        return folder_paths.get_full_path_or_raise("loras", lora_name)
    path = folder_paths.get_full_path("loras", lora_name)
    if path is None:
        raise FileNotFoundError(f"LoRA not found in ComfyUI loras folder: {lora_name}")
    return path


class H3ModalityLoraLoader:
    """H3 Modality LoRA Loader node."""

    @classmethod
    def INPUT_TYPES(cls):
        # The slot picker adds its own "None" entry, so this stays a plain
        # file list; adding it here too shows up as a duplicate in the menu.
        lora_list = folder_paths.get_filename_list("loras")
        return {
            "required": {
                "model": ("MODEL", {"description": "Base H3 model that will receive the modality LoRA stack."}),
                "stack_data": ("STRING", {"default": "[]", "multiline": False, "description": "JSON-encoded LoRA slot data managed by the custom UI."}),
                "audio": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 5.0, "step": 0.01, "description": "Audio modality strength."}),
                "video": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 5.0, "step": 0.01, "description": "Video modality strength."}),
                "text": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 5.0, "step": 0.01, "description": "Text (conditioning/token refiner) modality strength."}),
                "evict_model": ("BOOLEAN", {"default": False, "description": "Evict the model to RAM before patching. May prevent crashes after changing settings."}),
            },
            "hidden": {
                "available_loras": (lora_list, {"description": "Internal list of LoRA files used by the custom slot picker."}),
            },
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply_stack"
    CATEGORY = "loaders/lora"

    def apply_stack(self, model, stack_data="[]", audio=1.0, video=1.0, text=1.0, evict_model=False, available_loras=None):
        slots = _parse_stack_data(stack_data)
        if evict_model:
            # Move the DiT to RAM so the reload is a fresh GPU allocation rather
            # than reusing the previous run's VMM state.
            model.partially_unload(model.offload_device, memory_to_free=1e32)
        if not slots:
            return (model,)
        diffusion_model = model.model.diffusion_model
        if diffusion_model.__class__.__name__ != "MiniMaxH3Model":
            raise ValueError("H3 Modality LoRA Loader requires a MiniMax H3 diffusion model.")

        # Build a key_map to convert LoRA file keys (underscore format) to actual model paths (dot format)
        key_map = self._build_key_map(diffusion_model)

        # Group LoRA specs across all slots by target Linear module path.
        layer_specs = {}
        for i, slot in enumerate(slots):
            lora_name = slot["lora"]
            slot_label = f"slot {i + 1}"
            # Resolve the file path — raises FileNotFoundError with a clear
            # message if the LoRA is missing from the loras folder.
            try:
                lora_path = _get_lora_path(lora_name)
            except FileNotFoundError as e:
                raise FileNotFoundError(f"{slot_label}: {e}") from e
            # Load the state dict — wrap torch loading so corrupt or
            # incompatible files produce a descriptive RuntimeError.
            try:
                sd = comfy.utils.load_torch_file(lora_path, safe_load=True)
            except Exception as e:
                raise RuntimeError(
                    f"Failed to load LoRA '{lora_name}' ({slot_label}): {e}"
                ) from e
            # Validate that the file actually contains LoRA weights.
            paths = _lora_module_paths(sd)
            if not paths:
                raise ValueError(
                    f"LoRA '{lora_name}' ({slot_label}) contains no valid LoRA "
                    f"weights (expected lora_down/lora_up, lora_A/lora_B or "
                    f"lokr_w1/lokr_w2 tensor pairs)."
                )
            for path, spec in paths.items():
                actual_path = key_map.get(path, path)
                if spec[0] == "lora":
                    _, down, up, alpha = spec
                    rank = int(down.shape[0])
                    lora_scale = (alpha / rank) if rank else 0.0
                    layer_specs.setdefault(actual_path, []).append(
                        ("lora", down, up, lora_scale, slot["str"]))
                else:
                    _, w1, w2 = spec
                    layer_specs.setdefault(actual_path, []).append(
                        ("lokr", w1, w2, slot["str"]))

        supported, unsupported = {}, set()
        for path, specs in layer_specs.items():
            if path.rsplit(".", 1)[-1] in _SUPPORTED_LINEAR_NAMES:
                supported[path] = specs
            else:
                unsupported.add(path.rsplit(".", 1)[-1])
        if unsupported:
            logging.warning(
                "H3 Modality LoRA Loader: skipping unsupported LoRA targets: "
                + ", ".join(sorted(unsupported))
            )
        if not supported:
            raise ValueError("No supported H3 LoRA Linear layers found in the provided LoRAs.")

        patched = model.clone()
        mask_context = MaskContext()
        # A strength that is equal across every modality a mask would separate is
        # constant for that target, so it rides the scalar scale instead of a mask:
        # equal audio/video/text drops both masks, equal audio/video drops the
        # timestep mask, whose rows only ever hold those two families.
        all_equal = video == text == audio
        video_eq_audio = video == audio
        need_rows = need_timestep = False
        clear_caches = []
        for path, specs in supported.items():
            lora_specs = [s for s in specs if s[0] == "lora"]
            lokr_specs = [s for s in specs if s[0] == "lokr"]
            a_cat = None
            b_cat = None
            if lora_specs:
                a_cat = torch.cat([down * (scale * row_str)
                                  for _, down, up, scale, row_str in lora_specs], dim=0)
                b_cat = torch.cat([up for _, _, up, _, _ in lora_specs], dim=1)
            lokr_pairs = [(w1 * row_str, w2)
                         for _, w1, w2, row_str in lokr_specs] if lokr_specs else None
            kind, scale = self._resolve_target_kind(path, video, text, audio)
            if all_equal:
                kind, scale = _KIND_UNIFORM, video
            elif kind == _KIND_T_EMB and video_eq_audio:
                kind, scale = _KIND_UNIFORM, video
            need_rows = need_rows or kind == _KIND_ROWS
            need_timestep = need_timestep or kind == _KIND_T_EMB
            # An upstream loader's wrapper for this target rides in the patcher
            # chain, so stacked loaders compose; an untouched target starts from
            # the pristine forward instead of a previous run's stale wrapper.
            prev_forward = patched.object_patches.get(path + ".forward")
            if prev_forward is None:
                prev_forward = self._resolve_linear_forward(diffusion_model, path)
            wrapper = _make_linear_wrapper(
                prev_forward, mask_context, a_cat, b_cat, lokr_pairs, kind, scale)
            clear_caches.append(wrapper.clear_caches)
            patched.add_object_patch(path + ".forward", wrapper)

        # The row mask and the timestep mask are published by a single
        # top-level wrapper so every Linear target shares one mask source;
        # stacks of only scalar-scaled targets need no mask and no wrapper.
        if need_rows or need_timestep:
            prev_forward = patched.object_patches.get("diffusion_model.forward")
            if prev_forward is None:
                prev_forward = _pristine_forward(diffusion_model)
            patched.add_object_patch("diffusion_model.forward", _make_forward_wrapper(
                prev_forward, mask_context, diffusion_model, video, text, audio,
                need_rows=need_rows, need_timestep=need_timestep))

        # The delta caches are GPU tensors the memory manager never sees, so an
        # unloaded model would keep them resident until GC; drop them on detach
        # so a settings change frees the old stack's caches with the DiT.
        if clear_caches:
            def _on_detach(patcher, unpatch_all, _clears=clear_caches):
                for clear in _clears:
                    clear()
            patched.add_callback(CallbacksMP.ON_DETACH, _on_detach)

        return (patched,)

    @staticmethod
    def _build_key_map(diffusion_model):
        """Build a key_map to convert LoRA file keys to actual model paths.
        
        Maps underscore format keys (e.g. ``lora_unet_blocks_0_attn_out_proj``)
        to dot format paths (e.g. ``diffusion_model.blocks.0.attn.out_proj``).
        """
        key_map = {}
        for k in diffusion_model.state_dict().keys():
            if k.endswith(".weight"):
                # Build the actual model path with diffusion_model prefix
                path = "diffusion_model." + k[:-len(".weight")]
                # Build the lora_unet key from the module path
                key_lora = k[:-len(".weight")].replace(".", "_")
                # Map lora_unet_ prefix format to actual path
                key_map["lora_unet_{}".format(key_lora)] = path
        return key_map

    @staticmethod
    def _resolve_target_kind(path, video, text, audio):
        parts = path.split(".")
        if ".token_refiner." in path:
            return _KIND_REFINER, text
        dedicated = {
            "video_patch_proj": (_KIND_VIDEO_UNIFORM, video),
            "audio_patch_proj": (_KIND_AUDIO_UNIFORM, audio),
            "video_out": (_KIND_VIDEO_UNIFORM, video),
            "audio_out": (_KIND_AUDIO_UNIFORM, audio),
            "condition_proj": (_KIND_TEXT_UNIFORM, text),
        }
        if parts[-1] in dedicated:
            return dedicated[parts[-1]]
        if path.endswith(".adaln_proj.linear"):
            return _KIND_T_EMB, None
        return _KIND_ROWS, None

    @staticmethod
    def _resolve_linear_forward(diffusion_model, path):
        obj = diffusion_model
        for part in path.split(".")[1:]:
            obj = obj[int(part)] if part.isdigit() else getattr(obj, part)
        return _pristine_forward(obj)
