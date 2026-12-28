"""J-lens loader and readout (spec 04, Lens seam S2).

Maths (J §2):
- readout:     lens_l(h) = W_U · norm(J_l h)        (logits; softmax left to the caller)
- lens vector: u_{l,t} = J_lᵀ W_U[t]  = row t of W_U J_l   ([V, d] per layer)

Safety: lens files are loaded only with torch.load(weights_only=True). There is
no unsafe fallback.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import torch


class LensError(ValueError):
    """The lens file is unsafe, has an unknown layout, or doesn't match the model."""


def _load_safe(path: Path):
    """Safe load only. On failure: stop and report; never retry with weights_only=False."""
    try:
        return torch.load(path, weights_only=True, map_location="cpu")
    except pickle.UnpicklingError as e:
        raise LensError(
            f"{path}: refused by torch.load(weights_only=True); the file needs unsafe "
            f"loading, which we never do. Details: {e}"
        ) from e


def _flatten(obj, prefix: str = "") -> dict[str, object]:
    """Nested dicts/lists → {"a.b.0": leaf}. Leaves are tensors or plain values."""
    if isinstance(obj, dict):
        items = obj.items()
    elif isinstance(obj, (list, tuple)) and any(isinstance(x, (dict, torch.Tensor)) for x in obj):
        items = enumerate(obj)
    else:
        return {prefix: obj}
    out: dict[str, object] = {}
    for k, v in items:
        out.update(_flatten(v, f"{prefix}.{k}" if prefix else str(k)))
    return out


def _describe_tensors(raw) -> str:
    found = [
        f"{name}: {tuple(v.shape)}" if isinstance(v, torch.Tensor) else f"{name}: {type(v).__name__}"
        for name, v in _flatten(raw).items()
    ]
    return "; ".join(found) or "(nothing)"


def _plain(v):
    """JSON-friendly copy of a metadata value (fit settings, layer lists...)."""
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    return repr(v)[:200]


def _is_layer_key(k) -> bool:
    return isinstance(k, int) or (isinstance(k, str) and k.isdigit())


def _is_jlens_layout(raw) -> bool:
    """`anthropics/jacobian-lens` `JacobianLens.save` layout (commit 581d398):
    {"J": {layer: [d, d]}, "n_prompts", "source_layers", "d_model"}."""
    return isinstance(raw, dict) and isinstance(raw.get("J"), dict)


def _layer_dict(raw):
    """The {layer: tensor} part of a lens file: the file itself, or its "J" entry."""
    return raw["J"] if _is_jlens_layout(raw) else raw


def inspect_lens_file(path) -> dict:
    """Structure check: describe a lens file without the model (spec 04, test 17).

    Returns JSON-ready {"keys", "tensors": {name: {dtype, shape}}, "other": {name: value},
    "layers"}. `layers` = sorted integer top-level keys, or None if there are none.
    Loads with weights_only=True like the loader.
    """
    raw = _load_safe(Path(path))
    tensors, other = {}, {}
    for name, v in _flatten(raw).items():
        if isinstance(v, torch.Tensor):
            tensors[name] = {"dtype": str(v.dtype).removeprefix("torch."), "shape": list(v.shape)}
        else:
            other[name] = _plain(v)
    keys = [str(k) for k in raw] if isinstance(raw, dict) else []
    layers = _layer_dict(raw)
    layer_keys = sorted(int(k) for k in layers if _is_layer_key(k)) if isinstance(layers, dict) else []
    return {"keys": keys, "tensors": tensors, "other": other, "layers": layer_keys or None}


def _layer_map(raw, d_model: int) -> dict[int, torch.Tensor]:
    """Known layouts: {layer_index: tensor} (keys ints or digit strings), or the
    jacobian-lens repo's {"J": {layer_index: tensor}, ..., "d_model"}."""
    if _is_jlens_layout(raw):
        meta_d = raw.get("d_model")
        if meta_d is not None and meta_d != d_model:
            raise LensError(f"lens file says d_model={meta_d}, the model has d_model={d_model}")
        raw = raw["J"]
    ok = (
        isinstance(raw, dict)
        and raw
        and all(_is_layer_key(k) for k in raw)
        and all(isinstance(v, torch.Tensor) for v in raw.values())
    )
    if not ok:
        raise LensError(f"unknown lens file layout; found: {_describe_tensors(raw)}")
    return {int(k): v for k, v in raw.items()}


def _form_of(name: str, t: torch.Tensor, vocab: int, d_model: int) -> str:
    """'A' for a [d, d] Jacobian, 'B' for a [V, d] lens-vector matrix; else raise."""
    if t.ndim != 2 or t.shape[1] != d_model:
        raise LensError(f"{name}: shape {tuple(t.shape)} doesn't match d_model={d_model}")
    if t.shape[0] == d_model:
        return "A"
    if t.shape[0] == vocab:
        return "B"
    raise LensError(f"{name}: shape {tuple(t.shape)} doesn't match vocab={vocab} (form B)")


class Lens:
    """Per-layer J-lens: lens vectors and readouts.

    Form A: one Jacobian J_l [d, d] per layer.
    Form B: one lens-vector matrix W_U J_l [V, d] per layer.
    """

    def __init__(self, per_layer: dict[int, torch.Tensor], form: str, unembed: torch.Tensor, norm, path=None):
        self._per_layer = per_layer
        self.compare: Lens | None = None  # a second lens, reported next to this one (setup.build_lens sets it)
        self.path = path  # the file it came from (pilot P3 records its structure); None for identity
        self.form = form
        self._w_u = unembed
        self._norm = norm
        self._cache: tuple[int, torch.Tensor] | None = None

    @classmethod
    def from_file(cls, path, *, unembed: torch.Tensor, norm, n_layers: int) -> "Lens":
        raw = _load_safe(Path(path))
        vocab, d_model = unembed.shape
        per_layer = _layer_map(raw, d_model)
        forms = set()
        for layer, t in per_layer.items():
            if not 0 <= layer < n_layers:
                raise LensError(f"layer {layer} is outside [0, {n_layers})")
            forms.add(_form_of(f"layer {layer}", t, vocab, d_model))
        if len(forms) != 1:
            raise LensError(f"mixed lens forms across layers: {sorted(forms)}")
        return cls(per_layer, forms.pop(), unembed, norm, path=Path(path))

    @classmethod
    def identity(cls, *, unembed: torch.Tensor, norm, n_layers: int, layers=None) -> "Lens":
        """Stand-in lens J_l = I (= logit lens). For tests and as a fallback; no science."""
        layers = list(range(n_layers)) if layers is None else list(layers)
        return cls({layer: None for layer in layers}, "identity", unembed, norm)

    @property
    def layers(self) -> list[int]:
        return sorted(self._per_layer)

    def _jacobian(self, layer: int) -> torch.Tensor | None:
        """J_l on the unembed's device/dtype; None for the identity lens."""
        t = self._per_layer[layer]
        return None if t is None else t.to(self._w_u.device, self._w_u.dtype)

    def vectors(self, layer: int) -> torch.Tensor:
        """Lens vectors for every token at `layer`: [V, d], row t = J_lᵀ W_U[t].

        Computed on demand; only the most recent layer is cached (one [V, d] matrix,
        ~2.5 GB in bf16 for the 27B model), so memory doesn't grow with the layer count.
        """
        if self._cache is not None and self._cache[0] == layer:
            return self._cache[1]
        self._cache = None  # drop the old layer before building the new one
        t = self._jacobian(layer)
        if self.form == "identity":
            vecs = self._w_u
        else:
            vecs = t if self.form == "B" else self._w_u @ t
        self._cache = (layer, vecs)
        return vecs

    def readout(self, h: torch.Tensor, layer: int) -> torch.Tensor:
        """Lens logits W_U · norm(J_l h) for residuals h [..., d] taken at the OUTPUT of
        block `layer`, before any final norm. Softmax is left to the caller."""
        if self.form == "B":
            raise LensError("form B has lens vectors but no J, so readout W_U·norm(J h) is undefined")
        j = self._jacobian(layer)
        x = h if j is None else h @ j.T
        return self._norm(x) @ self._w_u.T

    def token_vector(self, layer: int, token_id: int) -> torch.Tensor:
        return self.vectors(layer)[token_id]
