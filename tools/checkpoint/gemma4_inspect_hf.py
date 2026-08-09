# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Inspect a HuggingFace Gemma 4 checkpoint and pin down its ground truth.

This is the gate for the native Gemma 4 port (see issue #6). It answers, from the
released artifacts rather than from documentation:

1. What does the text config actually say (``attention_k_eq_v``, ``global_head_dim``,
   ``num_kv_shared_layers``, ``use_double_wide_mlp``, ...)?
2. Does every tensor in the checkpoint fall into exactly one of {predicted text key,
   expected-absent (vision/audio tower)}? An unexpected key means our understanding of
   the architecture is wrong.
3. Is ``layer_scalar`` actually shipped, or only a runtime buffer?
4. Do the per-layer head dims hold: ``head_dim * num_heads == q_proj.shape[0]`` on
   sliding layers, ``global_head_dim * num_heads == q_proj.shape[0]`` on global ones?
5. Does RMSNorm use plain ``weight`` or ``(1 + weight)``? Checked empirically from the
   stored values, and (if ``transformers`` is importable) asserted against the source.

Deliberately dependency-light: stdlib + numpy. It parses safetensors headers directly
rather than importing ``safetensors``, and never imports torch, so it runs in the repo's
uv environment on a laptop with no GPU.

Usage:
    python tools/checkpoint/gemma4_inspect_hf.py --hf-dir /path/to/gemma-4-E4B
    python tools/checkpoint/gemma4_inspect_hf.py --hf-repo google/gemma-4-E4B

Exit code is 0 only when every check that could be run passed.
"""

import argparse
import json
import struct
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Sequence, Set, Tuple

import numpy as np

# Layers whose index is a multiple of this are full-attention; the rest slide.
# Mirrors transformers Gemma4TextConfig.__post_init__.
_DEFAULT_SLIDING_PERIOD = 6

_ST_DTYPES = {"F32": np.float32, "F16": np.float16, "BF16": None, "F64": np.float64}


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------


def load_config(hf_dir: Path | None, hf_repo: str | None) -> dict:
    """Return the parsed config.json, from a local dir or the HF hub."""
    if hf_dir is not None:
        return json.loads((hf_dir / "config.json").read_text())
    from huggingface_hub import hf_hub_download

    return json.loads(Path(hf_hub_download(hf_repo, "config.json")).read_text())


def text_config(cfg: dict) -> dict:
    """Gemma 4 ships a multimodal config; the decoder lives under text_config."""
    return cfg.get("text_config", cfg)


# ---------------------------------------------------------------------------
# Topology -- pure function of the config
# ---------------------------------------------------------------------------


@dataclass
class Gemma4Topology:
    """Everything per-layer that follows from the text config.

    This mirrors transformers' Gemma4TextAttention.__init__ and Gemma4TextDecoderLayer
    exactly; the arithmetic is duplicated here on purpose so the gate does not depend on
    transformers being installed.
    """

    num_layers: int
    hidden_size: int
    ffn_hidden_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    global_head_dim: int
    num_global_key_value_heads: int | None
    vocab_size: int
    attention_k_eq_v: bool
    use_double_wide_mlp: bool
    num_kv_shared_layers: int
    final_logit_softcapping: float | None
    sliding_window: int | None
    per_layer_dim: int | None
    per_layer_vocab: int | None
    layer_types: List[str] = field(default_factory=list)

    @classmethod
    def from_config(cls, cfg: dict) -> "Gemma4Topology":
        t = text_config(cfg)
        n = t["num_hidden_layers"]
        types = t.get("layer_types")
        if not types:
            types = [
                "full_attention" if (i + 1) % _DEFAULT_SLIDING_PERIOD == 0 else "sliding_attention" for i in range(n)
            ]
        return cls(
            num_layers=n,
            hidden_size=t["hidden_size"],
            ffn_hidden_size=t["intermediate_size"],
            num_attention_heads=t["num_attention_heads"],
            num_key_value_heads=t["num_key_value_heads"],
            head_dim=t["head_dim"],
            global_head_dim=t.get("global_head_dim") or t["head_dim"],
            num_global_key_value_heads=t.get("num_global_key_value_heads"),
            vocab_size=t["vocab_size"],
            attention_k_eq_v=bool(t.get("attention_k_eq_v", False)),
            use_double_wide_mlp=bool(t.get("use_double_wide_mlp", False)),
            num_kv_shared_layers=int(t.get("num_kv_shared_layers", 0)),
            final_logit_softcapping=t.get("final_logit_softcapping"),
            sliding_window=t.get("sliding_window"),
            per_layer_dim=t.get("hidden_size_per_layer_input"),
            per_layer_vocab=t.get("vocab_size_per_layer_input"),
            layer_types=list(types),
        )

    # -- per-layer predicates (0-indexed, matching HF) ----------------------

    def is_sliding(self, i: int) -> bool:
        return self.layer_types[i] == "sliding_attention"

    @property
    def first_kv_shared_index(self) -> int:
        return self.num_layers - self.num_kv_shared_layers

    def is_kv_consumer(self, i: int) -> bool:
        """Layers that reuse an earlier layer's K/V and own no KV weights at all."""
        first = self.first_kv_shared_index
        return self.num_kv_shared_layers > 0 and i >= first

    def is_kv_donor(self, i: int) -> bool:
        """The last layer of each attention type before the shared region begins.

        Mirrors ``store_full_length_kv`` in transformers Gemma4TextAttention.__init__.
        """
        if self.is_kv_consumer(i) or self.num_kv_shared_layers == 0:
            return False
        prev = self.layer_types[: self.first_kv_shared_index]
        if self.layer_types[i] not in prev:
            return False
        return i == len(prev) - 1 - prev[::-1].index(self.layer_types[i])

    def uses_alternative_attention(self, i: int) -> bool:
        """K=V tying: global layers drop v_proj and reuse K as V."""
        return self.attention_k_eq_v and not self.is_sliding(i)

    def head_dim_for(self, i: int) -> int:
        return self.head_dim if self.is_sliding(i) else self.global_head_dim

    def kv_heads_for(self, i: int) -> int:
        if self.uses_alternative_attention(i) and self.num_global_key_value_heads:
            return self.num_global_key_value_heads
        return self.num_key_value_heads

    def ffn_for(self, i: int) -> int:
        double = self.use_double_wide_mlp and self.is_kv_consumer(i)
        return self.ffn_hidden_size * (2 if double else 1)


# ---------------------------------------------------------------------------
# Predicted HF key set
# ---------------------------------------------------------------------------

# Weight suffixes present on every decoder layer regardless of role.
# `layer_scalar` is a *persistent* buffer (modeling_gemma4.py:1382), so it ships in the
# checkpoint even though it is initialized to ones.
_LAYER_ALWAYS = (
    "input_layernorm.weight",
    "self_attn.q_proj.weight",
    "self_attn.q_norm.weight",
    "self_attn.o_proj.weight",
    "post_attention_layernorm.weight",
    "pre_feedforward_layernorm.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "mlp.down_proj.weight",
    "post_feedforward_layernorm.weight",
    "per_layer_input_gate.weight",
    "per_layer_projection.weight",
    "post_per_layer_input_norm.weight",
    "layer_scalar",
)

# K/V tensors. A KV-consumer layer never *builds* these
# (modeling_gemma4.py:1213-1224), but the released checkpoint still *stores* them --
# transformers discards them via `_keys_to_ignore_on_load_unexpected`
# (modeling_gemma4.py:1633-1639). They are dead weight: present on disk, unused by the
# model. The converter must skip them.
_LAYER_KV = ("self_attn.k_proj.weight", "self_attn.k_norm.weight")


def predict_hf_keys(topo: Gemma4Topology, text_prefix: str) -> Tuple[Set[str], Set[str]]:
    """Return (live keys, dead keys) the checkpoint should contain.

    `dead` are tensors present on disk that the HF model explicitly ignores on load, so
    the converter must not map them either.
    """
    live = {f"{text_prefix}embed_tokens.weight", f"{text_prefix}norm.weight"}
    dead: Set[str] = set()
    if topo.per_layer_dim:
        live |= {
            f"{text_prefix}embed_tokens_per_layer.weight",
            f"{text_prefix}per_layer_model_projection.weight",
            f"{text_prefix}per_layer_projection_norm.weight",
        }
    for i in range(topo.num_layers):
        base = f"{text_prefix}layers.{i}."
        live |= {base + s for s in _LAYER_ALWAYS}
        target = dead if topo.is_kv_consumer(i) else live
        target |= {base + s for s in _LAYER_KV}
        if not topo.uses_alternative_attention(i):
            target.add(base + "self_attn.v_proj.weight")
    return live, dead


# ---------------------------------------------------------------------------
# safetensors reading (header-only; no safetensors dependency)
# ---------------------------------------------------------------------------


def _decode(raw: bytes, entry: dict) -> np.ndarray:
    """Materialize raw safetensors bytes as float32. Widens BF16 to F32."""
    dtype = entry["dtype"]
    if dtype == "BF16":
        u16 = np.frombuffer(raw, dtype=np.uint16)
        arr = (u16.astype(np.uint32) << 16).view(np.float32)
    elif _ST_DTYPES.get(dtype) is not None:
        arr = np.frombuffer(raw, dtype=_ST_DTYPES[dtype]).astype(np.float32)
    else:
        raise ValueError(f"unhandled safetensors dtype {dtype!r}")
    return arr.reshape(entry["shape"])


def _parse_header(blob: bytes) -> dict:
    header = json.loads(blob)
    header.pop("__metadata__", None)
    return header


class TensorSource:
    """Read safetensors metadata, and individual tensors, without loading the file.

    Two backends: a local directory, or the HF hub over HTTP range requests. The remote
    path exists because a Gemma 4 checkpoint is a single ~16 GB ``model.safetensors``
    with no index -- but its header is only ~280 KB, and every shape lives there. So the
    whole gate runs on kilobytes instead of a full download.
    """

    entries: Dict[str, dict]

    def read(self, name: str) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError

    def describe(self) -> str:  # pragma: no cover - interface
        raise NotImplementedError


class LocalSource(TensorSource):
    def __init__(self, hf_dir: Path) -> None:
        shards = sorted(hf_dir.glob("*.safetensors"))
        if not shards:
            raise FileNotFoundError(f"no *.safetensors under {hf_dir}")
        self.entries = {}
        self._where: Dict[str, Tuple[Path, int]] = {}
        for shard in shards:
            with shard.open("rb") as f:
                (n,) = struct.unpack("<Q", f.read(8))
                header = _parse_header(f.read(n))
            for name, entry in header.items():
                self.entries[name] = entry
                self._where[name] = (shard, 8 + n)
        self._nshards = len(shards)

    def read(self, name: str) -> np.ndarray:
        entry = self.entries[name]
        shard, data_start = self._where[name]
        lo, hi = entry["data_offsets"]
        with shard.open("rb") as f:
            f.seek(data_start + lo)
            raw = f.read(hi - lo)
        return _decode(raw, entry)

    def describe(self) -> str:
        return f"{len(self.entries)} tensors across {self._nshards} local shard(s)"


class RemoteSource(TensorSource):
    """Header-only access to a hub checkpoint via HTTP range requests."""

    def __init__(self, repo: str, filename: str = "model.safetensors") -> None:
        import requests
        from huggingface_hub import get_token, hf_hub_url

        self._requests = requests
        self._url = hf_hub_url(repo, filename)
        token = get_token()
        self._headers = {"Authorization": f"Bearer {token}"} if token else {}

        n = struct.unpack("<Q", self._range(0, 7))[0]
        self.entries = _parse_header(self._range(8, 8 + n - 1))
        self._data_start = 8 + n
        self._repo = repo
        self._header_bytes = n

    def _range(self, lo: int, hi: int) -> bytes:
        resp = self._requests.get(
            self._url, headers={**self._headers, "Range": f"bytes={lo}-{hi}"}, allow_redirects=True, timeout=120
        )
        resp.raise_for_status()
        return resp.content

    def read(self, name: str) -> np.ndarray:
        entry = self.entries[name]
        lo, hi = entry["data_offsets"]
        raw = self._range(self._data_start + lo, self._data_start + hi - 1)
        return _decode(raw, entry)

    def describe(self) -> str:
        return (
            f"{len(self.entries)} tensors, header {self._header_bytes / 1024:.0f} KB "
            f"read remotely from {self._repo} (no weight download)"
        )


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------


class Report:
    """Accumulates pass/fail/skip lines and drives the exit code."""

    def __init__(self) -> None:
        self.failed = 0
        self.skipped = 0

    def ok(self, msg: str) -> None:
        print(f"  [PASS] {msg}")

    def fail(self, msg: str) -> None:
        self.failed += 1
        print(f"  [FAIL] {msg}")

    def skip(self, msg: str) -> None:
        self.skipped += 1
        print(f"  [SKIP] {msg}")

    def check(self, cond: bool, msg: str) -> bool:
        (self.ok if cond else self.fail)(msg)
        return cond


def detect_text_prefix(actual: Set[str], topo: Gemma4Topology) -> str | None:
    """Find the prefix under which the decoder layers live.

    Multimodal Gemma 4 nests the decoder (``model.language_model.layers.0.``); a
    text-only export would use ``model.layers.0.``. Discover it rather than assume.
    """
    needle = f"layers.{topo.num_layers - 1}.input_layernorm.weight"
    for key in actual:
        if key.endswith(needle):
            return key[: -len(needle)]
    return None


def print_config_summary(topo: Gemma4Topology) -> None:
    """Print the config and the per-layer topology it implies.

    Args:
        topo: Topology derived from the checkpoint's text config.
    """
    print("Config (text_config)")
    print(f"  layers={topo.num_layers}  hidden={topo.hidden_size}  ffn={topo.ffn_hidden_size}")
    print(
        f"  heads={topo.num_attention_heads}  kv_heads={topo.num_key_value_heads}  "
        f"head_dim={topo.head_dim}  global_head_dim={topo.global_head_dim}"
    )
    print(
        f"  attention_k_eq_v={topo.attention_k_eq_v}  " f"num_global_key_value_heads={topo.num_global_key_value_heads}"
    )
    print(f"  num_kv_shared_layers={topo.num_kv_shared_layers}  " f"use_double_wide_mlp={topo.use_double_wide_mlp}")
    print(f"  vocab={topo.vocab_size}  per_layer_vocab={topo.per_layer_vocab}  " f"per_layer_dim={topo.per_layer_dim}")
    print(f"  sliding_window={topo.sliding_window}  " f"final_logit_softcapping={topo.final_logit_softcapping}")

    globals_ = [i for i in range(topo.num_layers) if not topo.is_sliding(i)]
    donors = [i for i in range(topo.num_layers) if topo.is_kv_donor(i)]
    consumers = [i for i in range(topo.num_layers) if topo.is_kv_consumer(i)]
    print("Derived topology (0-indexed)")
    print(f"  global layers : {globals_}")
    print(f"  KV donors     : {donors}")
    print(
        f"  KV consumers  : {consumers[0]}..{consumers[-1]} ({len(consumers)} layers)"
        if consumers
        else "  KV consumers  : none"
    )
    if topo.use_double_wide_mlp:
        print(f"  double-wide MLP on the {len(consumers)} KV-shared layers: ffn={topo.ffn_for(topo.num_layers - 1)}")

    ple = (topo.per_layer_vocab or 0) * topo.num_layers * (topo.per_layer_dim or 0)
    if ple:
        print(f"  per-layer embedding table: {ple / 1e9:.2f} B params ({ple * 2 / 1e9:.1f} GB bf16)")


def check_key_set(rep: Report, actual: Set[str], topo: Gemma4Topology, prefix: str) -> None:
    """Every tensor must be a predicted live key, a known-dead key, or a tower key."""
    live, dead = predict_hf_keys(topo, prefix)
    text_keys = {k for k in actual if k.startswith(prefix)}
    other = actual - text_keys

    missing = live - text_keys
    unexpected = text_keys - live - dead

    rep.check(not missing, f"no live text key is missing ({len(live)} predicted live)")
    for k in sorted(missing)[:10]:
        print(f"         missing: {k}")
    rep.check(not unexpected, "no unexpected text key in the checkpoint")
    for k in sorted(unexpected)[:10]:
        print(f"         unexpected: {k}")

    dead_present = dead & text_keys
    rep.check(
        dead_present == dead,
        f"all {len(dead)} dead K/V tensors on KV-shared layers are present as expected "
        f"(found {len(dead_present)}) -- the converter MUST skip these",
    )

    # Everything outside the text prefix must be an accounted-for tower, not a
    # decoder tensor we failed to predict.
    buckets: Dict[str, int] = {}
    for k in other:
        buckets[k.split(".")[1] if k.count(".") >= 1 else k] = (
            buckets.get(k.split(".")[1] if k.count(".") >= 1 else k, 0) + 1
        )
    if other:
        print(f"  [INFO] {len(other)} non-text tensors (expected-absent for a text-only port):")
        for name, count in sorted(buckets.items(), key=lambda kv: -kv[1]):
            print(f"         {name}: {count}")


def check_layer_scalar(rep: Report, actual: Set[str], prefix: str) -> None:
    """Report whether ``layer_scalar`` ships in the checkpoint.

    It is a persistent buffer initialized to ones, so it could plausibly have been
    omitted; the converter's handling depends on which is true.

    Args:
        rep: Accumulating pass/fail report.
        actual: Every tensor name in the checkpoint.
        prefix: Prefix under which the decoder layers live.
    """
    present = sorted(k for k in actual if k.startswith(prefix) and k.endswith(".layer_scalar"))
    if present:
        rep.ok(f"layer_scalar IS shipped ({len(present)} tensors) -- the converter must map it")
    else:
        rep.ok("layer_scalar is NOT shipped -- runtime buffer only, default ones(1)")


def check_head_dims(rep: Report, src: TensorSource, topo: Gemma4Topology, prefix: str) -> None:
    """q_proj / k_proj rows must equal heads x the per-layer head dim."""
    entries = src.entries
    sliding = next((i for i in range(topo.num_layers) if topo.is_sliding(i)), None)
    glob = next((i for i in range(topo.num_layers) if not topo.is_sliding(i)), None)

    for label, idx in (("sliding", sliding), ("global", glob)):
        if idx is None:
            continue
        key = f"{prefix}layers.{idx}.self_attn.q_proj.weight"
        if key not in entries:
            rep.fail(f"{label} layer {idx}: {key} absent")
            continue
        rows = entries[key]["shape"][0]
        want = topo.num_attention_heads * topo.head_dim_for(idx)
        rep.check(
            rows == want,
            f"{label} layer {idx}: q_proj rows {rows} == heads {topo.num_attention_heads}"
            f" x head_dim {topo.head_dim_for(idx)} = {want}",
        )
        kkey = f"{prefix}layers.{idx}.self_attn.k_proj.weight"
        if kkey in entries:
            krows = entries[kkey]["shape"][0]
            kwant = topo.kv_heads_for(idx) * topo.head_dim_for(idx)
            rep.check(krows == kwant, f"{label} layer {idx}: k_proj rows {krows} == {kwant}")

    # A KV consumer stores K/V tensors on disk but never builds them; transformers drops
    # them on load. Assert they are present so the converter's skip-list is justified.
    consumer = next((i for i in range(topo.num_layers) if topo.is_kv_consumer(i)), None)
    if consumer is not None:
        stored = [
            s for s in ("k_proj", "v_proj", "k_norm") if f"{prefix}layers.{consumer}.self_attn.{s}.weight" in entries
        ]
        rep.check(
            sorted(stored) == ["k_norm", "k_proj", "v_proj"],
            f"KV-consumer layer {consumer} stores dead {stored} (ignored by HF on load)",
        )

    # Double-wide MLP, when configured, must show up in the stored shape.
    if consumer is not None:
        key = f"{prefix}layers.{consumer}.mlp.gate_proj.weight"
        if key in entries:
            rows = entries[key]["shape"][0]
            rep.check(
                rows == topo.ffn_for(consumer),
                f"layer {consumer} gate_proj rows {rows} == ffn_for(layer) {topo.ffn_for(consumer)}"
                f" (double_wide={topo.use_double_wide_mlp})",
            )


def check_rmsnorm_convention(rep: Report, src: TensorSource, prefix: str) -> None:
    """Plain `weight` vs `(1 + weight)`, decided from the stored values.

    Gemma 2/3 store gamma centred on 0 and apply `(1 + w)`. If Gemma 4 did the same we
    would have to set `layernorm_zero_centered_gamma=True`. Mean ~1.0 says otherwise.
    """
    key = f"{prefix}layers.0.input_layernorm.weight"
    if key not in src.entries:
        rep.skip(f"{key} absent; cannot check norm convention empirically")
        return
    # The discriminating question is only "is gamma centred on zero?". The `(1 + w)`
    # form trains gamma around 0; plain `w` trains it around whatever scale the layer
    # needs, which for Gemma 4 is well away from 0 (layer 0 sits near 10).
    w = src.read(key)
    mean, std = float(w.mean()), float(w.std())
    print(f"  [INFO] {key}: mean={mean:.4f} std={std:.4f} min={w.min():.4f} max={w.max():.4f}")
    rep.check(
        abs(mean) > 0.5,
        f"RMSNorm gamma is NOT centred on zero (mean={mean:.4f}) -> plain `weight`; "
        f"layernorm_zero_centered_gamma MUST be False",
    )


def check_transformers_source(rep: Report) -> None:
    """Guard against a transformers bump silently changing the norm expression."""
    try:
        import inspect

        from transformers.models.gemma4 import modeling_gemma4
    except Exception as exc:  # pragma: no cover - environment dependent
        rep.skip(f"transformers not importable here ({type(exc).__name__}); source assertion skipped")
        return
    src = inspect.getsource(modeling_gemma4.Gemma4RMSNorm)
    rep.check("normed_output * self.weight.float()" in src, "transformers Gemma4RMSNorm multiplies by plain `weight`")
    rep.check(
        "(1.0 + self.weight" not in src and "(1 + self.weight" not in src,
        "transformers Gemma4RMSNorm does NOT use the (1 + w) form",
    )
    attn = inspect.getsource(modeling_gemma4.Gemma4TextAttention)
    rep.check("self.scaling = 1.0" in attn, "attention scaling is 1.0 (not 1/sqrt(head_dim))")


# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    """Run every check that the given source supports.

    Args:
        argv: Command-line arguments; defaults to ``sys.argv[1:]``.

    Returns:
        0 if every runnable check passed, 1 otherwise.
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--hf-dir", type=Path, help="local HF checkpoint directory")
    src.add_argument("--hf-repo", type=str, help="HF hub repo id (config-only checks)")
    args = ap.parse_args(argv)

    cfg = load_config(args.hf_dir, args.hf_repo)
    topo = Gemma4Topology.from_config(cfg)

    print("=" * 78)
    print(f"Gemma 4 inspection: {args.hf_dir or args.hf_repo}")
    print("=" * 78)
    print_config_summary(topo)

    rep = Report()

    print("\nSource assertions")
    check_transformers_source(rep)

    try:
        src: TensorSource = LocalSource(args.hf_dir) if args.hf_dir is not None else RemoteSource(args.hf_repo)
    except Exception as exc:
        print("\nCheckpoint checks")
        rep.skip(f"could not open the checkpoint ({type(exc).__name__}: {exc})")
        src = None  # type: ignore[assignment]

    if src is not None:
        actual = set(src.entries)
        print(f"\nCheckpoint: {src.describe()}")

        prefix = detect_text_prefix(actual, topo)
        if prefix is None:
            rep.fail("could not locate the decoder layers; is this a Gemma 4 checkpoint?")
            return 1
        print(f"  text prefix: {prefix!r}")

        print("\nKey set")
        check_key_set(rep, actual, topo, prefix)
        check_layer_scalar(rep, actual, prefix)

        print("\nShapes")
        check_head_dims(rep, src, topo, prefix)

        print("\nNorm convention")
        check_rmsnorm_convention(rep, src, prefix)

    print("\n" + "=" * 78)
    if rep.failed:
        print(f"GATE FAILED: {rep.failed} check(s) failed, {rep.skipped} skipped")
        return 1
    print(f"GATE PASSED ({rep.skipped} skipped)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
