"""Tensor-level memory profiling for Engine generation.

Every tensor storage created while the profiler is active is attributed to a
category and tracked until it is freed. This works the same on CPU, MPS and
CUDA. Workspaces inside fused kernels (such as attention) and allocator overhead
are invisible at this level; the device-reported figures include them.
"""

from __future__ import annotations

import json
import resource
import sys
import weakref
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten

from nano_infer.engine import Engine

CATEGORIES = {
    "weights": "Model weights",
    "kv_cache": "KV cache",
    "activations": "Activations",
    "temporaries": "Temporary tensors",
    "logits": "Logits",
    "sampling": "Sampling",
}
_MISSING = object()


def format_bytes(size: float) -> str:
    for unit in ("B", "KiB", "MiB", "GiB"):
        if abs(size) < 1024 or unit == "GiB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    raise AssertionError("unreachable")


@dataclass(frozen=True)
class MemoryReport:
    device: str
    model_dtype: str
    # category -> {"at_peak", "peak", "allocated_total"} in bytes
    components: dict[str, dict[str, int]]
    # category -> {dtype name: bytes allocated with that dtype}
    dtypes: dict[str, dict[str, int]]
    peak_bytes: int
    peak_phase: str
    kv_cache: dict[str, int]
    tokens: dict[str, int]
    device_memory: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def format(self) -> str:
        tokens = self.tokens
        kv = self.kv_cache
        rows = [("Component", "Dtypes", "At peak", "Peak", "Allocated")]
        for key, label in CATEGORIES.items():
            values = self.components[key]
            dtypes = ", ".join(sorted(self.dtypes[key], key=self.dtypes[key].get, reverse=True)) or "-"
            rows.append(
                (
                    label,
                    dtypes,
                    format_bytes(values["at_peak"]),
                    format_bytes(values["peak"]),
                    format_bytes(values["allocated_total"]),
                )
            )
        rows.append(("Total (tracked)", "", format_bytes(self.peak_bytes), "", ""))
        widths = [max(len(row[i]) for row in rows) for i in range(5)]
        table = [
            "  " + row[0].ljust(widths[0]) + "  " + row[1].ljust(widths[1])
            + "".join("  " + cell.rjust(width) for cell, width in zip(row[2:], widths[2:]))
            for row in rows
        ]

        device_memory = " | ".join(
            f"{name.replace('_', ' ')} {format_bytes(value)}" for name, value in self.device_memory.items()
        )
        return "\n".join(
            [
                f"Memory report ({self.device})",
                f"  Precision        {self.model_dtype} (model dtype)",
                f"  Tokens           {tokens['generated']} generated, {tokens['prompt']} prompt, "
                f"{tokens['requests']} request(s), "
                f"{tokens['prefill_passes']} prefill + {tokens['decode_passes']} decode forward passes",
                "",
                *table,
                "",
                f"  Peak memory      {format_bytes(self.peak_bytes)} of tracked tensors (during {self.peak_phase})",
                f"  Peak KV cache    {format_bytes(kv['peak_allocated_bytes'])} allocated for "
                f"{kv['capacity_tokens']} tokens ({format_bytes(kv['bytes_per_token'])}/token), "
                f"{kv['peak_used_tokens']} tokens filled ({format_bytes(kv['peak_used_bytes'])})",
                f"  Device-reported  {device_memory or 'n/a'}",
            ]
        )

    def write(self, destination: str) -> None:
        """Write to stderr for "-", as JSON for a .json path, otherwise as text."""
        if destination == "-":
            print(self.format(), file=sys.stderr)
        elif destination.endswith(".json"):
            Path(destination).write_text(json.dumps(self.to_dict(), indent=2) + "\n")
        else:
            Path(destination).write_text(self.format() + "\n")


class _Record:
    __slots__ = ("category", "nbytes", "dtype", "finalizer")

    def __init__(self, category: str, nbytes: int, dtype: str, finalizer: weakref.finalize | None) -> None:
        self.category = category
        self.nbytes = nbytes
        self.dtype = dtype
        self.finalizer = finalizer


class _AllocationMode(TorchDispatchMode):
    def __init__(self, profiler: MemoryProfiler) -> None:
        super().__init__()
        self.profiler = profiler

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):  # noqa: ANN001
        output = func(*args, **(kwargs or {}))
        self.profiler._on_op((args, kwargs), output)
        return output


class MemoryProfiler:
    """Attribute the memory of an Engine's generation calls to model components.

    Use as a context manager around generation; ``report()`` summarizes what was seen.
    Tensors are attributed by where they are created: in ``make_cache`` (KV cache),
    as a sub-module output in the forward pass (activations), elsewhere in the
    forward pass (temporaries), as the model output or the engine's copy of it
    (logits), and anywhere else during generation (sampling and token ids).
    """

    def __init__(self, engine: Engine) -> None:
        self.engine = engine
        self._active = False
        self._mode: _AllocationMode | None = None
        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        self._patched: list[tuple[object, str, object]] = []
        self._reset()

    def _reset(self) -> None:
        self._live = dict.fromkeys(CATEGORIES, 0)
        self._peak = dict.fromkeys(CATEGORIES, 0)
        self._allocated = dict.fromkeys(CATEGORIES, 0)
        self._dtypes: dict[str, dict[str, int]] = {category: {} for category in CATEGORIES}
        self._records: dict[int, _Record] = {}
        self._contexts: list[str] = []
        self._phase = "idle"
        self._peak_total = 0
        self._peak_breakdown = dict.fromkeys(CATEGORIES, 0)
        self._peak_phase = "idle"
        self._tokens = dict.fromkeys(("requests", "prompt", "generated", "prefill_passes", "decode_passes"), 0)
        self._kv = dict.fromkeys(("capacity_tokens", "bytes_per_token", "peak_used_tokens", "peak_used_bytes"), 0)
        self._device_memory: dict[str, int] = {}
        self._mps_peak = 0

    def __enter__(self) -> MemoryProfiler:
        self.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.stop()

    @property
    def device(self) -> torch.device:
        parameter = next(self.engine.model.parameters(), None)
        return parameter.device if parameter is not None else torch.device("cpu")

    def start(self) -> None:
        """Begin a fresh profile. Statistics from earlier runs are discarded."""
        if self._active:
            raise RuntimeError("profiler is already running")
        self._reset()
        model = self.engine.model
        self._register_weights(model)

        self._handles.append(model.register_forward_pre_hook(self._before_forward, with_kwargs=True))
        self._handles.append(model.register_forward_hook(self._after_forward, always_call=True))
        for module in model.modules():
            if module is not model:
                self._handles.append(module.register_forward_hook(self._after_submodule))

        self._patch(self.engine, "generate_tokens", self._wrap_generate_tokens)
        self._patch(self.engine, "_prefill", lambda original: self._wrap_phase(original, "prefill"))
        self._patch(self.engine, "_decode", lambda original: self._wrap_phase(original, "decode"))
        self._patch(model, "make_cache", self._wrap_make_cache)

        device = self.device
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        elif device.type == "mps":
            self._mps_peak = torch.mps.current_allocated_memory()

        self._mode = _AllocationMode(self)
        self._mode.__enter__()
        self._active = True

    def stop(self) -> None:
        if not self._active:
            return
        assert self._mode is not None
        self._mode.__exit__(None, None, None)
        self._mode = None
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        for owner, name, previous in reversed(self._patched):
            if previous is _MISSING:
                delattr(owner, name)
            else:
                setattr(owner, name, previous)
        self._patched.clear()
        for record in self._records.values():
            if record.finalizer is not None:
                record.finalizer.detach()
        self._records.clear()
        self._device_memory = self._read_device_memory()
        self._active = False

    def report(self) -> MemoryReport:
        device_memory = self._read_device_memory() if self._active else self._device_memory
        weight_dtypes = self._dtypes["weights"]
        model_dtype = max(weight_dtypes, key=weight_dtypes.get) if weight_dtypes else "unknown"
        return MemoryReport(
            device=str(self.device),
            model_dtype=model_dtype,
            components={
                category: {
                    "at_peak": self._peak_breakdown[category],
                    "peak": self._peak[category],
                    "allocated_total": self._allocated[category],
                }
                for category in CATEGORIES
            },
            dtypes={category: dict(dtypes) for category, dtypes in self._dtypes.items()},
            peak_bytes=self._peak_total,
            peak_phase=self._peak_phase,
            kv_cache={"peak_allocated_bytes": self._peak["kv_cache"], **self._kv},
            tokens=dict(self._tokens),
            device_memory=device_memory,
        )

    def _patch(self, owner: object, name: str, wrap: Callable[[Any], Any]) -> None:
        self._patched.append((owner, name, owner.__dict__.get(name, _MISSING)))
        setattr(owner, name, wrap(getattr(owner, name)))

    @contextmanager
    def _context(self, category: str) -> Iterator[None]:
        self._contexts.append(category)
        try:
            yield
        finally:
            self._contexts.pop()

    def _wrap_generate_tokens(self, original: Callable[..., Iterator[int]]) -> Callable[..., Iterator[int]]:
        def generate_tokens(input_ids: Sequence[int], *args: Any, **kwargs: Any) -> Iterator[int]:
            input_ids = list(input_ids)
            tokens = original(input_ids, *args, **kwargs)
            counted = False
            while True:
                # Only attribute work done inside the generator, not by the caller between tokens.
                self._phase = "sampling"
                try:
                    with self._context("sampling"):
                        token = next(tokens)
                    done = False
                except StopIteration:
                    done = True
                finally:
                    self._phase = "idle"
                # Counted after the first step succeeds, so rejected requests are not included.
                if not counted:
                    counted = True
                    self._tokens["requests"] += 1
                    self._tokens["prompt"] += len(input_ids)
                if done:
                    return
                self._tokens["generated"] += 1
                yield token

        return generate_tokens

    def _wrap_phase(self, original: Callable[..., torch.Tensor], phase: str) -> Callable[..., torch.Tensor]:
        def run(*args: Any, **kwargs: Any) -> torch.Tensor:
            previous = self._phase
            self._phase = phase
            try:
                with self._context("logits"):
                    return original(*args, **kwargs)
            finally:
                self._phase = previous

        return run

    def _wrap_make_cache(self, original: Callable[..., Any]) -> Callable[..., Any]:
        def make_cache(*args: Any, **kwargs: Any) -> Any:
            with self._context("kv_cache"):
                cache = original(*args, **kwargs)
            capacity = cache.max_seq_len
            if capacity:
                self._kv["capacity_tokens"] = max(self._kv["capacity_tokens"], capacity)
                self._kv["bytes_per_token"] = (cache.k.nbytes + cache.v.nbytes) // capacity
            return cache

        return make_cache

    def _before_forward(self, module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        input_ids = args[0] if args else kwargs["input_ids"]
        cache = args[1] if len(args) > 1 else kwargs.get("cache")
        start_pos = args[2] if len(args) > 2 else kwargs.get("start_pos", 0)
        self._tokens["decode_passes" if self._phase == "decode" else "prefill_passes"] += 1
        if cache is not None:
            used = start_pos + input_ids.shape[1]
            bytes_per_token = (cache.k.nbytes + cache.v.nbytes) // cache.max_seq_len
            if used > self._kv["peak_used_tokens"]:
                self._kv["peak_used_tokens"] = used
                self._kv["peak_used_bytes"] = used * bytes_per_token
        self._contexts.append("temporaries")

    def _after_forward(self, module: nn.Module, args: tuple[Any, ...], output: Any) -> None:
        self._contexts.pop()
        self._reclassify(output, "logits", ("temporaries", "activations"))

    def _after_submodule(self, module: nn.Module, args: tuple[Any, ...], output: Any) -> None:
        self._reclassify(output, "activations", ("temporaries",))

    def _register_weights(self, model: nn.Module) -> None:
        for tensor in [*model.parameters(), *model.buffers()]:
            storage = tensor.untyped_storage()
            if id(storage) in self._records:
                continue  # tied weights share storage
            self._add(id(storage), _Record("weights", storage.nbytes(), _dtype_name(tensor), None))

    def _on_op(self, inputs: Any, output: Any) -> None:
        if not self._contexts:
            return
        category = self._contexts[-1]
        input_storages = {
            id(tensor.untyped_storage()) for tensor in tree_flatten(inputs)[0] if isinstance(tensor, torch.Tensor)
        }
        for tensor in tree_flatten(output)[0]:
            if not isinstance(tensor, torch.Tensor) or tensor.device.type == "meta":
                continue
            storage = tensor.untyped_storage()
            key = id(storage)
            if key in input_storages or key in self._records or storage.nbytes() == 0:
                continue  # views, in-place results and already-tracked memory
            finalizer = weakref.finalize(storage, self._free, key)
            finalizer.atexit = False
            self._add(key, _Record(category, storage.nbytes(), _dtype_name(tensor), finalizer))
        if self.device.type == "mps":
            self._mps_peak = max(self._mps_peak, torch.mps.current_allocated_memory())

    def _add(self, key: int, record: _Record) -> None:
        self._records[key] = record
        category = record.category
        self._allocated[category] += record.nbytes
        self._dtypes[category][record.dtype] = self._dtypes[category].get(record.dtype, 0) + record.nbytes
        self._grow(category, record.nbytes)
        total = sum(self._live.values())
        if total > self._peak_total:
            self._peak_total = total
            self._peak_breakdown = dict(self._live)
            self._peak_phase = self._phase

    def _grow(self, category: str, nbytes: int) -> None:
        self._live[category] += nbytes
        self._peak[category] = max(self._peak[category], self._live[category])

    def _free(self, key: int) -> None:
        record = self._records.pop(key, None)
        if record is not None:
            self._live[record.category] -= record.nbytes

    def _reclassify(self, output: Any, category: str, sources: tuple[str, ...]) -> None:
        for tensor in tree_flatten(output)[0]:
            if not isinstance(tensor, torch.Tensor):
                continue
            record = self._records.get(id(tensor.untyped_storage()))
            if record is None or record.category not in sources:
                continue
            source = record.category
            self._live[source] -= record.nbytes
            self._allocated[source] -= record.nbytes
            self._dtypes[source][record.dtype] -= record.nbytes
            if not self._dtypes[source][record.dtype]:
                del self._dtypes[source][record.dtype]
            record.category = category
            self._allocated[category] += record.nbytes
            self._dtypes[category][record.dtype] = self._dtypes[category].get(record.dtype, 0) + record.nbytes
            self._grow(category, record.nbytes)

    def _read_device_memory(self) -> dict[str, int]:
        device = self.device
        if device.type == "cuda":
            return {
                "allocated_peak": torch.cuda.max_memory_allocated(device),
                "reserved_peak": torch.cuda.max_memory_reserved(device),
            }
        if device.type == "mps":
            return {"allocated_peak": self._mps_peak, "driver_allocated": torch.mps.driver_allocated_memory()}
        peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # ru_maxrss is in bytes on macOS and kilobytes on Linux; it covers the whole process lifetime.
        return {"process_peak_rss": peak_rss if sys.platform == "darwin" else peak_rss * 1024}


def _dtype_name(tensor: torch.Tensor) -> str:
    return str(tensor.dtype).removeprefix("torch.")
