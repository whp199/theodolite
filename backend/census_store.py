"""Transparent, lossless, O(1)-seekable Zstandard storage for census rollout JSONL files (`backend/census_store.py`).

A whole layer's census rollout file (`L45-break_rel.jsonl`, `L59-match_things.jsonl`, ...) is 2.6-5.4 GB uncompressed,
while its summary ranking (`*.units.jsonl`, ~30 MB) is left uncompressed so layer lists and searches load instantly.
Compressing each rollout file as a sequence of independent standard Zstandard frames (~256 lines per frame) yields:
- a 100% standard `.jsonl.zst` file readable by `zstd -t` / `zstd -dc` and byte-for-byte SHA-256 identical to the
  original `.jsonl`;
- a tiny sidecar index (`<run>.jsonl.zst.idx`, ~0.5 MB) recording every frame's compressed byte range, uncompressed
  size, row range, neuron span, per-unit (`neurons`, `controls`, `baselines`) frame lists, and the original file's
  `original_sha256`, `original_bytes`, and `line_count`;
- O(1) per-neuron (`read_unit_records`) and O(log F) per-row (`read_rows_by_indices`) lookup by seeking to and
  decompressing only the 1-3 frames holding that unit (~1-3 ms via `libzstd` C bindings, with automatic fallback to
  the `zstandard` package or `zstd` CLI if `libzstd` is unavailable);
- graceful streaming fallback when `.jsonl.zst.idx` is absent, and 100% backwards compatibility with uncompressed
  `.jsonl` files (including callers that pass `.../L45-break_rel.jsonl` when only `.../L45-break_rel.jsonl.zst`
  exists on disk).
"""

from __future__ import annotations

import bisect
import collections
import ctypes
import ctypes.util
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np

PathLike = Union[str, Path]

JSONL_SUFFIX = ".jsonl"
ZST_SUFFIX = ".jsonl.zst"
IDX_SUFFIX = ".idx"
INDEX_VERSION = 1
INDEX_FORMAT = "theodolite-census-zst-idx-v1"
DEFAULT_LINES_PER_FRAME = 256
DEFAULT_LEVEL = 3

_KINDS = ("baseline", "neuron", "random")
_ROW_KIND = re.compile(rb'"kind":\s*"(\w+)"')
_ROW_NEURON = re.compile(rb'"neuron":\s*(-?\d+)')

_ZSTD_CONTENTSIZE_UNKNOWN = (1 << 64) - 1
_ZSTD_CONTENTSIZE_ERROR = (1 << 64) - 2


# --------------------------------------------------------------------------------------------------- path helpers


def is_zst_path(path: PathLike) -> bool:
    """True when `path` names a Zstandard-compressed rollout (`.jsonl.zst` or `.zst`)."""
    s = str(path)
    return s.endswith(ZST_SUFFIX) or s.endswith(".zst")


def run_stem(path: PathLike) -> str:
    """Strip `.jsonl.zst` or `.jsonl` from a census run path, leaving the common prefix shared by its sidecars."""
    s = str(path)
    if s.endswith(ZST_SUFFIX):
        return s[: -len(ZST_SUFFIX)]
    if s.endswith(JSONL_SUFFIX):
        return s[: -len(JSONL_SUFFIX)]
    return s


def idx_path_of(zst_path: PathLike) -> Path:
    """Sidecar seek index path beside a `.jsonl.zst` file (`<run>.jsonl.zst.idx`)."""
    s = str(zst_path)
    if s.endswith(".zst"):
        return Path(s + IDX_SUFFIX)
    return Path(run_stem(s) + ZST_SUFFIX + IDX_SUFFIX)


def resolve_rollout_path(path_or_stem: PathLike, *, prefer_compressed: bool = False) -> Path:
    """Resolve a rollout path or stem transparently across uncompressed `.jsonl` and compressed `.jsonl.zst`.

    Rules:
    - If the caller explicitly passes `...jsonl.zst` and that file exists, return it (only falling back to `.jsonl`
      if the `.zst` does not exist).
    - If the caller passes `...jsonl`, prefer `.jsonl` when present (unless `prefer_compressed=True` and `.jsonl.zst`
      exists), else transparently resolve to `...jsonl.zst` if present.
    - If the caller passes a bare stem (no `.jsonl` / `.jsonl.zst`), prefer `.jsonl` (or `.jsonl.zst` when
      `prefer_compressed=True`) if present, falling back to the other format.
    - Non-rollout files (e.g. `*.units.jsonl`, `*.canary.jsonl`) resolve to themselves when present.
    """
    p = Path(path_or_stem)
    s = str(p)
    if s.endswith(ZST_SUFFIX):
        zst = p
        raw = Path(s[: -len(".zst")])
        if zst.exists():
            return zst
        if raw.exists():
            return raw
        return p
    if s.endswith(JSONL_SUFFIX):
        raw = p
        zst = Path(s + ".zst")
        if prefer_compressed:
            if zst.exists():
                return zst
            if raw.exists():
                return raw
            return p
        if raw.exists():
            return raw
        if zst.exists():
            return zst
        return p
    if p.exists() and p.is_file():
        return p
    raw = Path(s + JSONL_SUFFIX)
    zst = Path(s + ZST_SUFFIX)
    first, second = (zst, raw) if prefer_compressed else (raw, zst)
    if first.exists():
        return first
    if second.exists():
        return second
    return p


def file_stamp(path: PathLike) -> List[int]:
    """`[st_size, st_mtime_ns]` for cache validation."""
    st = Path(path).stat()
    return [int(st.st_size), int(st.st_mtime_ns)]


def rollout_uncompressed_size(path: PathLike) -> int:
    """Original uncompressed byte size of a rollout file (from `.idx` when compressed, else `stat().st_size`)."""
    resolved = resolve_rollout_path(path)
    if is_zst_path(resolved):
        idx = load_zst_index(resolved)
        if idx is not None and idx.original_bytes >= 0:
            return int(idx.original_bytes)
    return int(resolved.stat().st_size)


# --------------------------------------------------------------------------------------------- Zstandard backends


class _ZSTDInBuffer(ctypes.Structure):
    _fields_ = [("src", ctypes.c_void_p), ("size", ctypes.c_size_t), ("pos", ctypes.c_size_t)]


class _ZSTDOutBuffer(ctypes.Structure):
    _fields_ = [("dst", ctypes.c_void_p), ("size", ctypes.c_size_t), ("pos", ctypes.c_size_t)]


class _OwnedCtx:
    """RAII wrapper for native libzstd CCtx/DCtx/DStream stored per-thread."""

    def __init__(self, ptr: Any, free_fn: Any) -> None:
        self.ptr = ptr
        self._free_fn = free_fn

    def __del__(self) -> None:
        ptr = getattr(self, "ptr", None)
        if ptr:
            try:
                self._free_fn(ptr)
            except Exception:  # noqa: BLE001
                pass
            self.ptr = None


class _LibZstdBackend:
    """Direct ctypes bindings to system `libzstd` (pure C speed, zero subprocess overhead, GIL-releasing)."""

    name = "libzstd"

    def __init__(self) -> None:
        candidates = []
        found = ctypes.util.find_library("zstd")
        if found:
            candidates.append(found)
        candidates.extend([
            "libzstd.so.1",
            "/usr/lib64/libzstd.so.1",
            "/usr/lib/x86_64-linux-gnu/libzstd.so.1",
            "/usr/lib/aarch64-linux-gnu/libzstd.so.1",
            "libzstd.dylib",
        ])
        lib = None
        for cand in candidates:
            try:
                lib = ctypes.CDLL(cand)
                break
            except OSError:
                continue
        if lib is None:
            raise OSError("libzstd shared library not found")
        self._lib = lib
        self._tls = threading.local()

        # Bind required symbols and verify they exist
        lib.ZSTD_isError.argtypes = [ctypes.c_size_t]
        lib.ZSTD_isError.restype = ctypes.c_uint
        lib.ZSTD_getErrorName.argtypes = [ctypes.c_size_t]
        lib.ZSTD_getErrorName.restype = ctypes.c_char_p

        lib.ZSTD_compressBound.argtypes = [ctypes.c_size_t]
        lib.ZSTD_compressBound.restype = ctypes.c_size_t
        lib.ZSTD_createCCtx.argtypes = []
        lib.ZSTD_createCCtx.restype = ctypes.c_void_p
        lib.ZSTD_freeCCtx.argtypes = [ctypes.c_void_p]
        lib.ZSTD_freeCCtx.restype = ctypes.c_size_t
        lib.ZSTD_compressCCtx.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
        ]
        lib.ZSTD_compressCCtx.restype = ctypes.c_size_t

        lib.ZSTD_createDCtx.argtypes = []
        lib.ZSTD_createDCtx.restype = ctypes.c_void_p
        lib.ZSTD_freeDCtx.argtypes = [ctypes.c_void_p]
        lib.ZSTD_freeDCtx.restype = ctypes.c_size_t
        lib.ZSTD_decompressDCtx.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_size_t,
        ]
        lib.ZSTD_decompressDCtx.restype = ctypes.c_size_t
        lib.ZSTD_getFrameContentSize.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        lib.ZSTD_getFrameContentSize.restype = ctypes.c_ulonglong

        lib.ZSTD_createDStream.argtypes = []
        lib.ZSTD_createDStream.restype = ctypes.c_void_p
        lib.ZSTD_freeDStream.argtypes = [ctypes.c_void_p]
        lib.ZSTD_freeDStream.restype = ctypes.c_size_t
        lib.ZSTD_initDStream.argtypes = [ctypes.c_void_p]
        lib.ZSTD_initDStream.restype = ctypes.c_size_t
        lib.ZSTD_decompressStream.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_ZSTDOutBuffer),
            ctypes.POINTER(_ZSTDInBuffer),
        ]
        lib.ZSTD_decompressStream.restype = ctypes.c_size_t
        lib.ZSTD_DStreamInSize.argtypes = []
        lib.ZSTD_DStreamInSize.restype = ctypes.c_size_t
        lib.ZSTD_DStreamOutSize.argtypes = []
        lib.ZSTD_DStreamOutSize.restype = ctypes.c_size_t

    def _check(self, code: int, what: str) -> int:
        if self._lib.ZSTD_isError(code):
            msg = self._lib.ZSTD_getErrorName(code)
            raise RuntimeError(f"libzstd {what} failed: {msg.decode('utf-8', errors='replace') if msg else code}")
        return code

    def _cctx(self) -> Any:
        owned = getattr(self._tls, "cctx", None)
        if owned is None or not owned.ptr:
            ptr = self._lib.ZSTD_createCCtx()
            if not ptr:
                raise MemoryError("ZSTD_createCCtx returned NULL")
            owned = _OwnedCtx(ptr, self._lib.ZSTD_freeCCtx)
            self._tls.cctx = owned
        return owned.ptr

    def _dctx(self) -> Any:
        owned = getattr(self._tls, "dctx", None)
        if owned is None or not owned.ptr:
            ptr = self._lib.ZSTD_createDCtx()
            if not ptr:
                raise MemoryError("ZSTD_createDCtx returned NULL")
            owned = _OwnedCtx(ptr, self._lib.ZSTD_freeDCtx)
            self._tls.dctx = owned
        return owned.ptr

    def compress_frame(self, data: bytes, level: int = DEFAULT_LEVEL) -> bytes:
        n = len(data)
        bound = int(self._lib.ZSTD_compressBound(n))
        dst = ctypes.create_string_buffer(max(bound, 16))
        src_buf = (ctypes.c_char * max(n, 1)).from_buffer_copy(data) if n else ctypes.create_string_buffer(1)
        written = self._check(
            int(self._lib.ZSTD_compressCCtx(self._cctx(), dst, bound, src_buf, n, int(level))),
            "compressCCtx",
        )
        return dst.raw[:written]

    def decompress_frame(self, data: bytes, expected_size: Optional[int] = None) -> bytes:
        n = len(data)
        if n == 0:
            return b""
        src_buf = (ctypes.c_char * n).from_buffer_copy(data)
        if expected_size is None:
            fcs = int(self._lib.ZSTD_getFrameContentSize(src_buf, n))
            if fcs == _ZSTD_CONTENTSIZE_ERROR:
                raise RuntimeError("libzstd: invalid zstd frame header")
            if fcs != _ZSTD_CONTENTSIZE_UNKNOWN:
                expected_size = fcs
        if expected_size is not None:
            if expected_size == 0:
                dst = ctypes.create_string_buffer(1)
                written = self._check(
                    int(self._lib.ZSTD_decompressDCtx(self._dctx(), dst, 0, src_buf, n)),
                    "decompressDCtx",
                )
                return b"" if written == 0 else dst.raw[:written]
            dst = ctypes.create_string_buffer(expected_size)
            written = self._check(
                int(self._lib.ZSTD_decompressDCtx(self._dctx(), dst, expected_size, src_buf, n)),
                "decompressDCtx",
            )
            if written != expected_size:
                raise RuntimeError(f"libzstd frame size mismatch: expected {expected_size}, got {written}")
            return dst.raw[:written]
        # Unknown content size: fall back to streaming single frame in memory
        return b"".join(self.iter_decompress_bytes(data))

    def iter_decompress_bytes(self, data: bytes) -> Iterator[bytes]:
        dstream = self._lib.ZSTD_createDStream()
        if not dstream:
            raise MemoryError("ZSTD_createDStream returned NULL")
        try:
            self._check(int(self._lib.ZSTD_initDStream(dstream)), "initDStream")
            out_cap = max(int(self._lib.ZSTD_DStreamOutSize()), 1 << 18)
            out_arr = ctypes.create_string_buffer(out_cap)
            src_buf = (ctypes.c_char * max(len(data), 1)).from_buffer_copy(data) if data else ctypes.create_string_buffer(1)
            in_b = _ZSTDInBuffer(ctypes.cast(src_buf, ctypes.c_void_p), len(data), 0)
            while in_b.pos < in_b.size:
                out_b = _ZSTDOutBuffer(ctypes.cast(out_arr, ctypes.c_void_p), out_cap, 0)
                ret = self._check(
                    int(self._lib.ZSTD_decompressStream(dstream, ctypes.byref(out_b), ctypes.byref(in_b))),
                    "decompressStream",
                )
                if out_b.pos:
                    yield out_arr.raw[: out_b.pos]
                if ret == 0 and in_b.pos < in_b.size:
                    continue
        finally:
            self._lib.ZSTD_freeDStream(dstream)

    def iter_decompressed_chunks(self, path: Path, chunk_size: int = 1 << 20) -> Iterator[bytes]:
        dstream = self._lib.ZSTD_createDStream()
        if not dstream:
            raise MemoryError("ZSTD_createDStream returned NULL")
        try:
            self._check(int(self._lib.ZSTD_initDStream(dstream)), "initDStream")
            in_cap = max(int(self._lib.ZSTD_DStreamInSize()), min(chunk_size, 1 << 20))
            out_cap = max(int(self._lib.ZSTD_DStreamOutSize()), min(chunk_size, 1 << 20))
            out_arr = ctypes.create_string_buffer(out_cap)
            last_ret = 0
            any_bytes = False
            with open(path, "rb") as f:
                while True:
                    chunk = f.read(in_cap)
                    if not chunk:
                        break
                    any_bytes = True
                    src_buf = (ctypes.c_char * len(chunk)).from_buffer_copy(chunk)
                    in_b = _ZSTDInBuffer(ctypes.cast(src_buf, ctypes.c_void_p), len(chunk), 0)
                    while in_b.pos < in_b.size:
                        out_b = _ZSTDOutBuffer(ctypes.cast(out_arr, ctypes.c_void_p), out_cap, 0)
                        last_ret = self._check(
                            int(self._lib.ZSTD_decompressStream(dstream, ctypes.byref(out_b), ctypes.byref(in_b))),
                            "decompressStream",
                        )
                        if out_b.pos:
                            yield out_arr.raw[: out_b.pos]
            if any_bytes and last_ret != 0:
                raise RuntimeError(f"Truncated zstd stream in {path} (decoder expected {last_ret} more bytes)")
        finally:
            self._lib.ZSTD_freeDStream(dstream)


class _ZstandardPkgBackend:
    """Fallback backend using PyPI `zstandard` if installed."""

    name = "zstandard"

    def __init__(self) -> None:
        import zstandard as zstd  # type: ignore[import-not-found]

        self._zstd = zstd

    def compress_frame(self, data: bytes, level: int = DEFAULT_LEVEL) -> bytes:
        cctx = self._zstd.ZstdCompressor(level=int(level), write_content_size=True)
        return cctx.compress(data)

    def decompress_frame(self, data: bytes, expected_size: Optional[int] = None) -> bytes:
        dctx = self._zstd.ZstdDecompressor()
        out = dctx.decompress(data, max_output_size=expected_size or 0)
        if expected_size is not None and len(out) != expected_size:
            raise RuntimeError(f"zstandard frame size mismatch: expected {expected_size}, got {len(out)}")
        return out

    def iter_decompressed_chunks(self, path: Path, chunk_size: int = 1 << 20) -> Iterator[bytes]:
        dctx = self._zstd.ZstdDecompressor()
        with open(path, "rb") as f:
            with dctx.stream_reader(f, read_across_frames=True) as reader:
                while True:
                    chunk = reader.read(chunk_size)
                    if not chunk:
                        break
                    yield chunk


class _ZstdCliBackend:
    """Pure-stdlib fallback backend invoking the system `zstd` CLI."""

    name = "zstd-cli"

    def __init__(self) -> None:
        exe = shutil.which("zstd")
        if not exe:
            raise FileNotFoundError("zstd CLI not found on PATH")
        self._exe = exe

    def compress_frame(self, data: bytes, level: int = DEFAULT_LEVEL) -> bytes:
        proc = subprocess.run(
            [self._exe, "-q", "-c", f"-{int(level)}", f"--stream-size={len(data)}"],
            input=data,
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"zstd compress failed ({proc.returncode}): {proc.stderr.decode(errors='replace')}")
        return proc.stdout

    def decompress_frame(self, data: bytes, expected_size: Optional[int] = None) -> bytes:
        proc = subprocess.run(
            [self._exe, "-q", "-d", "-c"],
            input=data,
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"zstd decompress failed ({proc.returncode}): {proc.stderr.decode(errors='replace')}")
        if expected_size is not None and len(proc.stdout) != expected_size:
            raise RuntimeError(f"zstd frame size mismatch: expected {expected_size}, got {len(proc.stdout)}")
        return proc.stdout

    def iter_decompressed_chunks(self, path: Path, chunk_size: int = 1 << 20) -> Iterator[bytes]:
        proc = subprocess.Popen(
            [self._exe, "-q", "-d", "-c", str(path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert proc.stdout is not None and proc.stderr is not None
        try:
            while True:
                chunk = proc.stdout.read(chunk_size)
                if not chunk:
                    break
                yield chunk
            err = proc.stderr.read()
            rc = proc.wait()
            if rc != 0:
                raise RuntimeError(f"zstd -dc failed ({rc}) on {path}: {err.decode(errors='replace')}")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()


_BACKEND: Any = None
_BACKEND_LOCK = threading.Lock()


def _get_backend() -> Any:
    global _BACKEND
    if _BACKEND is not None:
        return _BACKEND
    with _BACKEND_LOCK:
        if _BACKEND is not None:
            return _BACKEND
        errors: List[str] = []
        for cls in (_LibZstdBackend, _ZstandardPkgBackend, _ZstdCliBackend):
            try:
                _BACKEND = cls()
                return _BACKEND
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{cls.name}: {exc}")
        raise RuntimeError("No Zstandard backend available (" + "; ".join(errors) + ")")


def zstd_backend_name() -> str:
    """Name of the active Zstandard backend (`'libzstd'`, `'zstandard'`, or `'zstd-cli'`)."""
    return str(_get_backend().name)


def compress_frame(data: bytes, level: int = DEFAULT_LEVEL) -> bytes:
    """Compress `data` into one standard standalone Zstandard frame."""
    return _get_backend().compress_frame(data, level=int(level))


def decompress_frame(data: bytes, expected_size: Optional[int] = None) -> bytes:
    """Decompress one standard Zstandard frame."""
    return _get_backend().decompress_frame(data, expected_size=expected_size)


def iter_decompressed_chunks(path: PathLike, chunk_size: int = 1 << 20) -> Iterator[bytes]:
    """Stream raw uncompressed bytes from a standard (single- or multi-frame) `.zst` file."""
    return _get_backend().iter_decompressed_chunks(Path(path), chunk_size=chunk_size)


# --------------------------------------------------------------------------------------------- line streaming


def iter_jsonl_bytes(path: PathLike) -> Iterator[bytes]:
    """Stream exact raw byte lines (preserving `\\n`) transparently from `.jsonl` or `.jsonl.zst`."""
    resolved = resolve_rollout_path(path)
    if not is_zst_path(resolved):
        with open(resolved, "rb") as f:
            yield from f
        return
    buf = b""
    for chunk in iter_decompressed_chunks(resolved):
        if not chunk:
            continue
        data = buf + chunk
        parts = data.split(b"\n")
        buf = parts.pop()
        for part in parts:
            yield part + b"\n"
    if buf:
        yield buf


def iter_jsonl_lines(path: PathLike) -> Iterator[str]:
    """Stream UTF-8 lines transparently from `.jsonl` or `.jsonl.zst`, preserving trailing `\\n`."""
    resolved = resolve_rollout_path(path)
    if not is_zst_path(resolved):
        with open(resolved, "r", encoding="utf-8") as f:
            yield from f
        return
    # Splitting raw bytes on 0x0A ('\n') is UTF-8 boundary-safe because 0x0A never occurs inside a multi-byte sequence.
    for raw_line in iter_jsonl_bytes(resolved):
        yield raw_line.decode("utf-8")


# -------------------------------------------------------------------------------------------- header parsing


def _extract_kind_neuron(raw_line: bytes) -> Tuple[str, int]:
    """Extract `(kind, neuron)` from a JSONL line quickly without parsing the whole JSON object when possible."""
    km = _ROW_KIND.search(raw_line, 0, 4096)
    nm = _ROW_NEURON.search(raw_line, 0, 4096)
    if km is not None and nm is not None:
        k = km.group(1).decode("ascii", errors="ignore")
        if k in _KINDS:
            return k, int(nm.group(1))
    rec = json.loads(raw_line)
    kind = str(rec.get("kind", "neuron"))
    neuron = int(rec.get("neuron", -1))
    return kind, neuron


def _line_matches_unit(raw_line: bytes, kind: str, neuron_id: int) -> bool:
    """Fast check whether `raw_line` belongs to `(kind, neuron_id)`."""
    km = _ROW_KIND.search(raw_line, 0, 4096)
    nm = _ROW_NEURON.search(raw_line, 0, 4096)
    if km is not None and nm is not None:
        k = km.group(1).decode("ascii", errors="ignore")
        if k in _KINDS:
            return k == kind and int(nm.group(1)) == neuron_id
    rec = json.loads(raw_line)
    return str(rec.get("kind", "neuron")) == kind and int(rec.get("neuron", -1)) == neuron_id


# --------------------------------------------------------------------------------------------- seekable index


class ZstIndex:
    """In-memory handle to a `.jsonl.zst.idx` sidecar with a small thread-safe LRU of decompressed frames."""

    def __init__(self, zst_path: Path, idx_path: Path, data: Dict[str, Any], zst_stamp: List[int], idx_stamp: List[int]) -> None:
        self.path = Path(zst_path)
        self.idx_path = Path(idx_path)
        self.stamp = list(zst_stamp)
        self.idx_stamp = list(idx_stamp)
        self.version = int(data["version"])
        self.level = int(data.get("level", DEFAULT_LEVEL))
        self.lines_per_frame = int(data.get("lines_per_frame", DEFAULT_LINES_PER_FRAME))
        self.original_name = str(data.get("original_name", ""))
        self.original_bytes = int(data["original_bytes"])
        self.original_sha256 = str(data["original_sha256"])
        self.compressed_bytes = int(data["compressed_bytes"])
        self.line_count = int(data["line_count"])
        # Each frame: [zst_offset, compressed_len, uncompressed_len, first_row, row_count, first_neuron, last_neuron]
        self.frames: List[Tuple[int, int, int, int, int, Optional[int], Optional[int]]] = [
            (int(f[0]), int(f[1]), int(f[2]), int(f[3]), int(f[4]), f[5], f[6]) for f in data["frames"]
        ]
        self.frame_first_row: List[int] = [f[3] for f in self.frames]
        self.neurons: Dict[str, List[int]] = data.get("neurons") or {}
        self.controls: Dict[str, List[int]] = data.get("controls") or {}
        self.baselines: List[int] = [int(x) for x in (data.get("baselines") or [])]
        self.other_units: Dict[str, Dict[str, List[int]]] = data.get("other_units") or {}
        self._frame_lock = threading.Lock()
        self._frame_cache: "collections.OrderedDict[int, List[bytes]]" = collections.OrderedDict()
        self._frame_cache_max = 16

    def frames_for_unit(self, kind: str, neuron_id: int) -> List[int]:
        """Sorted list of frame indices containing any row for `(kind, neuron_id)`."""
        if kind == "neuron":
            return self.neurons.get(str(int(neuron_id)), [])
        if kind == "random":
            return self.controls.get(str(int(neuron_id)), [])
        if kind == "baseline":
            return self.baselines if int(neuron_id) == -1 else (self.other_units.get(kind, {}).get(str(int(neuron_id)), []))
        return self.other_units.get(kind, {}).get(str(int(neuron_id)), [])

    def frame_for_row(self, row_idx: int) -> int:
        """Frame index holding 0-based non-blank row `row_idx` (O(log F) binary search)."""
        if not 0 <= row_idx < self.line_count or not self.frames:
            raise IndexError(f"Row {row_idx} out of range (0..{self.line_count - 1})")
        pos = bisect.bisect_right(self.frame_first_row, row_idx) - 1
        while pos > 0 and self.frames[pos][4] == 0:
            pos -= 1
        f = self.frames[pos]
        if not (f[3] <= row_idx < f[3] + f[4]):
            raise IndexError(f"Row {row_idx} not covered by frame {pos} ({f[3]}..{f[3] + f[4]})")
        return pos

    def get_frame_lines(self, frame_idx: int) -> List[bytes]:
        """Decompress (or serve from LRU) the non-blank raw JSON lines inside frame `frame_idx`."""
        fidx = int(frame_idx)
        with self._frame_lock:
            hit = self._frame_cache.get(fidx)
            if hit is not None:
                self._frame_cache.move_to_end(fidx)
                return hit
        zst_off, comp_len, raw_len, _first_row, row_count, _fn, _ln = self.frames[fidx]
        with open(self.path, "rb") as f:
            f.seek(zst_off)
            comp = f.read(comp_len)
        if len(comp) != comp_len:
            raise RuntimeError(f"Short read on {self.path} frame {fidx}: expected {comp_len} bytes, got {len(comp)}")
        raw = decompress_frame(comp, expected_size=raw_len)
        lines = [part for part in raw.split(b"\n") if part.strip()]
        if len(lines) != row_count:
            raise RuntimeError(f"Frame {fidx} row count mismatch in {self.path}: expected {row_count}, got {len(lines)}")
        with self._frame_lock:
            self._frame_cache[fidx] = lines
            self._frame_cache.move_to_end(fidx)
            while len(self._frame_cache) > self._frame_cache_max:
                self._frame_cache.popitem(last=False)
        return lines


_INDEX_CACHE_LOCK = threading.Lock()
_INDEX_CACHE: "collections.OrderedDict[str, ZstIndex]" = collections.OrderedDict()
_INDEX_CACHE_MAX = 64


def clear_index_cache() -> None:
    """Clear cached `.jsonl.zst.idx` handles (useful for tests)."""
    with _INDEX_CACHE_LOCK:
        _INDEX_CACHE.clear()


def load_zst_index(zst_path: PathLike, idx_path: Optional[PathLike] = None) -> Optional[ZstIndex]:
    """Load and cache the `.jsonl.zst.idx` sidecar for `zst_path`; returns None if missing, corrupt, or stale."""
    zp = Path(zst_path)
    ip = Path(idx_path) if idx_path is not None else idx_path_of(zp)
    if not zp.exists() or not ip.exists():
        return None
    try:
        zst_stamp = file_stamp(zp)
        idx_stamp = file_stamp(ip)
    except OSError:
        return None
    key = f"{zp.resolve()}|{ip.resolve()}"
    with _INDEX_CACHE_LOCK:
        hit = _INDEX_CACHE.get(key)
        if hit is not None and hit.stamp == zst_stamp and hit.idx_stamp == idx_stamp:
            _INDEX_CACHE.move_to_end(key)
            return hit
    try:
        data = json.loads(ip.read_text(encoding="utf-8"))
        if (
            not isinstance(data, dict)
            or int(data.get("version", 0)) != INDEX_VERSION
            or data.get("format") != INDEX_FORMAT
            or int(data.get("compressed_bytes", -1)) != zst_stamp[0]
            or not isinstance(data.get("frames"), list)
        ):
            return None
        zidx = ZstIndex(zp, ip, data, zst_stamp, idx_stamp)
    except (OSError, ValueError, KeyError, TypeError):
        return None
    with _INDEX_CACHE_LOCK:
        _INDEX_CACHE[key] = zidx
        _INDEX_CACHE.move_to_end(key)
        while len(_INDEX_CACHE) > _INDEX_CACHE_MAX:
            _INDEX_CACHE.popitem(last=False)
    return zidx


def read_frame_lines(zst_path: PathLike, frame_idx: int, *, index: Optional[ZstIndex] = None) -> List[bytes]:
    """Read the non-blank JSON lines of a single compressed frame using `.jsonl.zst.idx`."""
    zp = resolve_rollout_path(zst_path, prefer_compressed=True)
    idx = index if index is not None else load_zst_index(zp)
    if idx is None:
        raise FileNotFoundError(f"No valid seekable index found for {zp}")
    return idx.get_frame_lines(frame_idx)


# ---------------------------------------------------------------------------------- O(1) unit & row lookup


def _read_uncompressed_unit_via_rows_npz(jsonl_path: Path, kind: str, neuron_id: int) -> Optional[List[Dict[str, Any]]]:
    """Use an existing fresh `<run>.rows.npz` byte-offset index for O(1) lookup on uncompressed `.jsonl`."""
    if kind not in _KINDS:
        return None
    npz_path = Path(run_stem(jsonl_path) + ".rows.npz")
    if not npz_path.exists():
        return None
    try:
        stamp = file_stamp(jsonl_path)
        with np.load(npz_path) as z:
            if int(z["version"]) != 1 or [int(x) for x in z["stamp"]] != stamp:
                return None
            starts = z["start"]
            lengths = z["length"]
            kinds = z["kind"]
            neurons = z["neuron"]
    except Exception:  # noqa: BLE001
        return None
    k_idx = _KINDS.index(kind)
    matches = np.flatnonzero((kinds == k_idx) & (neurons == int(neuron_id)))
    if not len(matches):
        return []
    out: List[Dict[str, Any]] = []
    with open(jsonl_path, "rb") as f:
        for i in matches:
            f.seek(int(starts[i]))
            out.append(json.loads(f.read(int(lengths[i]))))
    return out


def read_unit_records(
    path: PathLike,
    neuron_id: int,
    kind: str = "neuron",
    *,
    index: Optional[ZstIndex] = None,
) -> List[Dict[str, Any]]:
    """Read all rollout JSON records for `(kind, neuron_id)` in file order.

    - For `.jsonl.zst` with `.jsonl.zst.idx`: O(1) frame lookup, decompressing only the 1-3 frames containing that unit.
    - For `.jsonl.zst` without `.jsonl.zst.idx`: graceful streaming fallback.
    - For uncompressed `.jsonl`: O(1) seek via `<run>.rows.npz` when present and fresh, else fast byte-filtered scan.
    """
    resolved = resolve_rollout_path(path)
    nid = int(neuron_id)
    if is_zst_path(resolved):
        zidx = index if index is not None else load_zst_index(resolved)
        if zidx is not None:
            frame_ids = zidx.frames_for_unit(kind, nid)
            if not frame_ids:
                return []
            out: List[Dict[str, Any]] = []
            for fidx in frame_ids:
                for line in zidx.get_frame_lines(fidx):
                    if _line_matches_unit(line, kind, nid):
                        out.append(json.loads(line))
            return out
        # Graceful fallback when `.idx` is absent or invalid
        out = []
        for raw_line in iter_jsonl_bytes(resolved):
            if not raw_line.strip():
                continue
            if _line_matches_unit(raw_line, kind, nid):
                out.append(json.loads(raw_line))
        return out

    # Uncompressed `.jsonl`: preserve O(1) byte-offset indexing when `.rows.npz` is present
    indexed = _read_uncompressed_unit_via_rows_npz(resolved, kind, nid)
    if indexed is not None:
        return indexed
    out = []
    with open(resolved, "rb") as f:
        for raw_line in f:
            if not raw_line.strip():
                continue
            if _line_matches_unit(raw_line, kind, nid):
                out.append(json.loads(raw_line))
    return out


def unit_row_indices(
    zst_path: PathLike,
    kind: str,
    neuron_id: int,
    *,
    index: Optional[ZstIndex] = None,
) -> List[int]:
    """Exact 0-based file-order row indices for `(kind, neuron_id)` in a `.jsonl.zst` with `.idx`."""
    zp = resolve_rollout_path(zst_path, prefer_compressed=True)
    zidx = index if index is not None else load_zst_index(zp)
    if zidx is None:
        raise FileNotFoundError(f"No valid seekable index found for {zp}")
    nid = int(neuron_id)
    frame_ids = zidx.frames_for_unit(kind, nid)
    if not frame_ids:
        return []
    out: List[int] = []
    for fidx in frame_ids:
        first_row = zidx.frames[fidx][3]
        for offset, line in enumerate(zidx.get_frame_lines(fidx)):
            if _line_matches_unit(line, kind, nid):
                out.append(first_row + offset)
    return out


def read_rows_by_indices(
    path: PathLike,
    row_indices: Sequence[int],
    *,
    index: Optional[ZstIndex] = None,
) -> List[Dict[str, Any]]:
    """Read specific 0-based non-blank rows in the exact order asked."""
    if not row_indices:
        return []
    resolved = resolve_rollout_path(path)
    req = [int(i) for i in row_indices]
    if is_zst_path(resolved):
        zidx = index if index is not None else load_zst_index(resolved)
        if zidx is not None:
            # Group by frame so each distinct frame is fetched once, while preserving output order
            out: List[Optional[Dict[str, Any]]] = [None] * len(req)
            by_frame: Dict[int, List[Tuple[int, int]]] = collections.defaultdict(list)
            for out_pos, row_idx in enumerate(req):
                fidx = zidx.frame_for_row(row_idx)
                by_frame[fidx].append((out_pos, row_idx))
            for fidx, items in by_frame.items():
                first_row = zidx.frames[fidx][3]
                lines = zidx.get_frame_lines(fidx)
                for out_pos, row_idx in items:
                    out[out_pos] = json.loads(lines[row_idx - first_row])
            return [r for r in out if r is not None]
    # Streaming fallback (uncompressed without index, or compressed without `.idx`)
    want = set(req)
    max_row = max(want)
    found: Dict[int, Dict[str, Any]] = {}
    row_no = 0
    for raw_line in iter_jsonl_bytes(resolved):
        if not raw_line.strip():
            continue
        if row_no in want:
            found[row_no] = json.loads(raw_line)
            if len(found) == len(want):
                break
        if row_no >= max_row:
            break
        row_no += 1
    missing = [i for i in req if i not in found]
    if missing:
        raise IndexError(f"Row index out of range in {resolved}: {missing[:5]}")
    return [found[i] for i in req]


def read_row_by_index(path: PathLike, row_idx: int, *, index: Optional[ZstIndex] = None) -> Dict[str, Any]:
    """Read a single 0-based non-blank row."""
    return read_rows_by_indices(path, [int(row_idx)], index=index)[0]


# ---------------------------------------------------------------------------- compression & verification


def _atomic_tmp_path(dst: Path) -> Path:
    return dst.with_name(f"{dst.name}.{os.getpid()}.{threading.get_ident()}.tmp")


def _unlink_quiet(path: Path) -> None:
    try:
        path.unlink()
    except OSError:
        pass


def compress_jsonl_seekable(
    src_jsonl: PathLike,
    dst_zst: Optional[PathLike] = None,
    idx_path: Optional[PathLike] = None,
    *,
    lines_per_frame: int = DEFAULT_LINES_PER_FRAME,
    level: int = DEFAULT_LEVEL,
    preserve_mtime: bool = True,
) -> Dict[str, Any]:
    """Losslessly compress `src_jsonl` into seekable multi-frame `.jsonl.zst` + `.jsonl.zst.idx` atomically.

    Every frame is a standard Zstandard frame covering up to `lines_per_frame` consecutive raw lines of `src_jsonl`,
    so the concatenated `.jsonl.zst` is 100% compatible with `zstd -t` / `zstd -dc` and preserves exact byte-for-byte
    SHA-256 identity. Both output files are written to temporary files and renamed atomically via `os.replace`.
    """
    src = Path(src_jsonl)
    if not src.is_file():
        raise FileNotFoundError(f"Source rollout file not found: {src}")
    if int(lines_per_frame) < 1:
        raise ValueError(f"lines_per_frame must be >= 1, got {lines_per_frame}")
    dst = Path(dst_zst) if dst_zst is not None else Path(str(src) + ".zst")
    idx = Path(idx_path) if idx_path is not None else idx_path_of(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    idx.parent.mkdir(parents=True, exist_ok=True)

    src_stat = src.stat()
    dst_tmp = _atomic_tmp_path(dst)
    idx_tmp = _atomic_tmp_path(idx)

    t0 = time.perf_counter()
    sha = hashlib.sha256()
    original_bytes = 0
    compressed_bytes = 0
    total_rows = 0
    frames: List[List[Any]] = []
    neurons: Dict[str, List[int]] = {}
    controls: Dict[str, List[int]] = {}
    baselines: List[int] = []
    other_units: Dict[str, Dict[str, List[int]]] = {}

    lpf = int(lines_per_frame)
    lvl = int(level)

    def _add_unit(kind: str, nid: int, fidx: int) -> None:
        if kind == "neuron":
            lst = neurons.setdefault(str(nid), [])
            if not lst or lst[-1] != fidx:
                lst.append(fidx)
        elif kind == "random":
            lst = controls.setdefault(str(nid), [])
            if not lst or lst[-1] != fidx:
                lst.append(fidx)
        elif kind == "baseline" and nid == -1:
            if not baselines or baselines[-1] != fidx:
                baselines.append(fidx)
        else:
            km = other_units.setdefault(kind, {})
            lst = km.setdefault(str(nid), [])
            if not lst or lst[-1] != fidx:
                lst.append(fidx)

    def _flush_frame(fout: Any, buf: List[bytes], frame_first_row: int, frame_row_count: int,
                     first_neuron: Optional[int], last_neuron: Optional[int]) -> None:
        nonlocal compressed_bytes
        raw = b"".join(buf)
        comp = compress_frame(raw, level=lvl)
        zst_off = compressed_bytes
        fout.write(comp)
        compressed_bytes += len(comp)
        frames.append([zst_off, len(comp), len(raw), frame_first_row, frame_row_count, first_neuron, last_neuron])

    try:
        with open(src, "rb") as fin, open(dst_tmp, "wb") as fout:
            buf: List[bytes] = []
            frame_first_row = 0
            frame_row_count = 0
            first_neuron: Optional[int] = None
            last_neuron: Optional[int] = None
            frame_idx = 0

            while True:
                raw_line = fin.readline()
                if not raw_line:
                    break
                sha.update(raw_line)
                original_bytes += len(raw_line)
                buf.append(raw_line)
                if raw_line.strip():
                    kind, nid = _extract_kind_neuron(raw_line)
                    _add_unit(kind, nid, frame_idx)
                    if kind == "neuron":
                        if first_neuron is None:
                            first_neuron = nid
                        last_neuron = nid
                    frame_row_count += 1
                    total_rows += 1
                if len(buf) >= lpf:
                    _flush_frame(fout, buf, frame_first_row, frame_row_count, first_neuron, last_neuron)
                    buf.clear()
                    frame_idx += 1
                    frame_first_row = total_rows
                    frame_row_count = 0
                    first_neuron = None
                    last_neuron = None

            if buf or not frames:
                # Always write at least one valid zstd frame (even for an empty 0-byte input)
                _flush_frame(fout, buf, frame_first_row, frame_row_count, first_neuron, last_neuron)

            fout.flush()
            os.fsync(fout.fileno())

        if preserve_mtime:
            os.utime(dst_tmp, ns=(src_stat.st_atime_ns, src_stat.st_mtime_ns))

        idx_payload: Dict[str, Any] = {
            "version": INDEX_VERSION,
            "format": INDEX_FORMAT,
            "codec": "zstd",
            "backend": zstd_backend_name(),
            "level": lvl,
            "lines_per_frame": lpf,
            "original_name": src.name,
            "original_bytes": original_bytes,
            "original_sha256": sha.hexdigest(),
            "compressed_bytes": compressed_bytes,
            "line_count": total_rows,
            "frames": frames,
            "neurons": neurons,
            "controls": controls,
            "baselines": baselines,
        }
        if other_units:
            idx_payload["other_units"] = other_units

        with open(idx_tmp, "w", encoding="utf-8") as fidx_out:
            json.dump(idx_payload, fidx_out, separators=(",", ":"))
            fidx_out.flush()
            os.fsync(fidx_out.fileno())

        os.replace(dst_tmp, dst)
        os.replace(idx_tmp, idx)
        clear_index_cache()
    except BaseException:
        _unlink_quiet(dst_tmp)
        _unlink_quiet(idx_tmp)
        raise

    dt = time.perf_counter() - t0
    ratio = (original_bytes / compressed_bytes) if compressed_bytes else 0.0
    return {
        "src": str(src),
        "dst": str(dst),
        "idx": str(idx),
        "original_bytes": original_bytes,
        "compressed_bytes": compressed_bytes,
        "ratio": round(ratio, 4),
        "original_sha256": idx_payload["original_sha256"],
        "line_count": total_rows,
        "frame_count": len(frames),
        "level": lvl,
        "lines_per_frame": lpf,
        "seconds": round(dt, 3),
    }


def _validate_index_geometry(zidx: ZstIndex, actual_zst_size: int) -> None:
    if zidx.compressed_bytes != actual_zst_size:
        raise ValueError(f"Index compressed_bytes ({zidx.compressed_bytes}) != file size ({actual_zst_size})")
    off = 0
    raw_sum = 0
    row_sum = 0
    for fidx, (zoff, clen, ulen, frow, rcnt, _fn, _ln) in enumerate(zidx.frames):
        if zoff != off:
            raise ValueError(f"Frame {fidx} offset {zoff} != expected {off}")
        if frow != row_sum:
            raise ValueError(f"Frame {fidx} first_row {frow} != expected {row_sum}")
        off += clen
        raw_sum += ulen
        row_sum += rcnt
    if off != actual_zst_size:
        raise ValueError(f"Sum of frame compressed lengths ({off}) != file size ({actual_zst_size})")
    if raw_sum != zidx.original_bytes:
        raise ValueError(f"Sum of frame uncompressed lengths ({raw_sum}) != original_bytes ({zidx.original_bytes})")
    if row_sum != zidx.line_count:
        raise ValueError(f"Sum of frame row counts ({row_sum}) != line_count ({zidx.line_count})")


def _pick_spot_check_units(zidx: ZstIndex, sample_neurons: int, seed: int) -> List[Tuple[str, int]]:
    rng = random.Random(int(seed))
    picked: List[Tuple[str, int]] = []
    if zidx.baselines:
        picked.append(("baseline", -1))
    neuron_ids = sorted(int(k) for k in zidx.neurons)
    if neuron_ids:
        # Always include first & last neuron plus random interior neurons
        must = [neuron_ids[0]] + ([neuron_ids[-1]] if len(neuron_ids) > 1 else [])
        rest = [n for n in neuron_ids if n not in must]
        extra = rng.sample(rest, min(max(0, int(sample_neurons) - len(must)), len(rest)))
        for n in sorted(must + extra):
            picked.append(("neuron", n))
    control_ids = sorted(int(k) for k in zidx.controls)
    if control_ids:
        for c in sorted(rng.sample(control_ids, min(4, len(control_ids)))):
            picked.append(("random", c))
    return picked


def verify_zst_roundtrip(
    src_jsonl: PathLike,
    dst_zst: Optional[PathLike] = None,
    idx_path: Optional[PathLike] = None,
    *,
    sample_neurons: int = 16,
    seed: int = 0,
) -> Dict[str, Any]:
    """Verify `.jsonl.zst` + `.jsonl.zst.idx` against `src_jsonl` with full byte-for-byte SHA-256 identity and
    random O(1) unit lookup parity. Raises `ValueError` / `RuntimeError` on any mismatch.
    """
    src = Path(src_jsonl)
    dst = Path(dst_zst) if dst_zst is not None else Path(str(src) + ".zst")
    idx_p = Path(idx_path) if idx_path is not None else idx_path_of(dst)
    if not src.is_file():
        raise FileNotFoundError(f"Original file missing: {src}")
    if not dst.is_file():
        raise FileNotFoundError(f"Compressed file missing: {dst}")
    if not idx_p.is_file():
        raise FileNotFoundError(f"Index file missing: {idx_p}")

    zidx = load_zst_index(dst, idx_p)
    if zidx is None:
        raise ValueError(f"Invalid or stale index file: {idx_p}")
    actual_zst_size = dst.stat().st_size
    _validate_index_geometry(zidx, actual_zst_size)

    t0 = time.perf_counter()
    spot_units = _pick_spot_check_units(zidx, sample_neurons=sample_neurons, seed=seed)
    spot_set = set(spot_units)
    expected_units: Dict[Tuple[str, int], List[Dict[str, Any]]] = {u: [] for u in spot_units}

    # Pick a few row indices to spot-check O(log F) single-row lookup too
    rng = random.Random(int(seed) + 1)
    spot_row_ids = (
        sorted(set([0, zidx.line_count - 1] + rng.sample(range(zidx.line_count), min(8, zidx.line_count))))
        if zidx.line_count > 0
        else []
    )
    spot_row_set = set(spot_row_ids)
    expected_rows: Dict[int, Dict[str, Any]] = {}

    # Pass 1: independent SHA-256 over exact bytes of src_jsonl + collect expected spot-check rows
    src_sha = hashlib.sha256()
    src_bytes = 0
    src_rows = 0
    with open(src, "rb") as f:
        for raw_line in f:
            src_sha.update(raw_line)
            src_bytes += len(raw_line)
            if not raw_line.strip():
                continue
            if spot_set:
                k, n = _extract_kind_neuron(raw_line)
                if (k, n) in spot_set:
                    rec = json.loads(raw_line)
                    expected_units[(k, n)].append(rec)
                    if src_rows in spot_row_set:
                        expected_rows[src_rows] = rec
                elif src_rows in spot_row_set:
                    expected_rows[src_rows] = json.loads(raw_line)
            elif src_rows in spot_row_set:
                expected_rows[src_rows] = json.loads(raw_line)
            src_rows += 1
    src_hex = src_sha.hexdigest()

    # Pass 2: independent full sequential stream decompression of dst_zst (NOT using .idx) -> SHA-256
    dec_sha = hashlib.sha256()
    dec_bytes = 0
    for chunk in iter_decompressed_chunks(dst):
        dec_sha.update(chunk)
        dec_bytes += len(chunk)
    dec_hex = dec_sha.hexdigest()

    if dec_bytes != src_bytes:
        raise ValueError(f"Byte length mismatch: decompressed={dec_bytes} != src={src_bytes}")
    if src_bytes != zidx.original_bytes:
        raise ValueError(f"Index original_bytes mismatch: idx={zidx.original_bytes} != src={src_bytes}")
    if src_rows != zidx.line_count:
        raise ValueError(f"Line count mismatch: idx={zidx.line_count} != src={src_rows}")
    if dec_hex != src_hex:
        raise ValueError(f"SHA-256 mismatch: decompressed={dec_hex} != src={src_hex}")
    if zidx.original_sha256 != src_hex:
        raise ValueError(f"Index SHA-256 mismatch: idx={zidx.original_sha256} != src={src_hex}")

    # Pass 3: spot-check O(1) unit lookups via `.idx` against raw file records
    for kind, nid in spot_units:
        got = read_unit_records(dst, nid, kind=kind, index=zidx)
        exp = expected_units[(kind, nid)]
        if got != exp:
            raise ValueError(
                f"Seekable lookup mismatch for ({kind}, {nid}) in {dst.name}: "
                f"got {len(got)} rows vs expected {len(exp)} rows"
            )

    # Pass 4: spot-check O(log F) row-index lookups via `.idx`
    if spot_row_ids:
        got_rows = read_rows_by_indices(dst, spot_row_ids, index=zidx)
        for ridx, rec in zip(spot_row_ids, got_rows):
            if rec != expected_rows[ridx]:
                raise ValueError(f"Row-index lookup mismatch at row {ridx} in {dst.name}")

    dt = time.perf_counter() - t0
    ratio = (src_bytes / actual_zst_size) if actual_zst_size else 0.0
    return {
        "ok": True,
        "src": str(src),
        "dst": str(dst),
        "idx": str(idx_p),
        "original_bytes": src_bytes,
        "compressed_bytes": actual_zst_size,
        "ratio": round(ratio, 4),
        "sha256": dec_hex,
        "line_count": src_rows,
        "frame_count": len(zidx.frames),
        "spot_checked_units": len(spot_units),
        "spot_checked_rows": len(spot_row_ids),
        "seconds": round(dt, 3),
    }


def verify_zst_standalone(
    dst_zst: PathLike,
    idx_path: Optional[PathLike] = None,
    *,
    sample_neurons: int = 16,
    seed: int = 0,
) -> Dict[str, Any]:
    """Verify `.jsonl.zst` against its `.jsonl.zst.idx` when the original `.jsonl` has already been removed."""
    dst = Path(dst_zst)
    idx_p = Path(idx_path) if idx_path is not None else idx_path_of(dst)
    if not dst.is_file():
        raise FileNotFoundError(f"Compressed file missing: {dst}")
    if not idx_p.is_file():
        raise FileNotFoundError(f"Index file missing: {idx_p}")
    zidx = load_zst_index(dst, idx_p)
    if zidx is None:
        raise ValueError(f"Invalid or stale index file: {idx_p}")
    actual_zst_size = dst.stat().st_size
    _validate_index_geometry(zidx, actual_zst_size)

    t0 = time.perf_counter()
    spot_units = _pick_spot_check_units(zidx, sample_neurons=sample_neurons, seed=seed)
    spot_set = set(spot_units)
    expected_units: Dict[Tuple[str, int], List[Dict[str, Any]]] = {u: [] for u in spot_units}

    rng = random.Random(int(seed) + 1)
    spot_row_ids = (
        sorted(set([0, zidx.line_count - 1] + rng.sample(range(zidx.line_count), min(8, zidx.line_count))))
        if zidx.line_count > 0
        else []
    )
    spot_row_set = set(spot_row_ids)
    expected_rows: Dict[int, Dict[str, Any]] = {}

    dec_sha = hashlib.sha256()
    dec_bytes = 0
    dec_rows = 0
    for raw_line in iter_jsonl_bytes(dst):
        dec_sha.update(raw_line)
        dec_bytes += len(raw_line)
        if not raw_line.strip():
            continue
        if spot_set:
            k, n = _extract_kind_neuron(raw_line)
            if (k, n) in spot_set:
                rec = json.loads(raw_line)
                expected_units[(k, n)].append(rec)
                if dec_rows in spot_row_set:
                    expected_rows[dec_rows] = rec
            elif dec_rows in spot_row_set:
                expected_rows[dec_rows] = json.loads(raw_line)
        elif dec_rows in spot_row_set:
            expected_rows[dec_rows] = json.loads(raw_line)
        dec_rows += 1
    dec_hex = dec_sha.hexdigest()

    if dec_bytes != zidx.original_bytes:
        raise ValueError(f"Byte length mismatch: decompressed={dec_bytes} != idx={zidx.original_bytes}")
    if dec_rows != zidx.line_count:
        raise ValueError(f"Line count mismatch: decompressed={dec_rows} != idx={zidx.line_count}")
    if dec_hex != zidx.original_sha256:
        raise ValueError(f"SHA-256 mismatch: decompressed={dec_hex} != idx={zidx.original_sha256}")

    for kind, nid in spot_units:
        got = read_unit_records(dst, nid, kind=kind, index=zidx)
        exp = expected_units[(kind, nid)]
        if got != exp:
            raise ValueError(f"Seekable lookup mismatch for ({kind}, {nid}) in {dst.name}")

    if spot_row_ids:
        got_rows = read_rows_by_indices(dst, spot_row_ids, index=zidx)
        for ridx, rec in zip(spot_row_ids, got_rows):
            if rec != expected_rows[ridx]:
                raise ValueError(f"Row-index lookup mismatch at row {ridx} in {dst.name}")

    dt = time.perf_counter() - t0
    ratio = (dec_bytes / actual_zst_size) if actual_zst_size else 0.0
    return {
        "ok": True,
        "dst": str(dst),
        "idx": str(idx_p),
        "original_bytes": dec_bytes,
        "compressed_bytes": actual_zst_size,
        "ratio": round(ratio, 4),
        "sha256": dec_hex,
        "line_count": dec_rows,
        "frame_count": len(zidx.frames),
        "spot_checked_units": len(spot_units),
        "spot_checked_rows": len(spot_row_ids),
        "seconds": round(dt, 3),
    }
