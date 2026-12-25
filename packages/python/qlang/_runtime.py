"""Zero-dependency native C-ABI (`ctypes`) runtime and CLI fallback bridge for `q-lang`.

Loads the compiled Rust shared library (`q_lang.dll` on Windows, `libq_lang.so` on Linux,
`libq_lang.dylib` on macOS) in-process using the exact binary argument framing wire protocol
defined in `src/wasm.rs`, with automatic fallback to the `qlang` CLI executable if the
shared library is unavailable.

Wire format for `qlang_dispatch`:
    `[u32_le argc] [u32_le len_0][utf8_0] ... [u32_le len_{k-1}][utf8_{k-1}]`

@author Ramiro Labs / q-lang contributors
"""

from __future__ import annotations

import ctypes
import json
import os
import platform
import shutil
import struct
import subprocess
import threading
from pathlib import Path
from typing import Any, Literal, Sequence

BackendPreference = Literal["auto", "native_cdylib", "cli"]
ActiveBackendKind = Literal["native_cdylib", "cli", "uninitialized"]

REQUIRED_C_ABI_EXPORTS: tuple[str, ...] = (
    "qlang_alloc",
    "qlang_dealloc",
    "qlang_dispatch",
    "qlang_result_ptr",
    "qlang_result_len",
    "qlang_version_ptr",
    "qlang_version_len",
)


class QlangError(RuntimeError):
    """Raised when the `q-lang` compiler, type checker, or simulator reports an error."""


def encode_framed_args(args: Sequence[str]) -> bytes:
    """Serializes UTF-8 command arguments into the `q-lang` length-prefixed binary wire format.

    Matches `src/wasm.rs::encode_framed_args` byte-for-byte:
    `[u32_le argc] [u32_le len_0][utf8_0] ...`.

    Args:
        args: Sequence of CLI subcommand and flag strings.

    Returns:
        Binary framed buffer ready to copy into `qlang_alloc` memory.
    """
    parts: list[bytes] = [struct.pack("<I", len(args))]
    for arg in args:
        encoded = arg.encode("utf-8")
        parts.append(struct.pack("<I", len(encoded)))
        parts.append(encoded)
    return b"".join(parts)


def shared_library_filename(system_name: str | None = None) -> str:
    """Returns the platform-specific Rust `cdylib` filename for `q_lang`.

    Args:
        system_name: Optional override for `platform.system()` (e.g. `"Windows"`).

    Returns:
        Filename string (`"q_lang.dll"`, `"libq_lang.dylib"`, or `"libq_lang.so"`).
    """
    sys_name = (system_name or platform.system()).lower()
    if sys_name == "windows":
        return "q_lang.dll"
    if sys_name == "darwin":
        return "libq_lang.dylib"
    return "libq_lang.so"


def _cli_executable_filename(system_name: str | None = None) -> str:
    """Returns the platform-specific native `qlang` CLI executable name."""
    sys_name = (system_name or platform.system()).lower()
    return "qlang.exe" if sys_name == "windows" else "qlang"


def _candidate_repo_roots() -> list[Path]:
    """Computes plausible repository root paths relative to this package module."""
    here = Path(__file__).resolve().parent
    roots: list[Path] = []
    # packages/python/qlang -> packages/python -> packages -> repo root
    for parent in (here, here.parent, here.parent.parent, here.parent.parent.parent):
        if parent not in roots:
            roots.append(parent)
    cwd = Path.cwd().resolve()
    if cwd not in roots:
        roots.append(cwd)
    return roots


def discover_shared_library(explicit_path: str | Path | None = None) -> Path | None:
    """Locates the compiled `q_lang` shared library (`cdylib`).

    Search order:
    1. Explicit `explicit_path` argument (raises `FileNotFoundError` if missing).
    2. `QLANG_LIB_PATH` environment variable.
    3. Package-bundled paths (`qlang/<lib>`, `qlang/_native/<lib>`).
    4. Cargo target directories (`target/release/<lib>`, `target/debug/<lib>`).

    Args:
        explicit_path: Optional explicit path to a shared library file.

    Returns:
        Resolved `Path` to the shared library, or `None` if not found.

    Raises:
        FileNotFoundError: If `explicit_path` is provided but does not exist.
    """
    if explicit_path is not None:
        resolved = Path(explicit_path).expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Explicit q-lang shared library not found: {resolved}")
        return resolved

    env_path = os.environ.get("QLANG_LIB_PATH")
    if env_path:
        candidate = Path(env_path).expanduser().resolve()
        if candidate.is_file():
            return candidate

    lib_name = shared_library_filename()
    pkg_dir = Path(__file__).resolve().parent
    candidates: list[Path] = [
        pkg_dir / lib_name,
        pkg_dir / "_native" / lib_name,
    ]
    for root in _candidate_repo_roots():
        candidates.append(root / "target" / "release" / lib_name)
        candidates.append(root / "target" / "debug" / lib_name)

    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def discover_cli_binary(explicit_path: str | Path | None = None) -> Path | None:
    """Locates the native `qlang` CLI executable as a fallback backend.

    Args:
        explicit_path: Optional explicit path to the `qlang` executable.

    Returns:
        Resolved `Path` to the executable, or `None` if unavailable.

    Raises:
        FileNotFoundError: If `explicit_path` is provided but does not exist.
    """
    if explicit_path is not None:
        resolved = Path(explicit_path).expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Explicit qlang CLI binary not found: {resolved}")
        return resolved

    env_bin = os.environ.get("QLANG_BIN")
    if env_bin:
        candidate = Path(env_bin).expanduser().resolve()
        if candidate.is_file():
            return candidate

    exe_name = _cli_executable_filename()
    for root in _candidate_repo_roots():
        for profile in ("release", "debug"):
            candidate = root / "target" / profile / exe_name
            if candidate.is_file():
                return candidate

    found = shutil.which(exe_name) or shutil.which("qlang")
    return Path(found).resolve() if found else None


class QlangNativeRuntime:
    """In-process native C-ABI runtime wrapping `q_lang.dll` / `libq_lang.so` / `libq_lang.dylib`.

    Invokes the Rust `qlang_dispatch` entry point directly in memory via `ctypes.CDLL`,
    ensuring deterministic `qlang_dealloc` cleanup on both success and error paths.
    """

    def __init__(self, lib: Any, library_path: Path | None = None) -> None:
        """Initializes the runtime and binds C-ABI argument/return signatures.

        Args:
            lib: Loaded `ctypes.CDLL` (or compatible test double exposing the 7 `qlang_*` symbols).
            library_path: Optional filesystem path from which `lib` was loaded.

        Raises:
            RuntimeError: If any required `qlang_*` C-ABI symbol is missing.
        """
        for symbol in REQUIRED_C_ABI_EXPORTS:
            if not hasattr(lib, symbol):
                raise RuntimeError(
                    f"q-lang shared library is missing required C-ABI export '{symbol}'"
                )

        self._lib = lib
        self._library_path = library_path
        self._lock = threading.Lock()
        self._configure_signatures()

    @classmethod
    def load(cls, library_path: str | Path | None = None) -> QlangNativeRuntime:
        """Discovers and loads the native `q_lang` shared library via `ctypes.CDLL`.

        Args:
            library_path: Optional explicit path to the compiled shared library.

        Returns:
            Initialized `QlangNativeRuntime`.

        Raises:
            FileNotFoundError: If no compiled shared library can be located.
        """
        resolved = discover_shared_library(library_path)
        if resolved is None:
            raise FileNotFoundError(
                f"Could not locate '{shared_library_filename()}'. "
                "Build it with `cargo build --release --lib` or set QLANG_LIB_PATH."
            )
        cdll = ctypes.CDLL(str(resolved))
        return cls(cdll, library_path=resolved)

    def _configure_signatures(self) -> None:
        """Sets explicit `ctypes` argument and return types for all 7 C-ABI exports."""
        self._lib.qlang_alloc.argtypes = [ctypes.c_size_t]
        self._lib.qlang_alloc.restype = ctypes.c_void_p

        self._lib.qlang_dealloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        self._lib.qlang_dealloc.restype = None

        self._lib.qlang_dispatch.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        self._lib.qlang_dispatch.restype = ctypes.c_int32

        self._lib.qlang_result_ptr.argtypes = []
        self._lib.qlang_result_ptr.restype = ctypes.c_void_p

        self._lib.qlang_result_len.argtypes = []
        self._lib.qlang_result_len.restype = ctypes.c_size_t

        self._lib.qlang_version_ptr.argtypes = []
        self._lib.qlang_version_ptr.restype = ctypes.c_void_p

        self._lib.qlang_version_len.argtypes = []
        self._lib.qlang_version_len.restype = ctypes.c_size_t

    @property
    def library_path(self) -> Path | None:
        """Returns the filesystem path of the loaded shared library, if known."""
        return self._library_path

    def get_version(self) -> str:
        """Reads the static UTF-8 `q-lang` version string directly from the shared library.

        Returns:
            Semantic version string (e.g., `"0.1.0"`).
        """
        with self._lock:
            ptr = self._lib.qlang_version_ptr()
            length = int(self._lib.qlang_version_len())
            if not ptr or length == 0:
                return ""
            return ctypes.string_at(ptr, length).decode("utf-8")

    def dispatch(self, args: Sequence[str]) -> str:
        """Executes a `q-lang` command in-process through the native C-ABI.

        Always frees the input allocation via `qlang_dealloc` inside a `finally` block,
        preventing memory leaks on compiler or simulation errors.

        Args:
            args: Command and flag strings (e.g., `["eval", "--code", "...", "--json"]`).

        Returns:
            UTF-8 output payload produced by `q-lang`.

        Raises:
            MemoryError: If `qlang_alloc` returns a null pointer.
            QlangError: If `qlang_dispatch` returns a non-zero status code.
        """
        frame = encode_framed_args(args)
        frame_len = len(frame)

        with self._lock:
            ptr = self._lib.qlang_alloc(frame_len)
            if not ptr:
                raise MemoryError(f"qlang_alloc({frame_len}) returned null pointer")
            try:
                ctypes.memmove(ptr, frame, frame_len)
                status = int(self._lib.qlang_dispatch(ptr, frame_len))
                result_ptr = self._lib.qlang_result_ptr()
                result_len = int(self._lib.qlang_result_len())
                if result_ptr and result_len > 0:
                    payload = ctypes.string_at(result_ptr, result_len).decode("utf-8")
                else:
                    payload = ""
            finally:
                self._lib.qlang_dealloc(ptr, frame_len)

        if status != 0:
            raise QlangError(payload or f"q-lang native dispatch failed with exit code {status}")
        return payload


_GLOBAL_LOCK = threading.Lock()
_NATIVE_RUNTIME: QlangNativeRuntime | None = None
_PREFERRED_BACKEND: BackendPreference = "auto"


def set_backend(mode: BackendPreference) -> None:
    """Sets the preferred execution backend (`"auto"`, `"native_cdylib"`, or `"cli"`).

    Args:
        mode: Backend selection mode.

    Raises:
        ValueError: If `mode` is not one of the supported backend modes.
    """
    global _PREFERRED_BACKEND
    if mode not in ("auto", "native_cdylib", "cli"):
        raise ValueError(
            f"Unsupported backend mode '{mode}', expected 'auto', 'native_cdylib', or 'cli'"
        )
    with _GLOBAL_LOCK:
        _PREFERRED_BACKEND = mode


def get_native_runtime(library_path: str | Path | None = None) -> QlangNativeRuntime | None:
    """Returns the cached `QlangNativeRuntime`, lazily loading the shared library if present.

    Args:
        library_path: Optional explicit path to load a fresh `QlangNativeRuntime`.

    Returns:
        `QlangNativeRuntime` if available, else `None`.
    """
    global _NATIVE_RUNTIME
    if library_path is not None:
        return QlangNativeRuntime.load(library_path)

    with _GLOBAL_LOCK:
        if _NATIVE_RUNTIME is not None:
            return _NATIVE_RUNTIME
        resolved = discover_shared_library()
        if resolved is None:
            return None
        _NATIVE_RUNTIME = QlangNativeRuntime.load(resolved)
        return _NATIVE_RUNTIME


def get_active_backend() -> ActiveBackendKind:
    """Reports the active execution backend (`"native_cdylib"`, `"cli"`, or `"uninitialized"`).

    Returns:
        Backend identifier string.
    """
    if _PREFERRED_BACKEND == "cli":
        return "cli" if discover_cli_binary() is not None else "uninitialized"

    if get_native_runtime() is not None:
        return "native_cdylib"

    if _PREFERRED_BACKEND == "native_cdylib":
        return "uninitialized"

    return "cli" if discover_cli_binary() is not None else "uninitialized"


def get_version() -> str:
    """Returns the version string reported by the active `q-lang` backend.

    Returns:
        Version string (e.g. `"0.1.0"`).
    """
    if _PREFERRED_BACKEND != "cli":
        runtime = get_native_runtime()
        if runtime is not None:
            return runtime.get_version()
    return "0.1.0"


def _invoke_cli(args: Sequence[str], binary_path: str | Path | None = None) -> str:
    """Executes the native `qlang` CLI executable via `subprocess.run`.

    Args:
        args: Command arguments passed to `qlang`.
        binary_path: Optional explicit executable path.

    Returns:
        UTF-8 stdout output.

    Raises:
        FileNotFoundError: If no `qlang` executable is found.
        QlangError: If the CLI exits with a non-zero return code.
    """
    exe = discover_cli_binary(binary_path)
    if exe is None:
        raise FileNotFoundError(
            "Could not locate the `qlang` executable or shared library. "
            "Run `cargo build --release --lib` (for native_cdylib) or `cargo build --release` (for CLI)."
        )
    proc = subprocess.run(
        [str(exe), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    if proc.returncode != 0:
        message = (proc.stderr or proc.stdout).strip()
        raise QlangError(message or f"qlang CLI failed with exit code {proc.returncode}")
    return proc.stdout


def invoke_qlang(
    args: Sequence[str],
    *,
    lib_path: str | Path | None = None,
    binary_path: str | Path | None = None,
) -> str:
    """Executes a `q-lang` command using the native `cdylib` runtime or CLI fallback.

    Args:
        args: Command and flag strings.
        lib_path: Optional explicit shared library path (forces `native_cdylib`).
        binary_path: Optional explicit CLI binary path (forces `cli`).

    Returns:
        Raw UTF-8 response string.

    Raises:
        QlangError: On compiler, verification, or simulation errors.
        FileNotFoundError: If no suitable backend is available.
    """
    if binary_path is not None:
        return _invoke_cli(args, binary_path=binary_path)
    if lib_path is not None:
        return QlangNativeRuntime.load(lib_path).dispatch(args)

    if _PREFERRED_BACKEND == "cli":
        return _invoke_cli(args)

    runtime = get_native_runtime()
    if runtime is not None:
        return runtime.dispatch(args)

    if _PREFERRED_BACKEND == "native_cdylib":
        raise FileNotFoundError(
            f"Backend is pinned to 'native_cdylib' but '{shared_library_filename()}' was not found. "
            "Build it with `cargo build --release --lib` or set QLANG_LIB_PATH."
        )

    return _invoke_cli(args)


def invoke_qlang_json(
    args: Sequence[str],
    *,
    lib_path: str | Path | None = None,
    binary_path: str | Path | None = None,
) -> dict[str, Any]:
    """Executes a `q-lang` command and parses its UTF-8 JSON output.

    Args:
        args: Command and flag strings.
        lib_path: Optional explicit shared library path.
        binary_path: Optional explicit CLI binary path.

    Returns:
        Parsed JSON dictionary.
    """
    raw = invoke_qlang(args, lib_path=lib_path, binary_path=binary_path)
    return json.loads(raw)
