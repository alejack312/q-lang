"""Vendor-neutral OpenQASM 3.0 Cloud QPU & SDK submission adapters for `q-lang`.

Provides zero-dependency builders and HTTP submission helpers targeting:
- Qiskit (`to_qiskit_circuit`, lazy `qiskit.qasm3.loads` import)
- IBM Quantum Runtime SamplerV2 REST payloads (`build_ibm_runtime_payload`)
- Amazon Braket OpenQASM 3.0 programs & CreateQuantumTask payloads
  (`to_braket_program`, `build_braket_task_payload`)
- IonQ v0.3 OpenQASM 3.0 jobs & `urllib.request` REST submission
  (`build_ionq_job_payload`, `submit_ionq_job`)

@author Ramiro Labs / q-lang contributors
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any, Callable, Mapping

from . import resources as estimate_resources
from . import to_qasm, transpile

IBM_NATIVE_BASES: frozenset[str] = frozenset({"ibm-heron", "ibm-eagle"})


class QlangProviderError(RuntimeError):
    """Raised when cloud QPU payload construction, validation, or HTTP submission fails."""


def _validate_positive_shots(shots: int) -> int:
    """Validates that `shots` is a positive integer."""
    if not isinstance(shots, int) or isinstance(shots, bool) or shots < 1:
        raise ValueError(f"shots must be a positive integer, got {shots!r}")
    return shots


def _validate_non_empty(label: str, value: str) -> str:
    """Validates that a required string parameter is non-empty after stripping."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value.strip()


def _assert_zero_stub_qasm(transpiled: Mapping[str, Any]) -> str:
    """Ensures transpiled OpenQASM 3.0 contains zero opaque gate stubs."""
    qasm = str(transpiled.get("openQasm3", ""))
    res = transpiled.get("resources") or {}
    if not qasm.startswith("OPENQASM 3.0;"):
        raise QlangProviderError("Transpiled output is missing the 'OPENQASM 3.0;' header.")
    if int(res.get("opaqueUnitaryCount", 0)) != 0 or "{ }" in qasm:
        raise QlangProviderError(
            "Transpiled OpenQASM 3.0 still contains opaque unitary stubs and cannot be submitted to a QPU."
        )
    return qasm


def _collect_warnings(
    pre_resources: Mapping[str, Any] | None,
    transpiled: Mapping[str, Any],
) -> list[str]:
    """Deduplicates warnings across pre-transpile resource checks and transpiled metrics."""
    merged: list[str] = []
    for source_map in (pre_resources, transpiled):
        if not source_map:
            continue
        res = source_map.get("resources") or {}
        for warning in res.get("warnings") or ():
            text = str(warning)
            if text not in merged:
                merged.append(text)
    return merged


def to_qiskit_circuit(
    source: str,
    *,
    transpile_target: str | None = None,
    basis: str = "ibm-heron",
    dd: bool = False,
    qiskit_qasm3_loader: Callable[[str], Any] | None = None,
) -> Any:
    """Compiles (and optionally transpiles) `.ql` source to OpenQASM 3.0 and loads it into Qiskit.

    Args:
        source: Valid `.ql` source text.
        transpile_target: Optional physical topology (e.g. `"heavy-hex"`, `"linear"`). When set,
            transpiles to zero-stub native-basis OpenQASM 3.0 before loading into Qiskit.
        basis: Native basis gate set used when `transpile_target` is set (default `"ibm-heron"`).
        dd: When `True` and `transpile_target` is set, inserts dynamical decoupling pulses.
        qiskit_qasm3_loader: Optional callable accepting OpenQASM 3.0 text (defaults to lazy
            `qiskit.qasm3.loads`; injectable for offline unit tests).

    Returns:
        `qiskit.QuantumCircuit` (or the return value of `qiskit_qasm3_loader`).

    Raises:
        ImportError: If `qiskit_qasm3_loader` is omitted and Qiskit's OpenQASM 3 importer is absent.
    """
    if transpile_target is not None:
        report = transpile(source, target=transpile_target, basis=basis, dd=dd)
        qasm = _assert_zero_stub_qasm(report)
    else:
        qasm = to_qasm(source)

    loader = qiskit_qasm3_loader
    if loader is None:
        try:
            from qiskit.qasm3 import loads as qiskit_loads  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "Qiskit OpenQASM 3.0 importer is not installed. "
                "Install with: pip install 'qlang[qiskit]' (requires qiskit and qiskit-qasm3-import)."
            ) from exc
        loader = qiskit_loads

    return loader(qasm)


def to_braket_program(
    source: str,
    *,
    target: str = "all-to-all",
    basis: str = "ionq",
    braket_program_cls: Callable[..., Any] | None = None,
) -> Any:
    """Compiles and transpiles `.ql` source into an Amazon Braket OpenQASM 3.0 `Program`.

    If `braket_program_cls` is provided, instantiates `braket_program_cls(source=qasm)`.
    Otherwise attempts a lazy import of `braket.ir.openqasm.Program`; if `amazon-braket-sdk`
    is not installed, returns a schema-compliant Braket OpenQASM 3.0 IR payload dictionary.

    Args:
        source: Valid `.ql` source text.
        target: Coupling topology (default `"all-to-all"`).
        basis: Native gate basis (default `"ionq"`).
        braket_program_cls: Optional `Program` constructor accepting `source=...` (injectable for tests).

    Returns:
        Amazon Braket `Program` object or schema-compliant OpenQASM 3.0 IR dictionary.
    """
    report = transpile(source, target=target, basis=basis)
    qasm = _assert_zero_stub_qasm(report)

    if braket_program_cls is not None:
        return braket_program_cls(source=qasm)

    try:
        from braket.ir.openqasm import Program as BraketProgram  # type: ignore[import-not-found]

        return BraketProgram(source=qasm)
    except ImportError:
        return {
            "braketSchemaHeader": {
                "name": "braket.ir.openqasm.program",
                "version": "1",
            },
            "source": qasm,
            "inputs": {},
        }


def build_ibm_runtime_payload(
    source: str,
    *,
    backend_name: str = "ibm_torino",
    target: str = "heavy-hex",
    basis: str = "ibm-heron",
    shots: int = 1024,
    dd: bool = True,
) -> dict[str, Any]:
    """Builds a ready-to-submit IBM Quantum Runtime SamplerV2 REST job payload.

    Validates that `basis` is a supported IBM superconducting native basis (`"ibm-heron"` or
    `"ibm-eagle"`), evaluates pre-transpile Abstraction Cliff resource warnings, transpiles to
    zero-stub OpenQASM 3.0, and returns the SamplerV2 job JSON dictionary.

    Args:
        source: Valid `.ql` source text.
        backend_name: IBM Quantum backend name (e.g. `"ibm_torino"`, `"ibm_brisbane"`).
        target: Physical coupling topology (default `"heavy-hex"`).
        basis: IBM native basis (`"ibm-heron"` or `"ibm-eagle"`).
        shots: Measurement shots per pub (default `1024`).
        dd: Enable dynamical decoupling pulses during transpilation (default `True`).

    Returns:
        IBM Quantum Runtime SamplerV2 payload dictionary.

    Raises:
        ValueError: If `backend_name`, `basis`, or `shots` is invalid.
        QlangProviderError: If zero-stub transpilation cannot be verified.
    """
    clean_backend = _validate_non_empty("backend_name", backend_name)
    clean_shots = _validate_positive_shots(shots)
    normalized_basis = basis.strip().lower()
    if normalized_basis not in IBM_NATIVE_BASES:
        raise ValueError(
            f"Unsupported IBM native basis '{basis}'. Expected one of: {sorted(IBM_NATIVE_BASES)}"
        )

    pre_res = estimate_resources(source, target=target, basis=normalized_basis)
    transpiled = transpile(source, target=target, basis=normalized_basis, dd=dd)
    qasm = _assert_zero_stub_qasm(transpiled)
    warnings = _collect_warnings(pre_res, transpiled)

    return {
        "program_id": "sampler",
        "backend": clean_backend,
        "params": {
            "pubs": [[qasm]],
            "options": {"default_shots": clean_shots},
            "version": 2,
        },
        "metadata": {
            "provider": "ibm_quantum",
            "target": transpiled["target"],
            "basis": transpiled["basis"],
            "dynamical_decoupling": bool(dd),
            "physical_qubits": transpiled["physicalQubits"],
            "swaps_inserted": transpiled["swapsInserted"],
            "resources": transpiled["resources"],
            "warnings": warnings,
        },
    }


def build_braket_task_payload(
    source: str,
    *,
    device_arn: str = "arn:aws:braket:::device/quantum-simulator/amazon/sv1",
    target: str = "all-to-all",
    basis: str = "ionq",
    shots: int = 1024,
) -> dict[str, Any]:
    """Builds a standard Amazon Braket `CreateQuantumTask` OpenQASM 3.0 payload.

    Args:
        source: Valid `.ql` source text.
        device_arn: Target AWS Braket QPU or managed simulator ARN.
        target: Coupling topology (default `"all-to-all"`).
        basis: Target native basis (default `"ionq"`).
        shots: Number of measurement shots (default `1024`).

    Returns:
        Amazon Braket task payload dictionary containing `deviceArn`, `shots`, `action`, and `metadata`.
    """
    clean_arn = _validate_non_empty("device_arn", device_arn)
    clean_shots = _validate_positive_shots(shots)

    pre_res = estimate_resources(source, target=target, basis=basis)
    transpiled = transpile(source, target=target, basis=basis)
    qasm = _assert_zero_stub_qasm(transpiled)
    warnings = _collect_warnings(pre_res, transpiled)

    return {
        "deviceArn": clean_arn,
        "shots": clean_shots,
        "action": {
            "braketSchemaHeader": {
                "name": "braket.ir.openqasm.program",
                "version": "1",
            },
            "source": qasm,
            "inputs": {},
        },
        "metadata": {
            "provider": "amazon_braket",
            "target": transpiled["target"],
            "basis": transpiled["basis"],
            "physicalQubits": transpiled["physicalQubits"],
            "swapsInserted": transpiled["swapsInserted"],
            "resources": transpiled["resources"],
            "warnings": warnings,
        },
    }


def build_ionq_job_payload(
    source: str,
    *,
    target_backend: str = "simulator",
    shots: int = 1024,
    name: str = "qlang_job",
) -> dict[str, Any]:
    """Builds an IonQ v0.3 OpenQASM 3.0 / native-basis job submission payload.

    Transpiles `.ql` source onto the all-to-all trapped-ion topology in the IonQ native
    gate basis (`{Rx, Ry, Rz, Cx}`) with zero opaque stubs.

    Args:
        source: Valid `.ql` source text.
        target_backend: IonQ backend identifier (e.g. `"simulator"`, `"qpu.aria-1"`, `"qpu.forte-1"`).
        shots: Number of measurement shots (default `1024`).
        name: Human-readable job label (default `"qlang_job"`).

    Returns:
        IonQ REST job JSON dictionary ready for `submit_ionq_job`.
    """
    clean_target = _validate_non_empty("target_backend", target_backend)
    clean_name = _validate_non_empty("name", name)
    clean_shots = _validate_positive_shots(shots)

    pre_res = estimate_resources(source, target="all-to-all", basis="ionq")
    transpiled = transpile(source, target="all-to-all", basis="ionq")
    qasm = _assert_zero_stub_qasm(transpiled)
    warnings = _collect_warnings(pre_res, transpiled)

    return {
        "lang": "qasm3",
        "name": clean_name,
        "target": clean_target,
        "shots": clean_shots,
        "body": qasm,
        "metadata": {
            "provider": "ionq",
            "target_topology": transpiled["target"],
            "basis": transpiled["basis"],
            "physical_qubits": transpiled["physicalQubits"],
            "resources": transpiled["resources"],
            "warnings": warnings,
        },
    }


def submit_ionq_job(
    payload: Mapping[str, Any],
    api_key: str,
    *,
    base_url: str = "https://api.ionq.co/v0.3",
    timeout: float = 30.0,
    http_opener: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Submits a built IonQ job payload over HTTPS using Python stdlib `urllib.request`.

    Args:
        payload: Job payload produced by `build_ionq_job_payload`.
        api_key: IonQ API key sent via `Authorization: apiKey <api_key>`.
        base_url: IonQ API base URL (default `"https://api.ionq.co/v0.3"`).
        timeout: HTTP timeout in seconds (default `30.0`).
        http_opener: Optional callable matching `urllib.request.urlopen(request, timeout=...)`
            for deterministic offline unit testing.

    Returns:
        Parsed JSON response dictionary returned by the IonQ API.

    Raises:
        ValueError: If `api_key` or `base_url` is empty.
        QlangProviderError: If the IonQ endpoint returns a non-2xx HTTP status or invalid JSON.
    """
    clean_key = _validate_non_empty("api_key", api_key)
    clean_base = _validate_non_empty("base_url", base_url).rstrip("/")
    endpoint = f"{clean_base}/jobs"

    encoded_body = json.dumps(dict(payload)).encode("utf-8")
    request = urllib.request.Request(
        url=endpoint,
        data=encoded_body,
        method="POST",
        headers={
            "Authorization": f"apiKey {clean_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
    )

    opener = http_opener if http_opener is not None else urllib.request.urlopen
    try:
        response = opener(request, timeout=timeout)
    except urllib.error.HTTPError as err:
        err_body = err.read().decode("utf-8", errors="replace") if hasattr(err, "read") else ""
        raise QlangProviderError(
            f"IonQ API request failed with HTTP {err.code}: {err_body or err.reason}"
        ) from err
    except urllib.error.URLError as err:
        raise QlangProviderError(f"IonQ API connection failed: {err.reason}") from err

    with response as resp:
        status = int(getattr(resp, "status", getattr(resp, "code", 200)))
        raw_bytes = resp.read()
        raw_text = raw_bytes.decode("utf-8", errors="replace") if isinstance(raw_bytes, (bytes, bytearray)) else str(raw_bytes)
        if status < 200 or status >= 300:
            raise QlangProviderError(
                f"IonQ API request failed with HTTP {status}: {raw_text}"
            )

    try:
        return json.loads(raw_text) if raw_text.strip() else {}
    except json.JSONDecodeError as exc:
        raise QlangProviderError(
            f"IonQ API returned non-JSON response: {raw_text[:200]}"
        ) from exc
