# `qlang` — Zero-Dependency Python, Jupyter & Cloud QPU Bridge

Native in-process Python 3.10+ bindings for **q-lang** powered directly by the compiled Rust `cdylib` (`q_lang.dll` / `libq_lang.so` / `libq_lang.dylib`) via Python's built-in `ctypes`, with automatic fallback to the `qlang` CLI. Zero third-party Python dependencies are required for the core package.

## Quickstart

Build the native Rust shared library from the repository root:

```bash
cargo build --release --lib
```

Then import `qlang` directly from Python:

```python
import qlang

print("Backend:", qlang.get_active_backend(), "Version:", qlang.get_version())

# Simulate a parametric circuit
src = """
param theta: Float[1];
let q: Qubit = Qubit();
q.ry(theta[0]);
let m: Measurement = measure(q);
"""
sim = qlang.eval_source(src, bind=[1.2], shots=1024, seed=42)
grad = qlang.param_shift(src, 0, [0.7], shots=1024, seed=42)

# High-level Graph quantum walks
g = qlang.Graph.complete(4)
walk = g.quantum_walk(marked=[3], steps=2, shots=1024, seed=42)

# Transpile to IBM Heron heavy-hex with zero opaque OpenQASM 3.0 stubs
report = qlang.transpile(
    "let g: Graph = Graph.complete(4); let w: WalkResult = g.quantumWalk(marked: [3], steps: 1);",
    target="heavy-hex",
    basis="ibm-heron",
    dd=True,
)
print(report["openQasm3"])
```

## Jupyter Notebook Magic (`%qlang` / `%%qlang`)

```python
%load_ext qlang.jupyter
```

```qlang
%%qlang --transpile --target heavy-hex --basis ibm-heron --dd --var compiled
let q0: Qubit = Qubit();
let q1: Qubit = Qubit();
q0.h();
q0.cx(q1);
let out: Measurement = measure(q0, q1);
```

Supported flags:
- `--run` (default), `--qasm`, `--transpile`, `--resources`, `--stabilizer`, `--verify-symbolic`
- `--target <heavy-hex|linear|grid|all-to-all>`, `--basis <ibm-heron|ibm-eagle|ionq|elementary>`, `--dd`
- `--bind 0.5,1.2`, `--shots 1024`, `--seed 42`, `--var result_name`

## Vendor-Neutral Cloud QPU Adapters

### Qiskit (OpenQASM 3.0)

```python
qc = qlang.to_qiskit_circuit(src, transpile_target="heavy-hex", basis="ibm-heron", dd=True)
```

### IBM Quantum Runtime (SamplerV2 REST Payload)

```python
ibm_payload = qlang.build_ibm_runtime_payload(
    src,
    backend_name="ibm_torino",
    target="heavy-hex",
    basis="ibm-heron",
    shots=1024,
    dd=True,
)
```

### Amazon Braket

```python
braket_program = qlang.to_braket_program(src, target="all-to-all", basis="ionq")
braket_task = qlang.build_braket_task_payload(
    src,
    device_arn="arn:aws:braket:::device/quantum-simulator/amazon/sv1",
    shots=1024,
)
```

### IonQ REST API (Zero-Dependency `urllib.request`)

```python
ionq_payload = qlang.build_ionq_job_payload(src, target_backend="simulator", shots=1024)
job = qlang.submit_ionq_job(ionq_payload, api_key="YOUR_IONQ_API_KEY")
```
