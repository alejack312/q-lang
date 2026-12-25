"""Comprehensive unit and integration test suite for the zero-dependency `qlang` Python package.

Verifies:
1. In-process native Rust `cdylib` (`q_lang.dll` / `libq_lang.so` / `libq_lang.dylib`) via `ctypes`,
   version reporting, binary framing, and leak-free error handling.
2. Full compiler & simulator suite (`check`, `eval_source`, `to_qasm`, `verify`,
   `verify_symbolic`, `stabilizer`, `transpile`, `resources`, `param_shift`, `pebble`, `Graph`).
3. Standalone Jupyter `%%qlang` / `%qlang` cell magic execution, `--var` namespace binding,
   and `_repr_html_` rendering with Abstraction Cliff warning highlights.
4. Vendor-neutral Cloud QPU adapters (`to_qiskit_circuit`, `to_braket_program`,
   `build_ibm_runtime_payload`, `build_braket_task_payload`, `build_ionq_job_payload`,
   `submit_ionq_job`) with deterministic offline mocks.

@author Ramiro Labs / q-lang contributors
"""

from __future__ import annotations

import ctypes
import io
import json
import math
import struct
import sys
import unittest
import urllib.error
from pathlib import Path
from typing import Any
from unittest import mock

# Ensure `packages/python` is importable when running unittest from repo root.
PYTHON_PKG_ROOT = Path(__file__).resolve().parents[1]
if str(PYTHON_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_PKG_ROOT))

import qlang
from qlang import (
    Graph,
    QlangError,
    QlangProviderError,
    build_braket_task_payload,
    build_ibm_runtime_payload,
    build_ionq_job_payload,
    check,
    encode_framed_args,
    eval_source,
    execute_cell_magic,
    execute_line_magic,
    get_active_backend,
    get_version,
    param_shift,
    pebble,
    resources,
    set_backend,
    stabilizer,
    submit_ionq_job,
    to_braket_program,
    to_qasm,
    to_qiskit_circuit,
    transpile,
    verify,
    verify_symbolic,
)


class _MockHttpResponse:
    """Minimal context-manager HTTP response double for offline `submit_ionq_job` tests."""

    def __init__(self, status: int, body: str) -> None:
        self.status = status
        self._body = body.encode("utf-8")

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> _MockHttpResponse:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        return None


class TestNativeCdylibRuntime(unittest.TestCase):
    """Tests in-process native Rust `cdylib` (`q_lang.dll`) execution and core compiler APIs."""

    def setUp(self) -> None:
        set_backend("auto")

    def test_native_cdylib_active_and_version(self) -> None:
        self.assertEqual(get_active_backend(), "native_cdylib")
        self.assertEqual(get_version(), "0.1.0")
        framed = encode_framed_args(["check", "--code", "let q: Qubit = Qubit();"])
        self.assertEqual(len(framed), 4 + (4 + 5) + (4 + 6) + (4 + 23))

    def test_mock_c_abi_deallocates_on_ok_and_error_paths(self) -> None:
        allocs: list[tuple[int, int]] = []
        deallocs: list[tuple[int, int]] = []
        buffers: dict[int, ctypes.Array[ctypes.c_char]] = {}
        last_result: list[ctypes.Array[ctypes.c_char]] = []
        version_buf = ctypes.create_string_buffer(b"0.1.0-mock", 10)

        class _FakeFn:
            def __init__(self, fn: Any) -> None:
                self._fn = fn
                self.argtypes: Any = None
                self.restype: Any = None

            def __call__(self, *args: Any) -> Any:
                return self._fn(*args)

        def fake_alloc(size: int) -> int:
            buf = ctypes.create_string_buffer(max(size, 1))
            addr = ctypes.addressof(buf)
            buffers[addr] = buf
            allocs.append((addr, size))
            return addr

        def fake_dealloc(ptr: int, size: int) -> None:
            deallocs.append((ptr, size))
            buffers.pop(ptr, None)

        def fake_dispatch(ptr: int, length: int) -> int:
            raw = ctypes.string_at(ptr, length)
            count = struct.unpack_from("<I", raw, 0)[0]
            cursor = 4
            decoded: list[str] = []
            for _ in range(count):
                arg_len = struct.unpack_from("<I", raw, cursor)[0]
                cursor += 4
                decoded.append(raw[cursor : cursor + arg_len].decode("utf-8"))
                cursor += arg_len
            if decoded and decoded[0] == "fail":
                msg = b"Simulated C-ABI failure"
                last_result[:] = [ctypes.create_string_buffer(msg, len(msg))]
                return 1
            msg = b'{"ok":true}'
            last_result[:] = [ctypes.create_string_buffer(msg, len(msg))]
            return 0

        class _FakeLib:
            qlang_alloc = _FakeFn(fake_alloc)
            qlang_dealloc = _FakeFn(fake_dealloc)
            qlang_dispatch = _FakeFn(fake_dispatch)
            qlang_result_ptr = _FakeFn(lambda: ctypes.addressof(last_result[0]))
            qlang_result_len = _FakeFn(lambda: len(last_result[0]))
            qlang_version_ptr = _FakeFn(lambda: ctypes.addressof(version_buf))
            qlang_version_len = _FakeFn(lambda: len(version_buf))

        rt = qlang.QlangNativeRuntime(_FakeLib())
        self.assertEqual(rt.get_version(), "0.1.0-mock")
        self.assertEqual(rt.dispatch(["check", "--code", "x"]), '{"ok":true}')
        with self.assertRaises(QlangError):
            rt.dispatch(["fail", "arg"])

        # Every allocation must be matched by an exact deallocation (zero memory leaks)
        self.assertEqual(len(allocs), 2)
        self.assertEqual(allocs, deallocs)
        self.assertEqual(buffers, {})

    def test_cli_fallback_parity_and_mps_wrapper_args(self) -> None:
        bell_src = "let q0: Qubit = Qubit(); let q1: Qubit = Qubit(); q0.h(); q0.cx(q1); let m: Measurement = measure(q0, q1);"
        set_backend("native_cdylib")
        self.assertEqual(get_active_backend(), "native_cdylib")
        native_out = eval_source(bell_src, shots=128, seed=42)

        set_backend("cli")
        self.assertEqual(get_active_backend(), "cli")
        cli_out = eval_source(bell_src, shots=128, seed=42)
        set_backend("auto")

        self.assertEqual(native_out["outcomes"][0]["counts"], cli_out["outcomes"][0]["counts"])

        # Verify forward-compatible mps() wrapper constructs exact CLI arguments
        with mock.patch("qlang.invoke_qlang_json", return_value={"backend": "mps", "numQubits": 40}) as mocked:
            res = qlang.mps("let q: QRegister = QRegister(40);", max_bond=64, cutoff=1e-10, shots=256, seed=9, bind=[0.5])
            self.assertEqual(res["backend"], "mps")
            mocked.assert_called_once_with(
                [
                    "mps",
                    "--code",
                    "let q: QRegister = QRegister(40);",
                    "--max-bond",
                    "64",
                    "--cutoff",
                    "1e-10",
                    "--shots",
                    "256",
                    "--seed",
                    "9",
                    "--bind",
                    "0.5",
                ]
            )

    def test_check_accepts_valid_and_rejects_no_cloning(self) -> None:
        ok = check("let q: Qubit = Qubit(); q.h(); let m: Measurement = measure(q);")
        self.assertIn("OK", ok)

        with self.assertRaises(QlangError) as ctx:
            check("let q: Qubit = Qubit(); cx(q, q);")
        self.assertIn("NoCloningViolation", str(ctx.exception))

        # Verify runtime remains healthy and leak-free after an error path
        ok_after = check("let q: Qubit = Qubit(); q.x();")
        self.assertIn("OK", ok_after)

    def test_eval_source_static_dynamic_and_parametric(self) -> None:
        # 1. Static Bell pair
        bell_src = (
            "let q0: Qubit = Qubit();\n"
            "let q1: Qubit = Qubit();\n"
            "q0.h();\n"
            "q0.cx(q1);\n"
            "let out: Measurement = measure(q0, q1);"
        )
        bell = eval_source(bell_src, shots=512, seed=42)
        self.assertEqual(bell["numQubits"], 2)
        probs = bell["outcomes"][0]["probabilities"]
        self.assertAlmostEqual(probs[0b00], 0.5, places=6)
        self.assertAlmostEqual(probs[0b11], 0.5, places=6)

        # 2. Dynamic mid-circuit measurement teleportation + reset
        teleport_src = "\n".join(
            [
                "let q0: Qubit = Qubit();",
                "let q1: Qubit = Qubit();",
                "let q2: Qubit = Qubit();",
                "q0.ry(1.1);",
                "q1.h();",
                "q1.cx(q2);",
                "q0.cx(q1);",
                "q0.h();",
                "let b0: Bit = q0.measureBit();",
                "let b1: Bit = q1.measureBit();",
                "if (b1 == 1) { q2.x(); }",
                "if (b0 == 1) { q2.z(); }",
                "q0.reset();",
                "q0.x();",
                "q2.ry(-1.1);",
                "let verified: Measurement = measure(q2);",
                "let reused: Measurement = measure(q0);",
            ]
        )
        tele = eval_source(teleport_src, shots=256, seed=7)
        self.assertAlmostEqual(tele["outcomes"][0]["probabilities"][0], 1.0, places=6)
        self.assertAlmostEqual(tele["outcomes"][1]["probabilities"][1], 1.0, places=6)

        # 3. Parametric ansatz with --bind
        param_src = "\n".join(
            [
                "param theta: Float[2];",
                "let q: QRegister = QRegister(2);",
                "q[0].ry(theta[0]);",
                "q[0].cx(q[1]);",
                "q[1].rz(theta[1]);",
                "let out: Measurement = q.measureAll();",
            ]
        )
        bound = eval_source(param_src, bind=[math.pi, 0.5], shots=128, seed=7)
        self.assertAlmostEqual(bound["outcomes"][0]["probabilities"][0b11], 1.0, places=6)

    def test_to_qasm_and_verify(self) -> None:
        src = "let q: Qubit = Qubit(); h(q); h(q); x(q); let m: Measurement = measure(q);"
        qasm = to_qasm(src)
        self.assertTrue(qasm.startswith("OPENQASM 3.0;"))
        self.assertIn("x q[0];", qasm)

        rep = verify(src)
        self.assertTrue(rep["verified"])
        self.assertAlmostEqual(rep["fidelity"], 1.0, places=10)
        self.assertEqual(rep["gatesBefore"], 3)
        self.assertEqual(rep["gatesAfter"], 1)

    def test_100_qubit_ghz_stabilizer_and_verify_symbolic(self) -> None:
        ghz100 = "\n".join(
            [
                "let q: QRegister = QRegister(100);",
                "q[0].h();",
                "for (let i = 0; i < 99; i++) { q[i].cx(q[i + 1]); }",
                "let out: Measurement = q.measureAll();",
            ]
        )
        stab = stabilizer(ghz100, shots=32, seed=42)
        self.assertEqual(stab["backend"], "chp_stabilizer")
        self.assertEqual(stab["numQubits"], 100)
        keys = list(stab["readouts"][0]["counts"].keys())
        self.assertTrue(all(k in ("0" * 100, "1" * 100) for k in keys))

        sym = verify_symbolic(ghz100)
        self.assertTrue(sym["verified"])
        self.assertEqual(sym["status"], "proven_equivalent")
        self.assertEqual(sym["numQubits"], 100)

    def test_transpile_dynamic_dd_and_walk_zero_stub_resources(self) -> None:
        # Dynamic teleportation + dynamical decoupling on linear ibm-heron
        dyn_src = "\n".join(
            [
                "let q0: Qubit = Qubit();",
                "let q1: Qubit = Qubit();",
                "let q2: Qubit = Qubit();",
                "q0.ry(1.1);",
                "q1.h();",
                "q1.cx(q2);",
                "q0.cx(q1);",
                "q0.h();",
                "let b0: Bit = q0.measureBit();",
                "let b1: Bit = q1.measureBit();",
                "if (b1 == 1) { q2.x(); }",
                "if (b0 == 1) { q2.z(); }",
                "let out: Measurement = measure(q2);",
            ]
        )
        dyn_tr = transpile(dyn_src, target="linear", basis="ibm-heron", dd=True)
        self.assertIn("if (", dyn_tr["openQasm3"])
        self.assertGreaterEqual(dyn_tr["resources"].get("midCircuitMeasurements", 0), 2)
        self.assertGreater(dyn_tr["resources"].get("estimatedDurationNs", 0.0), 1000.0)

        # Quantum walk Abstraction Cliff warning + zero-stub heavy-hex transpilation
        walk_src = (
            "let g: Graph = Graph.complete(4);\n"
            "let walk: WalkResult = g.quantumWalk(marked: [3], steps: 1);"
        )
        res = resources(walk_src, target="heavy-hex", basis="ibm-heron")
        self.assertGreater(res["resources"]["opaqueUnitaryCount"], 0)
        self.assertTrue(
            any("Abstraction Cliff" in w for w in res["resources"]["warnings"])
        )

        walk_tr = transpile(walk_src, target="heavy-hex", basis="ibm-heron")
        self.assertEqual(walk_tr["physicalQubits"], 16)
        self.assertEqual(walk_tr["resources"]["opaqueUnitaryCount"], 0)
        self.assertTrue(walk_tr["openQasm3"].startswith("OPENQASM 3.0;"))
        self.assertNotIn("{ }", walk_tr["openQasm3"])
        self.assertIn("cz ", walk_tr["openQasm3"])

    def test_param_shift_and_pebble(self) -> None:
        param_src = "\n".join(
            [
                "param theta: Float[2];",
                "let q: QRegister = QRegister(2);",
                "q[0].ry(theta[0]);",
                "q[0].cx(q[1]);",
                "q[1].rz(theta[1]);",
                "let out: Measurement = q.measureAll();",
            ]
        )
        ps = param_shift(param_src, 0, [0.7, 0.3], shots=128, seed=7)
        self.assertAlmostEqual(ps["gradientExpectationZ0"], -math.sin(0.7), places=6)

        pb = pebble(8, budget=4)
        self.assertEqual(pb["minAncillas"], 3)
        self.assertEqual(pb["peakAncillas"], 4)
        self.assertEqual(pb["totalSteps"], 21)
        self.assertEqual(pb["gateOptimalSteps"], 15)
        self.assertEqual(pb["ancillaSavings"], 3)

    def test_graph_high_level_helpers(self) -> None:
        g4 = Graph.complete(4)
        walk = g4.quantum_walk(marked=[3], steps=2, shots=1024, seed=42)
        self.assertEqual(walk["algorithm"], "discrete")
        self.assertEqual(walk["mostLikelyVertex"], 3)
        self.assertAlmostEqual(walk["markedSuccessProbability"], 25 / 36, places=6)
        self.assertTrue(walk["openQasm3"].startswith("OPENQASM 3.0;"))

        cwalk = g4.continuous_quantum_walk(marked=[1], time=math.pi, shots=512, seed=7)
        self.assertEqual(cwalk["algorithm"], "continuous")
        self.assertEqual(cwalk["mostLikelyVertex"], 1)
        self.assertAlmostEqual(cwalk["markedSuccessProbability"], 1.0, places=6)

        c4 = Graph.cycle(4)
        gs = c4.to_graph_state()
        self.assertTrue(gs["allStabilizersVerified"])
        self.assertEqual(gs["numVertices"], 4)

        mc = c4.max_cut_adiabatic(time=10.0, steps=64)
        self.assertEqual(mc["optimalCutValue"], 4)
        self.assertEqual(mc["bestCutValue"], 4)

        q3 = Graph.hypercube(3)
        self.assertEqual(q3.num_vertices, 8)
        self.assertEqual(len(q3.edges), 12)

        custom = Graph.from_edges(3, [(0, 1), (1, 2)])
        self.assertEqual(custom.num_vertices, 3)
        self.assertEqual(len(custom.edges), 2)

        # Boundary validation
        with self.assertRaises(ValueError):
            Graph.complete(1)
        with self.assertRaises(ValueError):
            Graph.cycle(2)
        with self.assertRaises(ValueError):
            Graph.hypercube(0)
        with self.assertRaises(ValueError):
            Graph.from_edges(2, [(0, 5)])


class TestJupyterMagics(unittest.TestCase):
    """Tests standalone `%%qlang` and `%qlang` magic execution, namespace binding, and HTML output."""

    def test_cell_magic_flags_var_binding_and_html_warnings(self) -> None:
        user_ns: dict[str, Any] = {}

        # 1. Parametric --run with --bind and --var
        param_cell = (
            "param theta: Float[1];\n"
            "let q: Qubit = Qubit();\n"
            "q.ry(theta[0]);\n"
            "let m: Measurement = measure(q);\n"
        )
        run_res = execute_cell_magic(
            f"--run --bind {math.pi} --shots 128 --seed 7 --var sim_out",
            param_cell,
            user_ns=user_ns,
        )
        self.assertEqual(run_res.mode, "run")
        self.assertIn("sim_out", user_ns)
        self.assertAlmostEqual(user_ns["sim_out"]["outcomes"][0]["probabilities"][1], 1.0, places=6)
        run_html = run_res._repr_html_()
        self.assertIn("q-lang", run_html)
        self.assertIn("native_cdylib", run_html)
        self.assertIn("Qubits", run_html)

        # 2. --resources renders highlighted Abstraction Cliff warning in _repr_html_()
        walk_cell = (
            "let g: Graph = Graph.complete(4);\n"
            "let walk: WalkResult = g.quantumWalk(marked: [3], steps: 1);\n"
        )
        res_magic = execute_cell_magic(
            "--resources --target heavy-hex --basis ibm-heron --var res_out",
            walk_cell,
            user_ns=user_ns,
        )
        self.assertEqual(res_magic.mode, "resources")
        self.assertIn("res_out", user_ns)
        res_html = res_magic._repr_html_()
        self.assertIn("Abstraction Cliff Warning", res_html)
        self.assertIn("Hardware &amp; Abstraction Cliff Diagnostics", res_html)

        # 3. --transpile with --dd and --qasm modes
        bell_cell = "let q0: Qubit = Qubit(); let q1: Qubit = Qubit(); q0.h(); q0.cx(q1); let m: Measurement = measure(q0, q1);"
        tr_magic = execute_cell_magic(
            "--transpile --target heavy-hex --basis ibm-heron --dd --var tr_out",
            bell_cell,
            user_ns=user_ns,
        )
        self.assertEqual(tr_magic.mode, "transpile")
        self.assertTrue(user_ns["tr_out"]["openQasm3"].startswith("OPENQASM 3.0;"))
        self.assertIn("SWAPs", tr_magic._repr_html_())

        qasm_magic = execute_cell_magic("--qasm --var qasm_out", bell_cell, user_ns=user_ns)
        self.assertEqual(qasm_magic.mode, "qasm")
        self.assertTrue(user_ns["qasm_out"].startswith("OPENQASM 3.0;"))

        # 4. --stabilizer and --verify-symbolic
        stab_magic = execute_cell_magic(
            "--stabilizer --shots 64 --seed 42 --var stab_out",
            bell_cell,
            user_ns=user_ns,
        )
        self.assertEqual(stab_magic.mode, "stabilizer")
        self.assertEqual(user_ns["stab_out"]["backend"], "chp_stabilizer")

        sym_magic = execute_cell_magic("--verify-symbolic --var sym_out", bell_cell, user_ns=user_ns)
        self.assertEqual(sym_magic.mode, "verify_symbolic")
        self.assertTrue(user_ns["sym_out"]["verified"])

        # 5. Line magic syntax
        line_res = execute_line_magic(
            "--qasm -- let q: Qubit = Qubit(); q.x(); let m: Measurement = measure(q);",
            user_ns=user_ns,
        )
        self.assertEqual(line_res.mode, "qasm")
        self.assertIn("x q[0];", line_res.data)

        # 6. Conflicting flags and invalid --var identifier rejected cleanly
        with self.assertRaises(ValueError):
            execute_cell_magic("--run --qasm", bell_cell, user_ns=user_ns)
        with self.assertRaises(ValueError):
            execute_cell_magic("--var 123invalid", bell_cell, user_ns=user_ns)


class TestCloudQpuProviders(unittest.TestCase):
    """Offline mocked contract tests for Qiskit, IBM Quantum Runtime, Amazon Braket, and IonQ."""

    WALK_SRC = (
        "let g: Graph = Graph.complete(4);\n"
        "let walk: WalkResult = g.quantumWalk(marked: [3], steps: 1);"
    )
    BELL_SRC = (
        "let q0: Qubit = Qubit();\n"
        "let q1: Qubit = Qubit();\n"
        "q0.h();\n"
        "q0.cx(q1);\n"
        "let out: Measurement = measure(q0, q1);"
    )

    def test_to_qiskit_circuit_injected_loader_and_zero_stub_transpile(self) -> None:
        captured: list[str] = []

        def fake_qiskit_loads(qasm: str) -> dict[str, Any]:
            captured.append(qasm)
            return {"type": "FakeQuantumCircuit", "qasm": qasm}

        qc = to_qiskit_circuit(
            self.WALK_SRC,
            transpile_target="heavy-hex",
            basis="ibm-heron",
            dd=True,
            qiskit_qasm3_loader=fake_qiskit_loads,
        )
        self.assertEqual(qc["type"], "FakeQuantumCircuit")
        self.assertEqual(len(captured), 1)
        self.assertTrue(captured[0].startswith("OPENQASM 3.0;"))
        self.assertNotIn("{ }", captured[0])
        self.assertIn("cz ", captured[0])

    def test_to_braket_program_injected_cls_and_dict_fallback(self) -> None:
        class FakeBraketProgram:
            def __init__(self, *, source: str) -> None:
                self.source = source

        prog = to_braket_program(
            self.BELL_SRC,
            target="all-to-all",
            basis="ionq",
            braket_program_cls=FakeBraketProgram,
        )
        self.assertIsInstance(prog, FakeBraketProgram)
        self.assertTrue(prog.source.startswith("OPENQASM 3.0;"))
        self.assertNotIn("{ }", prog.source)

        # Without optional amazon-braket-sdk installed, returns schema-compliant dict
        fallback_prog = to_braket_program(self.BELL_SRC)
        if isinstance(fallback_prog, dict):
            self.assertEqual(
                fallback_prog["braketSchemaHeader"]["name"],
                "braket.ir.openqasm.program",
            )
            self.assertTrue(fallback_prog["source"].startswith("OPENQASM 3.0;"))

    def test_build_ibm_runtime_payload_validates_basis_and_preserves_warnings(self) -> None:
        payload = build_ibm_runtime_payload(
            self.WALK_SRC,
            backend_name="ibm_torino",
            target="heavy-hex",
            basis="ibm-heron",
            shots=2048,
            dd=True,
        )
        self.assertEqual(payload["program_id"], "sampler")
        self.assertEqual(payload["backend"], "ibm_torino")
        self.assertEqual(payload["params"]["version"], 2)
        self.assertEqual(payload["params"]["options"]["default_shots"], 2048)

        qasm = payload["params"]["pubs"][0][0]
        self.assertTrue(qasm.startswith("OPENQASM 3.0;"))
        self.assertNotIn("{ }", qasm)
        self.assertIn("cz ", qasm)
        self.assertEqual(payload["metadata"]["resources"]["opaqueUnitaryCount"], 0)
        self.assertTrue(
            any("Abstraction Cliff" in w for w in payload["metadata"]["warnings"])
        )

        # Reject non-IBM native basis
        with self.assertRaises(ValueError):
            build_ibm_runtime_payload(self.BELL_SRC, basis="ionq")
        with self.assertRaises(ValueError):
            build_ibm_runtime_payload(self.BELL_SRC, shots=0)

    def test_build_braket_task_payload(self) -> None:
        arn = "arn:aws:braket:::device/quantum-simulator/amazon/sv1"
        payload = build_braket_task_payload(
            self.BELL_SRC,
            device_arn=arn,
            target="all-to-all",
            basis="ionq",
            shots=512,
        )
        self.assertEqual(payload["deviceArn"], arn)
        self.assertEqual(payload["shots"], 512)
        self.assertEqual(
            payload["action"]["braketSchemaHeader"]["name"],
            "braket.ir.openqasm.program",
        )
        self.assertTrue(payload["action"]["source"].startswith("OPENQASM 3.0;"))
        self.assertNotIn("{ }", payload["action"]["source"])

    def test_build_and_submit_ionq_job_http_contract_and_error_handling(self) -> None:
        payload = build_ionq_job_payload(
            self.WALK_SRC,
            target_backend="simulator",
            shots=1024,
            name="walk_k4_ionq",
        )
        self.assertEqual(payload["lang"], "qasm3")
        self.assertEqual(payload["target"], "simulator")
        self.assertEqual(payload["name"], "walk_k4_ionq")
        self.assertEqual(payload["shots"], 1024)
        self.assertTrue(payload["body"].startswith("OPENQASM 3.0;"))
        self.assertNotIn("{ }", payload["body"])

        captured_req: dict[str, Any] = {}

        def fake_opener(req: Any, timeout: float = 30.0) -> _MockHttpResponse:
            captured_req["url"] = req.full_url
            captured_req["method"] = req.get_method()
            captured_req["headers"] = {k.lower(): v for k, v in req.header_items()}
            captured_req["body"] = json.loads(req.data.decode("utf-8"))
            captured_req["timeout"] = timeout
            return _MockHttpResponse(200, json.dumps({"id": "ionq-job-123", "status": "submitted"}))

        resp = submit_ionq_job(
            payload,
            "test-secret-key",
            base_url="https://api.ionq.co/v0.3/",
            http_opener=fake_opener,
        )
        self.assertEqual(resp["id"], "ionq-job-123")
        self.assertEqual(resp["status"], "submitted")
        self.assertEqual(captured_req["url"], "https://api.ionq.co/v0.3/jobs")
        self.assertEqual(captured_req["method"], "POST")
        self.assertEqual(captured_req["headers"]["authorization"], "apiKey test-secret-key")
        self.assertEqual(captured_req["headers"]["content-type"], "application/json")
        self.assertTrue(captured_req["body"]["body"].startswith("OPENQASM 3.0;"))
        self.assertNotIn("{ }", captured_req["body"]["body"])

        # HTTP error status (via urllib HTTPError)
        def error_opener(req: Any, timeout: float = 30.0) -> Any:
            raise urllib.error.HTTPError(
                req.full_url,
                401,
                "Unauthorized",
                hdrs={},  # type: ignore[arg-type]
                fp=io.BytesIO(b'{"error":"invalid_api_key"}'),
            )

        with self.assertRaises(QlangProviderError) as ctx:
            submit_ionq_job(payload, "bad-key", http_opener=error_opener)
        self.assertIn("401", str(ctx.exception))
        self.assertIn("invalid_api_key", str(ctx.exception))

        # Non-2xx response object without exception
        def status_500_opener(req: Any, timeout: float = 30.0) -> _MockHttpResponse:
            return _MockHttpResponse(503, '{"error":"backend_busy"}')

        with self.assertRaises(QlangProviderError) as ctx503:
            submit_ionq_job(payload, "key", http_opener=status_500_opener)
        self.assertIn("503", str(ctx503.exception))


    def test_17_mps_64_qubit_non_clifford_native_cdylib(self) -> None:
        """Executes a 64-qubit non-Clifford circuit via Milestone 8 MPS over native q_lang.dll."""
        src64 = "\n".join(
            [
                "let q: QRegister = QRegister(64);",
                "for (let i = 0; i < 64; i++) { q[i].ry(0.7); q[i].t(); }",
                "for (let i = 0; i < 63; i++) { q[i].cx(q[i + 1]); }",
                "let out: Measurement = q.measureAll();",
            ]
        )
        rep = qlang.mps(src64, max_bond=16, shots=32, seed=42)
        self.assertEqual(rep["backend"], "mps_tensor_network")
        self.assertEqual(rep["numQubits"], 64)
        self.assertGreater(rep["fidelityLowerBound"], 0.999999)
        self.assertEqual(len(rep["zExpectations"]), 64)
        self.assertAlmostEqual(rep["zExpectations"][0], math.cos(0.7), places=6)
        self.assertGreater(rep["maxEntanglementEntropy"], 0.0)


    def test_18_manybody_aklt_parent_spt_and_dmrg_native_cdylib(self) -> None:
        """Runs 4EU+ Many-Body MPS Theory, Parent Hamiltonians, SPT H^2, and Two-Site DMRG via q_lang.dll."""
        insp = qlang.manybody_inspect("aklt", max_block=3)
        self.assertTrue(insp["injectivity"]["isInjective"])
        self.assertEqual(insp["injectivity"]["injectivityLength"], 2)
        self.assertAlmostEqual(
            insp["transferMatrix"]["correlationLength"], 1.0 / math.log(3.0), places=6
        )

        parent = qlang.manybody_parent("aklt", block=2, sites=4)
        self.assertTrue(parent["isProjector"])
        self.assertTrue(parent["isFrustrationFree"])
        self.assertEqual(parent["periodicGroundDegeneracy"], 1)
        self.assertEqual(parent["openGroundDegeneracy"], 4)

        spt = qlang.manybody_spt("aklt", max_r=5)
        self.assertTrue(spt["isNontrivialSpt"])
        self.assertAlmostEqual(spt["cocycleInvariant"], -1.0, places=8)
        self.assertAlmostEqual(spt["stringOrder"][-1]["value"], 4.0 / 9.0, places=8)

        dmrg = qlang.manybody_dmrg("aklt", sites=6, max_bond=8, sweeps=6, seed=42)
        self.assertAlmostEqual(dmrg["groundEnergy"], 0.0, places=8)
        self.assertTrue(dmrg["isEntanglementSpectrumDegenerate"])


if __name__ == "__main__":
    unittest.main()
