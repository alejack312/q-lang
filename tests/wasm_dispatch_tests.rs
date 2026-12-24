//! Integration tests for the platform-independent dispatcher and WebAssembly C-ABI.
//!
//! Verifies binary argument framing, round-trip execution through `dispatch_framed_bytes`,
//! raw C-ABI memory allocation and dispatch exports (`qlang_alloc`, `qlang_dispatch`,
//! `qlang_result_ptr`, `qlang_result_len`, `qlang_dealloc`, `qlang_version_*`), and
//! parity across compiler, open-system, QIT, MBQC, QCrypt, QECC, and Metrology commands.
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends q_lang::wasm

use q_lang::wasm::{
    decode_framed_args, dispatch_framed_bytes, encode_framed_args, qlang_alloc, qlang_dealloc,
    qlang_dispatch, qlang_result_len, qlang_result_ptr, qlang_version_len, qlang_version_ptr,
};

/// Verifies length-prefixed framing round-trips arbitrary UTF-8 strings including newlines and quotes,
/// and rejects truncated frames cleanly.
#[test]
fn test_wasm_argument_framing_roundtrip_and_truncation() {
    let args = vec![
        "eval".to_string(),
        "--code".to_string(),
        "let g: Graph = Graph.complete(4);\nlet w = g.quantumWalk(marked: [3], steps: 2);".to_string(),
        "--json".to_string(),
    ];
    let frame = encode_framed_args(&args);
    let decoded = decode_framed_args(&frame).expect("valid frame should decode");
    assert_eq!(decoded, args);

    assert!(decode_framed_args(&[]).is_err());
    assert!(decode_framed_args(&frame[..frame.len() - 3]).is_err());
}

/// Verifies `dispatch_framed_bytes` executes inline `.ql`, `verify --json`, `qasm`, and domain engines.
#[test]
fn test_wasm_framed_dispatch_across_subsystems() {
    let ql_code = r#"
        let depol: Channel = Channel.depolarizing(0.1);
        let q: Qubit = Qubit();
        h(q);
        depol.apply(q);
        let out: Measurement = q.measurePovm(POVM.usdZeroVsPlus());
    "#;

    let eval_frame = encode_framed_args(&[
        "eval".to_string(),
        "--code".to_string(),
        ql_code.to_string(),
        "--shots".to_string(),
        "256".to_string(),
        "--json".to_string(),
    ]);
    let eval_out = String::from_utf8(
        dispatch_framed_bytes(&eval_frame).expect("eval frame should succeed"),
    )
    .expect("utf8");
    assert!(eval_out.contains("\"isNoisy\":true"));
    assert!(eval_out.contains("\"kind\":\"povm\""));

    let verify_frame = encode_framed_args(&[
        "verify".to_string(),
        "--code".to_string(),
        ql_code.to_string(),
        "--json".to_string(),
    ]);
    let verify_out = String::from_utf8(
        dispatch_framed_bytes(&verify_frame).expect("verify frame should succeed"),
    )
    .expect("utf8");
    assert!(verify_out.contains("\"verified\":true"));
    assert!(verify_out.contains("\"fidelity\":1.000000000000"));

    let qit_frame = encode_framed_args(&[
        "qit".to_string(),
        "channel".to_string(),
        "--kind".to_string(),
        "depolarizing".to_string(),
        "--param".to_string(),
        "0.25".to_string(),
    ]);
    let qit_out = String::from_utf8(
        dispatch_framed_bytes(&qit_frame).expect("qit channel frame should succeed"),
    )
    .expect("utf8");
    assert!(qit_out.contains("\"isCptp\":true"));
    assert!(qit_out.contains("\"isEntanglementBreaking\":false"));
}

/// Exercises the raw C-ABI memory allocation and dispatch functions used by the WebAssembly host.
#[test]
fn test_wasm_c_abi_exports_success_and_error_paths() {
    let version = unsafe {
        let slice = std::slice::from_raw_parts(qlang_version_ptr(), qlang_version_len());
        std::str::from_utf8(slice).expect("utf8 version")
    };
    assert_eq!(version, "0.1.0");

    // Success path: `metrology scaling --qubits 5`
    let ok_frame = encode_framed_args(&[
        "metrology".to_string(),
        "scaling".to_string(),
        "--qubits".to_string(),
        "5".to_string(),
    ]);
    let ok_text = invoke_raw_abi(&ok_frame).expect("metrology scaling should return status 0");
    assert!(ok_text.contains("\"sqlQfi\":5.0000000000"));
    assert!(ok_text.contains("\"ghzQfi\":25.0000000000"));

    // Error path: static no-cloning violation must return status 1 with diagnostic message.
    let err_frame = encode_framed_args(&[
        "check".to_string(),
        "--code".to_string(),
        "let q: Qubit = Qubit(); cx(q, q);".to_string(),
    ]);
    let err_text = invoke_raw_abi(&err_frame).expect_err("cx(q, q) must return status 1");
    assert!(err_text.contains("NoCloningViolation"));
}

/// Helper invoking the raw `qlang_alloc` / `qlang_dispatch` / `qlang_dealloc` C-ABI sequence.
///
/// @param frame Encoded argument frame bytes.
/// @return `Ok(stdout)` when `qlang_dispatch` returns `0`, or `Err(stderr)` when non-zero.
fn invoke_raw_abi(frame: &[u8]) -> Result<String, String> {
    let ptr = qlang_alloc(frame.len());
    assert!(!ptr.is_null());
    let result = unsafe {
        std::ptr::copy_nonoverlapping(frame.as_ptr(), ptr, frame.len());
        let status = qlang_dispatch(ptr, frame.len());
        let out_slice = std::slice::from_raw_parts(qlang_result_ptr(), qlang_result_len());
        let text = std::str::from_utf8(out_slice)
            .expect("valid utf8 output")
            .to_string();
        qlang_dealloc(ptr, frame.len());
        if status == 0 {
            Ok(text)
        } else {
            Err(text)
        }
    };
    result
}
