//! Zero-dependency WebAssembly (`wasm32-unknown-unknown`) linear-memory ABI for `q-lang`.
//!
//! Exposes a compact, self-contained C-ABI over WebAssembly linear memory so
//! browsers and Node.js runtimes can instantiate `q_lang.wasm` directly via the
//! standard WebAssembly JavaScript API without `wasm-bindgen`, npm toolchains,
//! or spawning native CLI child processes.
//!
//! Wire format for `qlang_dispatch`:
//! - Input buffer: `[u32_le argc] [u32_le len_0][utf8_0] ... [u32_le len_{k-1}][utf8_{k-1}]`
//! - Return code: `0` on success (UTF-8 stdout in result buffer), `1` on error (UTF-8 diagnostic)
//! - Host reads `(qlang_result_ptr(), qlang_result_len())` from exported `memory`.
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends dispatch, std::alloc, std::cell::RefCell

use crate::dispatch::dispatch_command;
use std::alloc::{alloc, dealloc, Layout};
use std::cell::RefCell;

/// Package version string exposed to WebAssembly hosts for runtime diagnostics.
const VERSION_BYTES: &[u8] = env!("CARGO_PKG_VERSION").as_bytes();

thread_local! {
    /// Holds the most recent UTF-8 response or error buffer produced by `qlang_dispatch`.
    static LAST_RESULT: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

/// Encodes a slice of UTF-8 argument strings into the length-prefixed binary wire format.
///
/// @param args Command and flag strings to serialize.
/// @return Framed byte buffer `[u32 count][u32 len_i][bytes_i]...`.
pub fn encode_framed_args(args: &[String]) -> Vec<u8> {
    let total_bytes: usize = 4 + args.iter().map(|s| 4 + s.len()).sum::<usize>();
    let mut buf = Vec::with_capacity(total_bytes);
    buf.extend_from_slice(&(args.len() as u32).to_le_bytes());
    for arg in args {
        let bytes = arg.as_bytes();
        buf.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
        buf.extend_from_slice(bytes);
    }
    buf
}

/// Decodes a length-prefixed binary argument frame into `Vec<String>`.
///
/// @param input Raw framed byte slice.
/// @return `Ok(Vec<String>)` on valid frame, or `Err(String)` if truncated or non-UTF-8.
pub fn decode_framed_args(input: &[u8]) -> Result<Vec<String>, String> {
    if input.len() < 4 {
        return Err("Truncated WASM argument frame: missing argument count".to_string());
    }
    let count = u32::from_le_bytes([input[0], input[1], input[2], input[3]]) as usize;
    let remaining = input.len() - 4;
    // Each argument consumes at least its 4-byte length prefix; cap preallocation against untrusted headers.
    if count > remaining / 4 {
        return Err(format!(
            "Truncated WASM argument frame: declared {} arguments in {} remaining bytes",
            count, remaining
        ));
    }
    let mut cursor = 4usize;
    let mut args = Vec::with_capacity(count);
    for idx in 0..count {
        if cursor + 4 > input.len() {
            return Err(format!(
                "Truncated WASM argument frame: missing length for arg {}",
                idx
            ));
        }
        let len = u32::from_le_bytes([
            input[cursor],
            input[cursor + 1],
            input[cursor + 2],
            input[cursor + 3],
        ]) as usize;
        cursor += 4;
        let Some(end) = cursor.checked_add(len) else {
            return Err(format!(
                "Invalid WASM argument frame: arg {} length overflow",
                idx
            ));
        };
        if end > input.len() {
            return Err(format!(
                "Truncated WASM argument frame: arg {} declared {} bytes but only {} remain",
                idx,
                len,
                input.len() - cursor
            ));
        }
        let slice = &input[cursor..end];
        let text = std::str::from_utf8(slice)
            .map_err(|e| format!("Invalid UTF-8 in WASM arg {}: {}", idx, e))?;
        args.push(text.to_string());
        cursor = end;
    }
    Ok(args)
}

/// Decodes a framed argument buffer and dispatches the `q-lang` command in-process.
///
/// @param input Length-prefixed binary argument frame.
/// @return `Ok(utf8_output_bytes)` or `Err(utf8_error_bytes)`.
pub fn dispatch_framed_bytes(input: &[u8]) -> Result<Vec<u8>, Vec<u8>> {
    let args = decode_framed_args(input).map_err(|e| e.into_bytes())?;
    dispatch_command(&args)
        .map(String::into_bytes)
        .map_err(String::into_bytes)
}

/// Allocates `size` bytes (alignment 1) inside WebAssembly linear memory for host writes.
///
/// @param size Byte length to allocate (at least 1 byte allocated internally).
/// @return Raw mutable pointer into linear memory (null on allocation failure).
#[no_mangle]
pub extern "C" fn qlang_alloc(size: usize) -> *mut u8 {
    let alloc_size = size.max(1);
    let Ok(layout) = Layout::from_size_align(alloc_size, 1) else {
        return std::ptr::null_mut();
    };
    // SAFETY: `alloc_size >= 1` and alignment 1 is always a valid power of two.
    unsafe { alloc(layout) }
}

/// Releases a buffer previously allocated by `qlang_alloc(size)`.
///
/// @param ptr Pointer returned by `qlang_alloc`.
/// @param size Exact byte length passed to `qlang_alloc`.
#[no_mangle]
pub unsafe extern "C" fn qlang_dealloc(ptr: *mut u8, size: usize) {
    if ptr.is_null() {
        return;
    }
    let alloc_size = size.max(1);
    if let Ok(layout) = Layout::from_size_align(alloc_size, 1) {
        dealloc(ptr, layout);
    }
}

/// Executes a framed `q-lang` command from linear memory and stores its UTF-8 result internally.
///
/// @param ptr Pointer to input frame allocated with `qlang_alloc`.
/// @param len Byte length of the input frame.
/// @return `0` on success, `1` on error. Read output via `qlang_result_ptr()` / `qlang_result_len()`.
#[no_mangle]
pub unsafe extern "C" fn qlang_dispatch(ptr: *const u8, len: usize) -> i32 {
    let input = if ptr.is_null() || len == 0 {
        &[][..]
    } else {
        std::slice::from_raw_parts(ptr, len)
    };
    match dispatch_framed_bytes(input) {
        Ok(bytes) => {
            LAST_RESULT.with(|slot| {
                *slot.borrow_mut() = bytes;
            });
            0
        }
        Err(bytes) => {
            LAST_RESULT.with(|slot| {
                *slot.borrow_mut() = bytes;
            });
            1
        }
    }
}

/// Returns a pointer to the UTF-8 output or error bytes from the last `qlang_dispatch` call.
///
/// @return Const pointer into linear memory valid until the next `qlang_dispatch` invocation.
#[no_mangle]
pub extern "C" fn qlang_result_ptr() -> *const u8 {
    LAST_RESULT.with(|slot| slot.borrow().as_ptr())
}

/// Returns the byte length of the UTF-8 output or error bytes from the last `qlang_dispatch` call.
///
/// @return Byte length.
#[no_mangle]
pub extern "C" fn qlang_result_len() -> usize {
    LAST_RESULT.with(|slot| slot.borrow().len())
}

/// Returns a pointer to the static UTF-8 `q-lang` package version string.
///
/// @return Const pointer to version bytes in linear memory.
#[no_mangle]
pub extern "C" fn qlang_version_ptr() -> *const u8 {
    VERSION_BYTES.as_ptr()
}

/// Returns the byte length of the static UTF-8 `q-lang` package version string.
///
/// @return Version byte length.
#[no_mangle]
pub extern "C" fn qlang_version_len() -> usize {
    VERSION_BYTES.len()
}
