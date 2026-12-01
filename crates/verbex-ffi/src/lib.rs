//! C ABI. The contract is `include/verbex.h`; keep the two in sync.
//!
//! Ownership: every `char*` returned by this library is owned by the caller and
//! must be released with `verbex_string_free`. Extractors are released with
//! `verbex_extractor_free`. An extractor may be shared across threads.
//!
//! Errors: functions that can fail take `char** err`. On failure they return
//! NULL and, if `err` is non-NULL, store a message the caller must free.

#![allow(clippy::missing_safety_doc)]

use std::ffi::{c_char, CStr, CString};
use std::ptr;
use verbex_core::Extractor;

pub struct VerbexExtractor(Extractor);

fn set_err(err: *mut *mut c_char, msg: impl Into<String>) {
    if !err.is_null() {
        let s = CString::new(msg.into().replace('\0', " ")).unwrap_or_default();
        unsafe { *err = s.into_raw() };
    }
}

fn clear_err(err: *mut *mut c_char) {
    if !err.is_null() {
        unsafe { *err = ptr::null_mut() };
    }
}

fn boxed(r: verbex_core::Result<Extractor>, err: *mut *mut c_char) -> *mut VerbexExtractor {
    match r {
        Ok(e) => Box::into_raw(Box::new(VerbexExtractor(e))),
        Err(e) => {
            set_err(err, e.to_string());
            ptr::null_mut()
        }
    }
}

/// Loads a model from memory (`model`, `len` bytes). The bytes are copied.
#[no_mangle]
pub unsafe extern "C" fn verbex_extractor_new(model: *const u8, len: usize, err: *mut *mut c_char) -> *mut VerbexExtractor {
    clear_err(err);
    if model.is_null() {
        set_err(err, "model is NULL");
        return ptr::null_mut();
    }
    boxed(Extractor::from_bytes(std::slice::from_raw_parts(model, len)), err)
}

/// Loads a model from a UTF-8 file path.
#[no_mangle]
pub unsafe extern "C" fn verbex_extractor_open(path: *const c_char, err: *mut *mut c_char) -> *mut VerbexExtractor {
    clear_err(err);
    if path.is_null() {
        set_err(err, "path is NULL");
        return ptr::null_mut();
    }
    match CStr::from_ptr(path).to_str() {
        Ok(p) => boxed(Extractor::from_file(p), err),
        Err(_) => {
            set_err(err, "path is not valid UTF-8");
            ptr::null_mut()
        }
    }
}

/// Extracts from `text` (`text_len` bytes of UTF-8; need not be NUL-terminated)
/// with a NUL-terminated JSON Schema string. Returns the result JSON
/// `{"data":...,"provenance":[...],"warnings":[...],"missing_required":[...],"output_hash":"...","run_id":"..."}`.
#[no_mangle]
pub unsafe extern "C" fn verbex_extract(
    ex: *const VerbexExtractor,
    text: *const u8,
    text_len: usize,
    schema_json: *const c_char,
    err: *mut *mut c_char,
) -> *mut c_char {
    clear_err(err);
    if ex.is_null() || schema_json.is_null() || (text.is_null() && text_len > 0) {
        set_err(err, "NULL argument");
        return ptr::null_mut();
    }
    let bytes = if text_len == 0 { &[][..] } else { std::slice::from_raw_parts(text, text_len) };
    let Ok(text) = std::str::from_utf8(bytes) else {
        set_err(err, "text is not valid UTF-8");
        return ptr::null_mut();
    };
    let Ok(schema) = CStr::from_ptr(schema_json).to_str() else {
        set_err(err, "schema is not valid UTF-8");
        return ptr::null_mut();
    };
    match (*ex).0.extract(text, schema) {
        Ok(r) => CString::new(r.to_json()).map(CString::into_raw).unwrap_or_else(|_| {
            set_err(err, "result contained a NUL byte");
            ptr::null_mut()
        }),
        Err(e) => {
            set_err(err, e.to_string());
            ptr::null_mut()
        }
    }
}

/// SHA-256 of the loaded model file, as lowercase hex. Caller frees.
#[no_mangle]
pub unsafe extern "C" fn verbex_model_hash(ex: *const VerbexExtractor) -> *mut c_char {
    if ex.is_null() {
        return ptr::null_mut();
    }
    CString::new((*ex).0.model_hash()).map(CString::into_raw).unwrap_or(ptr::null_mut())
}

#[no_mangle]
pub unsafe extern "C" fn verbex_string_free(s: *mut c_char) {
    if !s.is_null() {
        drop(CString::from_raw(s));
    }
}

#[no_mangle]
pub unsafe extern "C" fn verbex_extractor_free(ex: *mut VerbexExtractor) {
    if !ex.is_null() {
        drop(Box::from_raw(ex));
    }
}

/// Engine version (static string; do not free).
#[no_mangle]
pub extern "C" fn verbex_engine_version() -> *const c_char {
    static V: &str = concat!(env!("CARGO_PKG_VERSION"), "\0");
    V.as_ptr() as *const c_char
}
