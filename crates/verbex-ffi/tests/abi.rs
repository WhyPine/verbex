//! Exercises the C ABI exactly as a C caller would (raw pointers, ownership).

use std::ffi::{c_char, CStr, CString};
use std::ptr;
use verbex_c::*;

fn take(s: *mut c_char) -> String {
    assert!(!s.is_null());
    let out = unsafe { CStr::from_ptr(s) }.to_str().unwrap().to_string();
    unsafe { verbex_string_free(s) };
    out
}

#[test]
fn roundtrip_matches_rust_api() {
    let model = verbex_core::testing::random_model_bytes(&verbex_core::Config::tiny(), 7);
    let mut err: *mut c_char = ptr::null_mut();
    let ex = unsafe { verbex_extractor_new(model.as_ptr(), model.len(), &mut err) };
    assert!(!ex.is_null() && err.is_null());

    let text = "Invoice from ACME Corp, total $1,234.50 due 2024-03-12.";
    let schema = r#"{"type":"object","properties":{"vendor":{"type":"string"},"total":{"type":"number"}}}"#;
    let cschema = CString::new(schema).unwrap();
    let json = take(unsafe { verbex_extract(ex, text.as_ptr(), text.len(), cschema.as_ptr(), &mut err) });
    assert!(err.is_null());

    let expected = verbex_core::Extractor::from_bytes(&model).unwrap().extract(text, schema).unwrap().to_json();
    assert_eq!(json, expected, "C ABI must return exactly what the Rust API returns");

    let hash = take(unsafe { verbex_model_hash(ex) });
    assert_eq!(hash.len(), 64);
    unsafe { verbex_extractor_free(ex) };
}

#[test]
fn errors_are_reported_not_crashed() {
    let mut err: *mut c_char = ptr::null_mut();
    let bad = b"not a model";
    let ex = unsafe { verbex_extractor_new(bad.as_ptr(), bad.len(), &mut err) };
    assert!(ex.is_null());
    assert!(take(err).contains("bad magic"));

    let model = verbex_core::testing::random_model_bytes(&verbex_core::Config::tiny(), 1);
    let ex = unsafe { verbex_extractor_new(model.as_ptr(), model.len(), &mut err) };
    let bad_schema = CString::new(r#"{"type":"object","properties":{"a":{"type":"string","pattern":"x"}}}"#).unwrap();
    let out = unsafe { verbex_extract(ex, b"hi".as_ptr(), 2, bad_schema.as_ptr(), &mut err) };
    assert!(out.is_null());
    assert!(take(err).contains("unsupported keyword"));

    let schema = CString::new(r#"{"type":"object","properties":{"a":{"type":"string"}}}"#).unwrap();
    let invalid_utf8 = [0xffu8, 0xfe];
    let out = unsafe { verbex_extract(ex, invalid_utf8.as_ptr(), 2, schema.as_ptr(), &mut err) };
    assert!(out.is_null());
    assert!(take(err).contains("UTF-8"));

    let out = unsafe { verbex_extract(ex, ptr::null(), 0, schema.as_ptr(), &mut err) };
    assert!(err.is_null());
    take(out); // empty text is fine
    unsafe { verbex_extractor_free(ex) };
    unsafe { verbex_extractor_free(ptr::null_mut()) }; // NULL-safe
    assert_eq!(unsafe { CStr::from_ptr(verbex_engine_version()) }.to_str().unwrap(), verbex_core::ENGINE_VERSION);
}
