// SPDX-License-Identifier: GPL-3.0-only
//! The few Objective-C runtime and Metal calls Zebra needs, bound by hand.
//!
//! Every Metal call is `objc_msgSend(receiver, selector, args...)` cast to the
//! method's real C signature (the documented way to call it on arm64 and x86_64).
//! None of the methods used here returns a struct, so no `_stret` variant is needed.

#![allow(clippy::missing_safety_doc)]

use std::ffi::{c_char, c_void, CStr, CString};

pub type Id = *mut c_void;
pub type Sel = *const c_void;

#[link(name = "objc")]
extern "C" {
    pub fn objc_msgSend();
    fn sel_registerName(name: *const c_char) -> Sel;
    fn objc_getClass(name: *const c_char) -> Id;
    pub fn objc_autoreleasePoolPush() -> *mut c_void;
    pub fn objc_autoreleasePoolPop(pool: *mut c_void);
}

#[link(name = "Foundation", kind = "framework")]
extern "C" {}

// A command-line program must link CoreGraphics for the default device to be found
// on some Macs.
#[link(name = "CoreGraphics", kind = "framework")]
extern "C" {}

#[link(name = "Metal", kind = "framework")]
extern "C" {
    pub fn MTLCreateSystemDefaultDevice() -> Id;
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MtlSize {
    pub w: usize,
    pub h: usize,
    pub d: usize,
}

pub fn sel(name: &str) -> Sel {
    let c = CString::new(name).unwrap();
    // SAFETY: a NUL-terminated name; the runtime interns it.
    unsafe { sel_registerName(c.as_ptr()) }
}

#[allow(dead_code)]
pub fn class(name: &str) -> Id {
    let c = CString::new(name).unwrap();
    // SAFETY: a NUL-terminated name.
    unsafe { objc_getClass(c.as_ptr()) }
}

/// `msg!(ReturnType; receiver, selector [, ArgType: value]...)`: one typed message send.
macro_rules! msg {
    ($ret:ty; $obj:expr, $sel:expr $(, $t:ty : $a:expr)*) => {{
        let f: unsafe extern "C" fn($crate::objc::Id, $crate::objc::Sel $(, $t)*) -> $ret =
            core::mem::transmute($crate::objc::objc_msgSend as unsafe extern "C" fn());
        f($obj, $sel $(, $a)*)
    }};
}
pub(crate) use msg;

/// An owned (+1) Objective-C object, released on drop.
pub struct Obj(pub Id);

// SAFETY: the Metal objects held this way (device, queue, pipeline states, buffers)
// are documented as safe to use from any thread.
unsafe impl Send for Obj {}
unsafe impl Sync for Obj {}

impl Drop for Obj {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: we own one reference.
            unsafe { msg!((); self.0, sel("release")) }
        }
    }
}

/// A new NSString (+1) holding `s`.
pub unsafe fn nsstring(s: &str) -> Obj {
    let alloc: Id = msg!(Id; class("NSString"), sel("alloc"));
    // 4 = NSUTF8StringEncoding
    Obj(msg!(Id; alloc, sel("initWithBytes:length:encoding:"), *const u8: s.as_ptr(), usize: s.len(), usize: 4))
}

/// An NSError's description.
pub unsafe fn error_text(err: Id) -> String {
    if err.is_null() {
        return "unknown error".into();
    }
    let d: Id = msg!(Id; err, sel("localizedDescription"));
    if d.is_null() {
        return "unknown error".into();
    }
    let p: *const c_char = msg!(*const c_char; d, sel("UTF8String"));
    if p.is_null() {
        return "unknown error".into();
    }
    CStr::from_ptr(p).to_string_lossy().into_owned()
}

/// Runs `f` inside an autorelease pool (command buffers and encoders are autoreleased).
pub fn pool<R>(f: impl FnOnce() -> R) -> R {
    struct Pop(*mut c_void);
    impl Drop for Pop {
        fn drop(&mut self) {
            // SAFETY: pops the pool pushed below, once.
            unsafe { objc_autoreleasePoolPop(self.0) }
        }
    }
    // SAFETY: push/pop are paired by the guard.
    let _g = Pop(unsafe { objc_autoreleasePoolPush() });
    f()
}
