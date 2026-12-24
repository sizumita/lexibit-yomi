//! Each WebAssembly instance owns one engine and two reusable exchange buffers.
//! Rust owns the allocations; callers never supply arbitrary raw pointers.
use crate::Engine;
use std::cell::RefCell;

#[derive(Default)]
struct Context {
    input: Vec<u8>,
    output: Vec<u8>,
    engine: Option<Engine>,
}

thread_local! {
    static STATE: RefCell<Context> = RefCell::default();
}

#[no_mangle]
pub extern "C" fn reserve(bytes: usize) -> *mut u8 {
    STATE.with_borrow_mut(|s| {
        s.input.resize(bytes, 0);
        s.input.as_mut_ptr()
    })
}

#[no_mangle]
pub extern "C" fn result_ptr() -> *const u8 {
    STATE.with_borrow(|s| s.output.as_ptr())
}

#[no_mangle]
pub extern "C" fn result_len() -> usize {
    STATE.with_borrow(|s| s.output.len())
}

fn run(f: impl FnOnce(&mut Context) -> Result<(), String>) -> u32 {
    STATE.with_borrow_mut(|state| {
        state.output.clear();
        match f(state) {
            Ok(()) => 0,
            Err(message) => {
                state.output = message.into_bytes();
                1
            }
        }
    })
}

#[no_mangle]
pub extern "C" fn load(dictionary_bytes: usize) -> u32 {
    run(|s| {
        let (dictionary, model) = s
            .input
            .split_at_checked(dictionary_bytes)
            .ok_or("invalid input lengths")?;
        s.engine = Some(Engine::load(dictionary, model)?);
        s.input = Vec::new();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn patch() -> u32 {
    run(|s| {
        s.engine
            .as_mut()
            .ok_or("engine not loaded")?
            .patch(&s.input)
    })
}

#[no_mangle]
pub extern "C" fn clear_patches() -> u32 {
    run(|s| {
        s.engine
            .as_mut()
            .ok_or("engine not loaded")?
            .clear_patches();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn read() -> u32 {
    run(|s| {
        let text = std::str::from_utf8(&s.input).map_err(|_| "invalid UTF-8")?;
        let output = s
            .engine
            .as_ref()
            .ok_or("engine not loaded")?
            .read_normalized(text)?;
        serde_json::to_writer(&mut s.output, &output).map_err(|e| e.to_string())
    })
}
