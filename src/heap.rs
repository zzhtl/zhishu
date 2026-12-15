//! Tuning of glibc's allocator for the resident process. Both functions do nothing on other
//! platforms and C libraries.

/// Environment variable with the number of malloc arenas glibc may create
/// (`limit_arenas`); 0 leaves glibc's own limit.
pub const ARENA_VARIABLE: &str = "ZHISHU_MALLOC_ARENA_MAX";

/// The arena limit when neither `ARENA_VARIABLE` nor glibc's `MALLOC_ARENA_MAX` is set.
pub const DEFAULT_ARENAS: i32 = 2;

/// Limits how many malloc arenas glibc creates. By default threads that allocate at the same
/// time get arenas of their own, up to eight per core, and memory freed in an arena is kept
/// for later allocations in that arena; with the query, writer, ONNX Runtime and Lance threads
/// this left tens of MB more resident than two arenas do. Must run before the process starts
/// a thread. `MALLOC_ARENA_MAX`, when set, is left to glibc.
pub fn limit_arenas() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    if let Some(arenas) = arena_limit(std::env::var_os(ARENA_VARIABLE).as_deref(), std::env::var_os("MALLOC_ARENA_MAX").is_some()) {
        const M_ARENA_MAX: std::ffi::c_int = -8;
        unsafe extern "C" { fn mallopt(parameter: std::ffi::c_int, value: std::ffi::c_int) -> std::ffi::c_int; }
        // SAFETY: mallopt takes no pointers; the caller runs before any other thread exists.
        unsafe { mallopt(M_ARENA_MAX, arenas); }
    }
}

/// The arena limit to set, from `ARENA_VARIABLE` and whether `MALLOC_ARENA_MAX` is set; None
/// leaves glibc's limit.
#[cfg_attr(not(all(target_os = "linux", target_env = "gnu")), allow(dead_code))]
fn arena_limit(setting: Option<&std::ffi::OsStr>, glibc_variable: bool) -> Option<i32> {
    let Some(setting) = setting else { return (!glibc_variable).then_some(DEFAULT_ARENAS) };
    match setting.to_str().and_then(|value| value.trim().parse::<i32>().ok()) {
        Some(0) => None,
        Some(arenas) if arenas > 0 => Some(arenas),
        _ => {
            eprintln!("{ARENA_VARIABLE} must be a whole number of arenas, 0 for glibc's limit; using {DEFAULT_ARENAS}");
            Some(DEFAULT_ARENAS)
        }
    }
}

/// Hands memory that glibc keeps in its arenas after it was freed back to the system: after a
/// model was released or loaded, or a large structure was replaced, most of it would otherwise
/// stay resident.
pub fn trim() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        unsafe extern "C" { fn malloc_trim(pad: usize) -> std::ffi::c_int; }
        // SAFETY: malloc_trim takes no pointers and may be called from any thread at any time.
        unsafe { malloc_trim(0); }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsStr;

    #[test]
    fn arena_limit_defaults_to_two_and_follows_the_variables() {
        assert_eq!(arena_limit(None, false), Some(DEFAULT_ARENAS));
        assert_eq!(arena_limit(None, true), None, "MALLOC_ARENA_MAX is left to glibc");
        assert_eq!(arena_limit(Some(OsStr::new("0")), false), None);
        assert_eq!(arena_limit(Some(OsStr::new(" 4 ")), true), Some(4), "{ARENA_VARIABLE} wins over MALLOC_ARENA_MAX");
        assert_eq!(arena_limit(Some(OsStr::new("1")), false), Some(1));
        for invalid in ["", "-1", "two", "2.5"] { assert_eq!(arena_limit(Some(OsStr::new(invalid)), false), Some(DEFAULT_ARENAS), "{invalid:?}"); }
    }
}
