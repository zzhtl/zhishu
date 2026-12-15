fn main() {
    // Before any thread starts.
    zhishu::heap::limit_arenas();
    #[cfg(feature = "server")]
    for (key, value) in [("LANCE_CPU_THREADS", "2"), ("LANCE_MEM_POOL_SIZE", "268435456"), ("LANCE_MAX_TEMP_DIRECTORY_SIZE", "8589934592"), ("RAYON_NUM_THREADS", "2")] {
        if std::env::var_os(key).is_none() {
            // SAFETY: this executable is still single-threaded, before argument
            // dispatch, model initialization, HTTP clients or database runtimes.
            unsafe { std::env::set_var(key, value); }
        }
    }
    std::process::exit(zhishu::cli::run());
}
