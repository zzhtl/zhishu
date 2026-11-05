use std::{env, fs, path::Path};

fn main() {
    println!("cargo:rerun-if-changed=web/dist");
    if env::var_os("CARGO_FEATURE_SERVER").is_none() { return; }
    let root = Path::new("web/dist");
    assert!(root.join("index.html").is_file(), "Build the web UI first: cd web && bun install --frozen-lockfile && bun run build");
    let mut assets = Vec::new();
    collect(root, root, &mut assets);
    assets.sort();
    let output_dir = std::path::PathBuf::from(env::var_os("OUT_DIR").expect("Cargo output directory"));
    let mut output = String::from("pub const WEB_ASSETS: &[(&str, &[u8])] = &[\n");
    for (name, path) in assets {
        // Keep a build-local snapshot: a later Vite build may remove old hashed
        // filenames while Rust is still compiling unrelated dependencies.
        let snapshot = output_dir.join("web-assets").join(&name);
        fs::create_dir_all(snapshot.parent().expect("Web asset parent")).expect("Create web snapshot directory");
        fs::copy(path, &snapshot).expect("Snapshot web asset; finish the web build before compiling Rust");
        output.push_str(&format!("({name:?}, include_bytes!({:?})),\n", snapshot.to_string_lossy()));
    }
    output.push_str("];\n");
    fs::write(output_dir.join("web_assets.rs"), output).expect("Write embedded web assets");
}

fn collect(root: &Path, directory: &Path, assets: &mut Vec<(String, String)>) {
    for entry in fs::read_dir(directory).expect("Read web build") {
        let path = entry.expect("Read web asset").path();
        if path.is_dir() { collect(root, &path, assets); }
        else {
            let name = path.strip_prefix(root).expect("Web asset prefix").to_string_lossy().replace('\\', "/");
            let absolute = path.canonicalize().expect("Resolve web asset").to_string_lossy().into_owned();
            assets.push((name, absolute));
        }
    }
}
