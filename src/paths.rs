use std::path::{Path, PathBuf};
use crate::error::{Error, Result};

#[derive(Debug, Clone)]
pub struct Paths {
    pub root: PathBuf,
}

impl Paths {
    pub fn new(root: Option<PathBuf>) -> Result<Self> {
        let root = match root {
            Some(root) => root,
            None => directories::ProjectDirs::from("cn", "zhishu", "zhishu")
                .ok_or_else(|| Error::Invalid("Cannot locate user data directory; supply --data-dir".into()))?
                .data_local_dir().to_owned(),
        };
        std::fs::create_dir_all(&root)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&root, std::fs::Permissions::from_mode(0o700))?;
        }
        Ok(Self { root: root.canonicalize()? })
    }

    pub fn database(&self) -> PathBuf { self.root.join("knowledge.sqlite3") }
    pub fn model(&self) -> PathBuf { self.root.join("model") }
    pub fn lock(&self) -> PathBuf { self.root.join("daemon.lock") }
    pub fn socket(&self) -> PathBuf { self.root.join("daemon.sock") }
    pub fn log(&self) -> PathBuf { self.root.join("daemon.log") }
}

pub fn write_private(path: &Path, data: &[u8]) -> Result<()> {
    use std::io::Write;
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options.open(path)?;
    file.write_all(data)?;
    file.sync_all()?;
    Ok(())
}
