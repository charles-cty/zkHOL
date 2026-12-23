//! Both upstream programs keep global state and call exit on bad input.
//! Run each in a fresh process. Feed it the exact snapshot that Rust reads.
use super::error;
use crate::HolError;
use std::{
    fs,
    io::Write,
    path::PathBuf,
    process::{Command, Stdio},
};

pub(super) struct Tools(tempfile::TempDir);

impl Tools {
    pub fn new() -> Result<Self, HolError> {
        let mut builder = tempfile::Builder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            builder.permissions(fs::Permissions::from_mode(0o700));
        }
        let tools = Self(builder.tempdir().map_err(io_error)?);
        tools.install(
            "verify",
            include_bytes!(concat!(env!("OUT_DIR"), "/holtrace-verify.exe")),
        )?;
        Ok(tools)
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.path().join(format!("holtrace-{name}.exe"))
    }

    fn install(&self, name: &str, image: &[u8]) -> Result<(), HolError> {
        let path = self.path(name);
        fs::write(&path, image).map_err(io_error)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(path, fs::Permissions::from_mode(0o700)).map_err(io_error)?;
        }
        Ok(())
    }

    fn run(&self, tool: &str, src: &str, names: &[String]) -> Result<Vec<u8>, HolError> {
        let mut child = Command::new(self.path(tool))
            .args(names)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(io_error)?;
        // Both tools read the complete input before writing output.
        let sent = child.stdin.take().unwrap().write_all(src.as_bytes());
        let output = child.wait_with_output().map_err(io_error)?;
        if !output.status.success() {
            return Err(error(format!(
                "holtrace-{tool} ({}) {}",
                output.status,
                String::from_utf8_lossy(&output.stderr).trim()
            )));
        }
        sent.map_err(io_error)?;
        Ok(output.stdout)
    }

    pub fn verify(&self, src: &str) -> Result<(), HolError> {
        self.run("verify", src, &[]).map(drop)
    }

    pub fn prune(&self, src: &str, names: &[String]) -> Result<String, HolError> {
        self.install(
            "prune",
            include_bytes!(concat!(env!("OUT_DIR"), "/holtrace-prune.exe")),
        )?;
        String::from_utf8(self.run("prune", src, names)?)
            .map_err(|_| error("invalid holtrace-prune output"))
    }
}

fn io_error(e: std::io::Error) -> HolError {
    error(format!("cannot run bundled HOLTrace tools: {e}"))
}
