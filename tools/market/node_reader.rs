//! Amortize Chia imports on repeated full-node reads. Keep the executable
//! path for packaged clients, wrappers, incompatible versions and every spend.
use crate::desktop::Process;
use serde_json::Value;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, SyncSender};
use std::thread;
use std::time::Duration;

pub struct Reader {
    _child: Process,
    requests: SyncSender<Vec<u8>>,
    replies: Receiver<Value>,
}

fn interpreter(exe: &Path) -> Option<PathBuf> {
    let bin = exe.parent()?;
    if !exe.is_absolute()
        || exe.file_name()? != "chia"
        || bin.file_name()? != "bin"
        || !bin.parent()?.join("pyvenv.cfg").is_file()
        || exe.metadata().ok()?.len() > 4096
    {
        return None;
    }
    let source = std::fs::read_to_string(exe).ok()?;
    let python = Path::new(source.lines().next()?.strip_prefix("#!")?);
    let suffix = python.file_name()?.to_str()?.strip_prefix("python")?;
    (python.parent()? == bin
        && (suffix.is_empty()
            || suffix
                .split('.')
                .all(|part| !part.is_empty() && part.bytes().all(|b| b.is_ascii_digit())))
        && source
            .lines()
            .any(|line| line == "from chia.cmds.chia import main"))
    .then(|| python.to_owned())
}

impl Reader {
    pub fn start(exe: &Path, root: Option<&Path>) -> Option<Self> {
        let mut cmd = Command::new(interpreter(exe)?);
        cmd.args(["-I", "-B", "-u", "-c", include_str!("node_reader.py")])
            .arg(exe);
        if let Some(dir) = root {
            cmd.arg(dir);
        }
        let mut child = Process(
            cmd.stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .spawn()
                .ok()?,
        );
        let mut input = child.0.stdin.take()?;
        let mut output = BufReader::new(child.0.stdout.take()?);
        let (requests, receive) = mpsc::sync_channel::<Vec<u8>>(1);
        let (send, replies) = mpsc::sync_channel(1);
        // One outstanding call under Node's existing lock. Keep both pipe
        // operations interruptible by dropping the child on timeout or Ctrl+C.
        thread::Builder::new()
            .name("chia-reads".into())
            .spawn(move || {
                for msg in receive {
                    if input.write_all(&msg).is_err() {
                        break;
                    }
                    let mut line = Vec::new();
                    if output
                        .by_ref()
                        .take(8 << 20)
                        .read_until(b'\n', &mut line)
                        .is_err()
                        || !line.ends_with(b"\n")
                    {
                        break;
                    }
                    let Ok(reply) = serde_json::from_slice(&line) else {
                        break;
                    };
                    if send.send(reply).is_err() {
                        break;
                    }
                }
            })
            .ok()?;
        Some(Self {
            _child: child,
            requests,
            replies,
        })
    }

    pub fn read(&self, method: &str, body: &Value, stop: impl Fn() -> bool) -> Option<Value> {
        let mut request = serde_json::to_vec(&(method, body)).ok()?;
        request.push(b'\n');
        self.requests.try_send(request).ok()?;
        while !stop() {
            match self.replies.recv_timeout(Duration::from_millis(50)) {
                Ok(value) => return Some(value),
                Err(RecvTimeoutError::Disconnected) => break,
                Err(RecvTimeoutError::Timeout) => {}
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn only_try_the_matching_chia_virtualenv() -> std::io::Result<()> {
        let dir = tempfile::tempdir()?;
        let bin = dir.path().join("bin");
        fs::create_dir(&bin)?;
        let cli = bin.join("chia");
        let launcher = |path: &Path| {
            fs::write(
                &cli,
                format!("#!{}\nfrom chia.cmds.chia import main\n", path.display()),
            )
        };
        let python = bin.join("python3.12");
        launcher(&python)?;
        assert!(interpreter(&cli).is_none());
        fs::write(dir.path().join("pyvenv.cfg"), "")?;
        assert_eq!(interpreter(&cli), Some(python));
        for path in [
            dir.path().join("python"),
            bin.join("python-elsewhere"),
            bin.join("python.."),
        ] {
            launcher(&path)?;
            assert!(interpreter(&cli).is_none());
        }
        fs::write(
            &cli,
            format!("#!{}\nimport custom\n", bin.join("python").display()),
        )?;
        assert!(interpreter(&cli).is_none());
        Ok(())
    }
}
