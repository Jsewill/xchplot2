//! Per-user, per-installation IPC. The desktop never opens an HTTP port to do local work.
use crate::{
    controller::{Controller, Request},
    data_folder, load, now, private_dir, save, unique, Reply, Result, PROTOCOL,
};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::Arc,
    time::Duration,
};
use tokio::{
    io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt},
    sync::Semaphore,
    time::{sleep, timeout},
};

const MAX_REQUEST: usize = 2 * 1024 * 1024;
const MAX_RESPONSE: usize = 16 * 1024 * 1024;
const TIMEOUT: Duration = Duration::from_secs(35);
#[derive(Serialize, Deserialize)]
struct Call {
    version: u32,
    secret: String,
    request: Request,
}
#[derive(Default, Serialize, Deserialize)]
struct Endpoint {
    name: String,
    secret: String,
}

pub fn package() -> Result<PathBuf> {
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    exe.parent()
        .map(Path::to_owned)
        .ok_or_else(|| "Cannot locate the xchplot2 package.".into())
}
pub fn root() -> Result<PathBuf> {
    let digest = Sha256::digest(package()?.as_os_str().as_encoded_bytes());
    let dir = data_folder()?.join(format!("{digest:x}").get(..16).unwrap());
    private_dir(&dir)?;
    Ok(dir)
}
async fn send(
    stream: &mut (impl AsyncWrite + Unpin),
    msg: &impl Serialize,
    limit: usize,
) -> Result<()> {
    let bytes = serde_json::to_vec(msg).map_err(|e| e.to_string())?;
    if bytes.len() > limit {
        return Err("This report exceeds the app’s message limit. Select a smaller scope.".into());
    }
    stream
        .write_u32(bytes.len() as u32)
        .await
        .map_err(|e| e.to_string())?;
    stream.write_all(&bytes).await.map_err(|e| e.to_string())?;
    stream.flush().await.map_err(|e| e.to_string())
}
async fn receive<T: DeserializeOwned>(
    stream: &mut (impl AsyncRead + Unpin),
    limit: usize,
) -> Result<T> {
    let n = stream.read_u32().await.map_err(|e| e.to_string())? as usize;
    if n == 0 || n > limit {
        return Err("The controller message is too large. Narrow the selection.".into());
    }
    let mut buf = vec![0; n];
    stream
        .read_exact(&mut buf)
        .await
        .map_err(|e| e.to_string())?;
    serde_json::from_slice(&buf).map_err(|_|"The request could not be read. Use the launcher and controller from the same xchplot2 package.".into())
}

#[cfg(unix)]
type Client = tokio::net::UnixStream;
#[cfg(windows)]
type Client = tokio::net::windows::named_pipe::NamedPipeClient;

async fn connect(root: &Path) -> Result<(Client, String)> {
    let endpoint: Endpoint = load(&root.join("controller.json"))?;
    if endpoint.name.is_empty() {
        return Err("The local controller is stopped.".into());
    }
    #[cfg(unix)]
    let stream = tokio::net::UnixStream::connect(endpoint.name).await;
    #[cfg(windows)]
    let stream = tokio::net::windows::named_pipe::ClientOptions::new().open(endpoint.name);
    Ok((
        stream.map_err(|e| format!("Cannot connect to the local xchplot2 controller. {e}"))?,
        endpoint.secret,
    ))
}

pub(crate) fn detach(command: &mut Command) {
    command
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        // Give active plots a separate session from the launching window.
        unsafe {
            command.pre_exec(|| {
                if libc::setsid() == -1 {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            });
        }
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        use windows_sys::Win32::System::Threading::{CREATE_NEW_PROCESS_GROUP, CREATE_NO_WINDOW};
        command.creation_flags(CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP);
    }
}

async fn open() -> Result<(Client, String)> {
    let root = root()?;
    if let Ok(pair) = connect(&root).await {
        return Ok(pair);
    }
    let mut command = Command::new(package()?.join(format!(
        "xchplot2-controller{}",
        std::env::consts::EXE_SUFFIX
    )));
    command.arg("serve").current_dir(&root);
    detach(&mut command);
    let mut process = command.spawn().map_err(|e| {
        format!(
            "Cannot open the local controller. Extract xchplot2-controller beside this app. {e}"
        )
    })?;
    // A second window can win the race. Only the process with the file lock serves requests.
    std::thread::spawn(move || {
        let _ = process.wait();
    });
    for _ in 0..75 {
        sleep(Duration::from_millis(80)).await;
        if let Ok(pair) = connect(&root).await {
            return Ok(pair);
        }
    }
    Err(format!("xchplot2 could not start its local controller. Check the permissions and free space in {}. Run xchplot2-controller serve for the exact error.",root.display()))
}

pub async fn call(request: Request) -> Result<Value> {
    let (mut stream, secret) = open().await?;
    let message = Call {
        version: PROTOCOL,
        secret,
        request,
    };
    // Never retry after writing. The receipt may already exist.
    timeout(TIMEOUT, async move {
        send(&mut stream, &message, MAX_REQUEST).await?;
        receive::<Reply>(&mut stream, MAX_RESPONSE).await?.result()
    })
    .await
    .map_err(|_| {
        "The controller took too long to answer. Reconnect and check activity before trying again."
    })?
}

async fn handle(
    mut stream: impl AsyncRead + AsyncWrite + Unpin,
    controller: Arc<Controller>,
    secret: Arc<str>,
) {
    let action = async {
        let call = receive::<Call>(&mut stream, MAX_REQUEST).await?;
        if call.version != PROTOCOL || call.secret != *secret {
            return Err("Reopen xchplot2 to renew the local connection.".into());
        }
        controller.dispatch(call.request).await
    };
    let result = timeout(Duration::from_secs(30), action)
        .await
        .unwrap_or_else(|_| Err("No answer yet. Reconnect to check the action.".into()));
    let reply = Reply::new(result);
    let _ = timeout(Duration::from_secs(5), async {
        if let Err(error) = send(&mut stream, &reply, MAX_RESPONSE).await {
            let _ = send(&mut stream, &Reply::new(Err(error)), MAX_RESPONSE).await;
        }
    })
    .await;
}

pub async fn serve(keep: bool) -> Result<()> {
    let folder = root()?;
    let _lock = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(folder.join("controller.lock"))
        .map_err(|e| e.to_string())?;
    if let Err(error) = _lock.try_lock() {
        return match error {
            fs::TryLockError::WouldBlock => {
                Err("The xchplot2 controller is already running for this package.".into())
            }
            _ => Err(format!(
                "Cannot lock the per-user controller directory. {error}"
            )),
        };
    }
    let controller = Controller::new(folder.clone(), package()?)?;
    #[cfg(unix)]
    let (name, listener) = {
        // macOS limits the entire Unix socket path to 104 bytes. A private
        // temporary directory also handles unusually long user data paths.
        let preferred = folder.join("ipc");
        let path = if preferred.as_os_str().len() <= 100 {
            preferred
        } else {
            PathBuf::from("/tmp")
                .join(format!("xchplot2-{}", unique()?))
                .join("ipc")
        };
        private_dir(path.parent().unwrap())?;
        if let Ok(md) = fs::symlink_metadata(&path) {
            use std::os::unix::fs::FileTypeExt;
            if !md.file_type().is_socket() {
                return Err("The private IPC path is occupied by another file.".into());
            }
            fs::remove_file(&path).map_err(|e| e.to_string())?;
        }
        let listener = tokio::net::UnixListener::bind(&path)
            .map_err(|e| format!("Cannot open {}. {e}", path.display()))?;
        (
            path.to_str()
                .ok_or("Choose a UTF-8 data directory.")?
                .to_owned(),
            listener,
        )
    };
    #[cfg(windows)]
    let name = format!(r"\\.\pipe\xchplot2-{}", unique()?);
    #[cfg(windows)]
    let create = |first| {
        tokio::net::windows::named_pipe::ServerOptions::new()
            .first_pipe_instance(first)
            .reject_remote_clients(true)
            .create(&name)
            .map_err(|e| e.to_string())
    };
    #[cfg(windows)]
    let mut listener = create(true)?;
    let endpoint = Endpoint {
        name: name.clone(),
        secret: unique()?,
    };
    save(&folder.join("controller.json"), &endpoint)?;
    let secret: Arc<str> = endpoint.secret.into();
    let permits = Arc::new(Semaphore::new(24));
    let mut seen = now();
    loop {
        controller.sweep();
        if keep || controller.busy() || permits.available_permits() != 24 {
            seen = now()
        }
        if now().saturating_sub(seen) > 90 {
            break;
        }
        let permit = permits
            .clone()
            .acquire_owned()
            .await
            .map_err(|e| e.to_string())?;
        let period = Duration::from_secs(3);
        #[cfg(unix)]
        let stream = match timeout(period, listener.accept()).await {
            Ok(Ok((s, _))) => s,
            Ok(Err(e)) => return Err(e.to_string()),
            Err(_) => continue,
        };
        #[cfg(windows)]
        let stream = match timeout(period, listener.connect()).await {
            Ok(Ok(())) => std::mem::replace(&mut listener, create(false)?),
            Ok(Err(e)) => return Err(e.to_string()),
            Err(_) => continue,
        };
        seen = now();
        let server = controller.clone();
        let token = secret.clone();
        tokio::spawn(async move {
            let _hold = permit;
            handle(stream, server, token).await
        });
    }
    let _ = fs::remove_file(folder.join("controller.json"));
    #[cfg(unix)]
    {
        let _ = fs::remove_file(&name);
        if Path::new(&name).parent() != Some(folder.as_path()) {
            let _ = fs::remove_dir(Path::new(&name).parent().unwrap());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[tokio::test]
    async fn oversized_ipc_frame_fails_without_reading_body() {
        let (mut tx, mut rx) = tokio::io::duplex(8);
        tx.write_u32(u32::MAX).await.unwrap();
        assert!(receive::<Value>(&mut rx, MAX_REQUEST).await.is_err());
    }
}
