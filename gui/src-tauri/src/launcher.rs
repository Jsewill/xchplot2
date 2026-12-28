//! Install the exact extracted Linux build in this account's application menu.
//! The engine and controller remain beside the launcher, independent of PATH.
use crate::Result;
use std::{fs, io::Write, path::Path};

const ENTRY: &str = include_str!("../../xchplot2.desktop");
const MARK: &str = "X-xchplot2-Launcher=true";

fn desktop_entry(executable: &Path, icon: &Path, backend: &str) -> Result<String> {
    let path = |p: &Path| {
        p.to_str()
            .filter(|name| p.is_absolute() && !name.chars().any(char::is_control))
            .map(String::from)
            .ok_or("Move the extracted folder to a regular UTF-8 path, then reopen xchplot2.")
    };
    // Desktop Entry Specification, Exec: quote the entire argument, then
    // escape the backslashes a second time for the entry string itself.
    let mut arg = String::new();
    for ch in path(executable)?.chars() {
        match ch {
            '"' | '\\' | '$' | '`' => arg.push('\\'),
            '%' => arg.push('%'),
            '=' => {
                return Err("Move the app to a folder without an equals sign and try again.".into())
            }
            _ => (),
        }
        arg.push(ch);
    }
    let icon = path(icon)?.replace('\\', "\\\\");
    let exec = arg.replace('\\', "\\\\");
    Ok(format!(
        "{}{MARK}\n",
        ENTRY
            .replace(
                "Name=xchplot2\n",
                &format!("Name=xchplot2 ({})\n", backend.to_ascii_uppercase())
            )
            .replace("Exec=xchplot2-gui", &format!("Exec=\"{exec}\""))
            .replace("Icon=xchplot2", &format!("Icon={icon}"))
    ))
}

fn install(data: &Path, executable: &Path, backend: &str) -> Result<()> {
    if !matches!(backend, "cuda" | "sycl") {
        return Err(
            "Open a complete CUDA or SYCL package to add a shortcut for this build.".into(),
        );
    }
    let apps = data.join("applications");
    let entry = apps.join(format!("xchplot2-{backend}.desktop"));
    let icon = executable
        .parent()
        .ok_or("Reopen xchplot2 from its extracted folder.")?
        .join("../share/icons/hicolor/512x512/apps/xchplot2.png");
    let icon=icon.canonicalize().map_err(|_|"The app icon is missing. Extract the entire archive, keeping bin and share together, then try again.")?;
    let contents = desktop_entry(executable, &icon, backend)?;
    fs::create_dir_all(&apps)
        .map_err(|e| format!("Cannot open the application menu folder. {e}"))?;
    let mut temp = tempfile::NamedTempFile::new_in(&apps)
        .map_err(|e| format!("Cannot add a launcher for this account. {e}"))?;
    temp.write_all(contents.as_bytes())
        .map_err(|e| format!("Cannot write the menu entry. {e}"))?;
    match fs::symlink_metadata(&entry) {
        Err(e) if e.kind()==std::io::ErrorKind::NotFound=>{
            temp.persist_noclobber(&entry).map_err(|e|format!("Cannot add the menu entry. {e}"))?;
        }
        Ok(metadata) if metadata.is_file() && metadata.len()<65536 &&
            fs::read_to_string(&entry).is_ok_and(|s|s==ENTRY||s.lines().any(|line|line==MARK)) =>{
                temp.persist(&entry).map_err(|e|format!("Cannot update the menu entry. {e}"))?;
            }
        _ => return Err(format!("An existing shortcut at {} belongs to another installation. Keep using it or move it before adding this one.",entry.display()))
    }
    Ok(())
}

#[cfg(feature = "app")]
pub(super) async fn add() -> Result<()> {
    let info = crate::local::call(crate::controller::Request::Snapshot { after: None }).await?;
    let backend = info["build"]["gpu_build"].as_str().unwrap_or_default();
    let data =
        dirs::data_dir().ok_or("The applications folder for this account is unavailable.")?;
    let executable =
        std::env::current_exe().map_err(|_| "Reopen xchplot2 from its extracted folder.")?;
    install(&data, &executable, backend)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_launcher_with_special_characters() {
        let entry = desktop_entry(
            Path::new("/tmp/50% \"GPU\" $one/plot"),
            Path::new("/tmp/mark.png"),
            "sycl",
        )
        .unwrap();
        assert!(entry.contains(r#"Exec="/tmp/50%% \\"GPU\\" \\$one/plot""#));
        assert!(entry.lines().any(|line| line == "Terminal=false"));
        assert!(desktop_entry(
            Path::new("/tmp/plot\nActions="),
            Path::new("/tmp/i"),
            "sycl"
        )
        .is_err());
    }

    #[test]
    fn only_replaces_an_xchplot2_menu_entry() {
        let temp = tempfile::tempdir().unwrap();
        let data = temp.path();
        let bin = data.join("plotter/bin");
        let icons = data.join("plotter/share/icons/hicolor/512x512/apps");
        fs::create_dir_all(&bin).unwrap();
        fs::create_dir_all(&icons).unwrap();
        fs::write(icons.join("xchplot2.png"), b"mark").unwrap();
        let exe = bin.join("xchplot2-gui");
        install(data, &exe, "sycl").unwrap();
        install(data, &exe, "cuda").unwrap();
        install(data, &exe, "sycl").unwrap();
        assert!(
            fs::read_to_string(data.join("applications/xchplot2-cuda.desktop"))
                .unwrap()
                .contains("Name=xchplot2 (CUDA)\n")
        );
        assert!(install(data, &exe, "unknown").is_err());
        let entry = data.join("applications/xchplot2-sycl.desktop");
        let content = fs::read_to_string(&entry).unwrap();
        assert!(content.contains("Name=xchplot2 (SYCL)\n"));
        assert!(content.contains(exe.to_str().unwrap()) && content.contains(MARK));
        fs::write(&entry, "other").unwrap();
        assert!(install(data, &exe, "sycl").is_err());
        assert_eq!(fs::read_to_string(entry).unwrap(), "other");
    }
}
