use crate::{
    peer::{PeerAction, Peers},
    Result, PROTOCOL,
};
use serde_json::{json, Value};
use tauri::{Manager, State};

#[tauri::command]
fn about() -> Value {
    json!({"version":env!("CARGO_PKG_VERSION"),"protocol":PROTOCOL,"platform":std::env::consts::OS,
        "local":cfg!(desktop),"scanner":cfg!(mobile)})
}

#[cfg(desktop)]
#[tauri::command]
async fn local(request: crate::controller::Request) -> Result<Value> {
    crate::local::call(request).await
}

#[tauri::command]
async fn peer(state: State<'_, Result<Peers>>, request: PeerAction) -> Result<Value> {
    state
        .inner()
        .as_ref()
        .map_err(Clone::clone)?
        .handle(request)
        .await
}

#[cfg(desktop)]
#[tauri::command]
async fn select_path(app: tauri::AppHandle, kind: String, multiple: bool) -> Result<Vec<String>> {
    use tauri_plugin_dialog::DialogExt;
    let dialog = app.dialog().file();
    let files = tauri::async_runtime::spawn_blocking(move || match (kind.as_str(), multiple) {
        ("file", false) => dialog.blocking_pick_file().map(|f| vec![f]),
        ("folder", false) => dialog.blocking_pick_folder().map(|f| vec![f]),
        ("file", true) => dialog.blocking_pick_files(),
        ("folder", true) => dialog.blocking_pick_folders(),
        ("save", false) => dialog.blocking_save_file().map(|f| vec![f]),
        _ => None,
    })
    .await
    .map_err(|_| "The file picker closed. You can paste a full path instead.")?;
    files
        .unwrap_or_default()
        .into_iter()
        .map(|f| {
            f.into_path()
                .ok()
                .and_then(|p| p.to_str().map(String::from))
                .ok_or_else(|| "Choose a local path with a UTF-8 name.".to_string())
        })
        .collect()
}

#[cfg(desktop)]
#[tauri::command]
async fn add_launcher() -> Result<()> {
    #[cfg(target_os = "linux")]
    return crate::launcher::add().await;
    #[cfg(not(target_os = "linux"))]
    Err("Use the launcher from this platform’s xchplot2 package.".into())
}

#[tauri::command]
fn make_qr(text: String) -> Result<String> {
    crate::qr(&text)
}

#[cfg(target_os = "android")]
struct Phone(tauri::plugin::PluginHandle<tauri::Wry>);

#[cfg(target_os = "android")]
#[tauri::command]
async fn phone_access(phone: State<'_, Phone>, worker: bool) -> Result<()> {
    let name = if worker { "worker" } else { "network" };
    phone
        .0
        .run_mobile_plugin_async::<()>(name, ())
        .await
        .map_err(|error| error.to_string())
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_notification::init())
        .setup(|app| {
            // Mobile app containers have platform-specific, private data directories.
            #[cfg(mobile)]
            let path = app
                .path()
                .app_local_data_dir()
                .map_err(|e| e.to_string())
                .and_then(|p| {
                    let dir = p.join("farms");
                    crate::private_dir(&dir)?;
                    Ok(dir)
                });
            #[cfg(desktop)]
            let path = crate::data_folder();
            app.manage(path.and_then(|p| Peers::open(p.join("paired.json"))));
            Ok(())
        });
    #[cfg(mobile)]
    let app = app.plugin(tauri_plugin_barcode_scanner::init());
    #[cfg(target_os = "ios")]
    let app = app.invoke_handler(tauri::generate_handler![about, peer, make_qr]);
    #[cfg(target_os = "android")]
    let app = app
        .plugin(
            tauri::plugin::Builder::<tauri::Wry>::new("farm-access")
                .setup(|app, api| {
                    let handle = api.register_android_plugin(
                        "io.github.jsewill.xchplot2",
                        "FarmAccessPlugin",
                    )?;
                    app.manage(Phone(handle));
                    Ok(())
                })
                .build(),
        )
        .invoke_handler(tauri::generate_handler![about, peer, make_qr, phone_access]);
    #[cfg(desktop)]
    let app = app
        .plugin(tauri_plugin_dialog::init())
        .invoke_handler(tauri::generate_handler![
            about,
            peer,
            local,
            select_path,
            make_qr,
            add_launcher
        ]);
    app.run(tauri::generate_context!())
        .expect("start the xchplot2 window");
}
