#[cfg(any(target_os = "android", target_os = "ios"))]
fn main() {}

#[cfg(not(any(target_os = "android", target_os = "ios")))]
#[tokio::main(worker_threads = 2)]
async fn main() -> std::process::ExitCode {
    use std::process::ExitCode;
    match client().await {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("xchplot2-controller  {message}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(not(any(target_os = "android", target_os = "ios")))]
async fn client() -> xchplot2_gui::Result<()> {
    use serde_json::json;
    use xchplot2_gui::{
        controller::{Form, Request},
        local,
    };
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let values = args.iter().map(String::as_str).collect::<Vec<_>>();
    let request = match values.as_slice() {
        ["serve"] => return local::serve(false).await,
        ["serve", "--foreground"] => return local::serve(true).await,
        ["status"] => Request::Snapshot { after: None },
        ["access"] => Request::Access,
        ["open", folder] => {
            let path =
                std::fs::canonicalize(folder).map_err(|e| format!("Cannot open {folder}. {e}"))?;
            let mut form = Form::new("status");
            form.set("job", path.to_str().ok_or("Choose a UTF-8 path.")?);
            let action = local::call(Request::Submit {
                request: xchplot2_gui::request_id()?,
                form,
                watch: false,
            })
            .await?;
            let id = action["id"]
                .as_str()
                .ok_or("No action ID from the controller.")?;
            loop {
                let detail = local::call(Request::Detail { id: id.into() }).await?;
                if detail["task"]["phase"] != "running" {
                    if let Some(job) = detail["messages"]
                        .as_array()
                        .and_then(|r| r.last())
                        .and_then(|v| v["job_id"].as_str())
                    {
                        println!("Saved job  {job}");
                        return Ok(());
                    }
                    return Err(detail["diagnostic"]
                        .as_str()
                        .filter(|v| !v.is_empty())
                        .or(detail["task"]["error"].as_str())
                        .unwrap_or("No saved job here.")
                        .to_string());
                }
                tokio::time::sleep(std::time::Duration::from_millis(200)).await;
            }
        }
        ["share", job, name, address, extra @ ..] => {
            let mut config = json!({"id":job,"name":name,"address":address});
            match extra {
                [] => {}
                ["--web", cert, key] => {
                    config["web"] = json!(true);
                    config["certificate"] =
                        json!(std::fs::canonicalize(cert).map_err(|e| e.to_string())?);
                    config["key"] = json!(std::fs::canonicalize(key).map_err(|e| e.to_string())?);
                }
                _ => {
                    return Err(
                        "Use --web CERT.pem KEY.pem only for trusted browser access.".into(),
                    )
                }
            }
            Request::Share {
                config: serde_json::from_value(config).map_err(|_| {
                    "Choose a farm name and a LAN or private VPN address, such as 192.168.1.20:18462."
                })?,
            }
        }
        ["invite"] => Request::Invite,
        ["approve", id] => Request::Approve {
            id: id.to_string(),
            operator: false,
        },
        ["approve", id, "--operator"] => Request::Approve {
            id: id.to_string(),
            operator: true,
        },
        ["revoke", id] => Request::Revoke { id: id.to_string() },
        ["private"] => Request::Private,
        [] | ["--help"] | ["help"] => {
            println!(
                "xchplot2-controller   Local farm access\n
  open DIR                     Read a saved job and print its ID
  status                       Inspect recent jobs and activity
  share ID NAME IP:PORT        Offer one job to the xchplot2 app
                               Add --web CERT.pem KEY.pem for browsers
  invite                       Replace the five-minute invitation
  access                       Review pending and paired devices
  approve DEVICE [--operator]  Approve matching viewer or requested operator
  revoke DEVICE                Decline a request or remove a device
  private                      Stop sharing without interrupting jobs
  serve --foreground           Stay running as this user on a headless host

Worker enrollment is separate. Use only private networks. Keep invitations private."
            );
            return Ok(());
        }
        _ => return Err("See xchplot2-controller --help for available actions.".into()),
    };
    let reply = local::call(request).await?;
    if let Some(link) = reply["link"].as_str() {
        println!("{link}")
    } else {
        println!(
            "{}",
            serde_json::to_string_pretty(&reply).map_err(|e| e.to_string())?
        )
    }
    Ok(())
}
