//! Desktop controls for the engine's temporary phone dashboard. Only the
//! local owner can issue these requests. No caller supplies a URL or port.
use crate::Result;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::time::Duration;

#[derive(Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase", deny_unknown_fields)]
pub enum Action {
    Status {},
    Approve { request: String },
    Deny { request: String },
    Test { k: u8 },
    Cancel {},
    Disconnect {},
}

impl Action {
    fn route(&self) -> Result<String> {
        match self {
            Self::Status {} => Ok("state".into()),
            Self::Approve { request } | Self::Deny { request } => {
                if request.len() != 12
                    || !request.bytes().all(|c| matches!(c,b'0'..=b'9'|b'a'..=b'f'))
                {
                    return Err("Choose a pending request on this computer.".into());
                }
                let decision = if matches!(self, Self::Approve { .. }) {
                    "approve"
                } else {
                    "deny"
                };
                Ok(format!("{decision}/{request}"))
            }
            Self::Test {
                k: k @ (18 | 22 | 28),
            } => Ok(format!("test/{k}")),
            Self::Test { .. } => Err("Choose k18, k22 or k28.".into()),
            Self::Cancel {} => Ok("cancel".into()),
            Self::Disconnect {} => Ok("disconnect".into()),
        }
    }
}

#[derive(Deserialize)]
pub(super) struct Session {
    port: u16,
    url: String,
}

impl Session {
    pub(super) fn from_messages(messages: &[Value]) -> Result<Self> {
        let [report] = messages else {
            return Err("Waiting for the phone session to start.".into());
        };
        const INVALID: &str = "The plotter didn't report a usable phone session.";
        let session: Session = serde_json::from_value(report.clone()).map_err(|_| INVALID)?;
        if report["phone"] != true || session.port == 0 || session.url.is_empty() {
            return Err(INVALID.into());
        }
        Ok(session)
    }

    pub(super) async fn run(&self, action: Action) -> Result<Value> {
        let route = action.route()?;
        let origin = format!("http://127.0.0.1:{}", self.port);
        let endpoint = format!("{origin}/{route}");
        let client = crate::private_client(rustls::RootCertStore::empty())?
            .timeout(Duration::from_secs(12))
            .build()
            .map_err(|_| "Could not open the local phone dashboard.")?;
        let status = matches!(action, Action::Status {});
        let request = if status {
            client.get(endpoint)
        } else {
            // The engine rejects an old window after a port is reused.
            client
                .post(endpoint)
                .header("Origin", origin)
                .header("X-Switchboard", &self.url)
                .body("")
        };
        let mut response = request.send().await.map_err(|_| {
            "No reply from the phone session. Check its status before trying again."
        })?;
        let mut bytes = Vec::new();
        while let Some(chunk) = response
            .chunk()
            .await
            .map_err(|_| "Phone status ended early.")?
        {
            if bytes.len().saturating_add(chunk.len()) > 128 * 1024 {
                return Err("The phone session reported too much data.".into());
            }
            bytes.extend_from_slice(&chunk);
        }
        if !response.status().is_success() {
            if response.status() == reqwest::StatusCode::CONFLICT && bytes.len() <= 1024 {
                return Err(String::from_utf8_lossy(&bytes).into_owned());
            }
            return Err("Reopen the current phone session in Workers.".into());
        }
        if !status {
            return Ok(Value::Null);
        }
        let mut state: Value =
            serde_json::from_slice(&bytes).map_err(|_| "Could not read phone status.")?;
        if state["url"] != self.url {
            return Err("The phone session has changed. Reopen it in Workers.".into());
        }
        state["url"] = Value::Null;
        Ok(state)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[tokio::test]
    async fn read_only_the_current_loopback_dashboard() {
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0))
            .await
            .unwrap();
        let mut session = Session {
            port: listener.local_addr().unwrap().port(),
            url: "private".into(),
        };
        let app = axum::Router::new().route(
            "/state",
            axum::routing::get(|| async { axum::Json(json!({"url":"private", "delivered":3})) }),
        );
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let view = session.run(Action::Status {}).await.unwrap();
        assert!(view["url"].is_null());
        assert_eq!(view["delivered"], 3);
        session.url = "replaced".into();
        assert!(session.run(Action::Status {}).await.is_err());
        server.abort();
    }

    #[test]
    fn owner_actions_are_limited_to_the_running_session() {
        assert!(Session::from_messages(&[]).is_err());
        for port in [0, 65536] {
            assert!(
                Session::from_messages(&[json!({"phone":true,"url":"private","port":port})])
                    .is_err()
            );
        }
        assert!(serde_json::from_value::<Action>(json!({"kind":"status","port":7890})).is_err());
        assert!(Action::Approve {
            request: "abcdef/12345".into()
        }
        .route()
        .is_err());
        assert_eq!(
            Action::Deny {
                request: "123456abcdef".into()
            }
            .route()
            .unwrap(),
            "deny/123456abcdef"
        );
        assert!(Action::Test { k: 20 }.route().is_err());
        assert_eq!(Action::Test { k: 18 }.route().unwrap(), "test/18");
    }
}
