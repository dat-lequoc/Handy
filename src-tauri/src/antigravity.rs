use anyhow::{anyhow, bail, Context, Result};
use base64::{engine::general_purpose::STANDARD as BASE64, Engine as _};
use chrono::{DateTime, Duration as ChronoDuration, Utc};
use reqwest::{blocking::Client, StatusCode};
use serde::Deserialize;
use serde_json::{json, Value};
use std::env;
use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{mpsc, Mutex, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

/// Token file written by older agy builds. Current agy keeps the session in the
/// OS keyring instead, so this is only a compatibility path.
const TOKEN_RELATIVE_PATH: &str = ".gemini/antigravity-cli/antigravity-oauth-token";
/// agy persists its OAuth session with go-keyring. On macOS that is a generic
/// password in the login keychain under this service/account pair.
const KEYRING_SERVICE: &str = "gemini";
const KEYRING_ACCOUNT: &str = "antigravity";
/// go-keyring base64-encodes stored values behind this marker.
const KEYRING_BASE64_PREFIX: &str = "go-keyring-base64:";
/// go-keyring addresses a Windows Credential Manager generic credential by a
/// single "service:account" target name, per its own documented CLI equivalent
/// (`cmdkey /generic:"service:user"`). Only the Windows reader needs it, but
/// the test suite asserts the format on every platform.
#[cfg(any(windows, test))]
fn keyring_target_name() -> String {
    format!("{KEYRING_SERVICE}:{KEYRING_ACCOUNT}")
}
const TOKEN_REFRESH_MARGIN_SECONDS: i64 = 60;
const AGY_REFRESH_TIMEOUT: Duration = Duration::from_secs(60);
/// Reading the keychain can raise a GUI approval prompt the user has to accept,
/// so allow for a human in the loop but never block a load thread forever.
const KEYCHAIN_READ_TIMEOUT: Duration = Duration::from_secs(60);
const API_TIMEOUT: Duration = Duration::from_secs(180);
const FALLBACK_MODEL: &str = "gemini-3.7-flash-tiered";
const API_ENDPOINTS: &[&str] = &[
    "https://cloudcode-pa.googleapis.com",
    "https://daily-cloudcode-pa.googleapis.com",
    "https://daily-cloudcode-pa.sandbox.googleapis.com",
];
const FALLBACK_STATUSES: &[StatusCode] = &[
    StatusCode::FORBIDDEN,
    StatusCode::NOT_FOUND,
    StatusCode::TOO_MANY_REQUESTS,
    StatusCode::INTERNAL_SERVER_ERROR,
    StatusCode::BAD_GATEWAY,
    StatusCode::SERVICE_UNAVAILABLE,
    StatusCode::GATEWAY_TIMEOUT,
];

fn refresh_lock() -> &'static Mutex<()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
}

#[derive(Debug, Deserialize)]
struct TokenFile {
    token: TokenDetails,
}

#[derive(Debug, Deserialize)]
struct TokenDetails {
    access_token: String,
    expiry: String,
}

impl TokenDetails {
    fn expiry(&self) -> Result<DateTime<Utc>> {
        DateTime::parse_from_rfc3339(&self.expiry)
            .map(|expiry| expiry.with_timezone(&Utc))
            .context("agy's OAuth token has an invalid expiry timestamp")
    }

    fn needs_refresh_at(&self, now: DateTime<Utc>) -> Result<bool> {
        Ok(self.expiry()? <= now + ChronoDuration::seconds(TOKEN_REFRESH_MARGIN_SECONDS))
    }
}

#[derive(Debug)]
enum ApiError {
    Unauthorized,
    Other(anyhow::Error),
}

impl ApiError {
    fn into_anyhow(self) -> anyhow::Error {
        match self {
            Self::Unauthorized => anyhow!(
                "Antigravity rejected agy's login. Run 'agy' in Terminal and sign in again."
            ),
            Self::Other(error) => error,
        }
    }
}

/// Where agy keeps the OAuth session Handy borrows.
///
/// Current agy builds store the session in the OS keyring, and only older
/// builds wrote a token file. Handy reads whichever one this install actually
/// has so a working `agy` login is never reported as "not signed in".
#[derive(Debug, Clone, PartialEq, Eq)]
enum TokenSource {
    /// Explicit override, or a token file left by an older agy build.
    File(PathBuf),
    /// agy's go-keyring entry in the OS credential store.
    Keyring,
}

impl TokenSource {
    fn describe(&self) -> String {
        match self {
            Self::File(path) => path.display().to_string(),
            Self::Keyring => {
                format!("the OS keyring ({KEYRING_SERVICE}/{KEYRING_ACCOUNT})")
            }
        }
    }

    fn read(&self) -> Result<TokenDetails> {
        match self {
            Self::File(path) => read_token_file(path),
            Self::Keyring => read_token_from_keyring(),
        }
    }
}

/// Batch transcription client backed by the signed-in Antigravity CLI account.
///
/// Handy never owns or refreshes Google OAuth credentials. It reads agy's own
/// stored session and asks agy itself to refresh it when it is close to expiry.
pub struct AntigravityClient {
    agy_path: PathBuf,
    token_source: TokenSource,
    project_id: Option<String>,
    model_id: Option<String>,
}

impl AntigravityClient {
    pub fn new() -> Result<Self> {
        let home = home_dir()?;
        let token_source = token_source(&home);
        let agy_path = find_agy(&home)?;
        let client = Self {
            agy_path,
            token_source,
            project_id: None,
            model_id: None,
        };
        // Fail during model selection, not after the user has recorded audio.
        client.access_token(false)?;
        Ok(client)
    }

    pub fn transcribe(
        &mut self,
        samples: &[f32],
        language: &str,
        translate_to_english: bool,
    ) -> Result<String> {
        if samples.is_empty() {
            return Ok(String::new());
        }

        let http = Client::builder()
            .connect_timeout(Duration::from_secs(15))
            .timeout(API_TIMEOUT)
            .user_agent("antigravity-cli/handy")
            .build()
            .context("Failed to create the Antigravity HTTP client")?;
        let wav = encode_wav(samples)?;
        let prompt = transcription_prompt(language, translate_to_english);
        let audio = BASE64.encode(wav);

        for auth_attempt in 0..2 {
            let token = self.access_token(auth_attempt > 0)?;
            match self.transcribe_with_token(&http, &token, &prompt, &audio) {
                Ok(text) => return Ok(text.trim().to_string()),
                Err(ApiError::Unauthorized) if auth_attempt == 0 => continue,
                Err(error) => return Err(error.into_anyhow()),
            }
        }

        bail!("Antigravity authentication failed after agy refreshed its session")
    }

    fn transcribe_with_token(
        &mut self,
        http: &Client,
        token: &str,
        prompt: &str,
        audio: &str,
    ) -> std::result::Result<String, ApiError> {
        let project = self.project(http, token)?;
        let model = self.model(http, token, &project)?;
        let body = json!({
            "model": model,
            "project": project,
            "request": {
                "contents": [{
                    "role": "user",
                    "parts": [
                        { "text": prompt },
                        { "inlineData": { "mimeType": "audio/wav", "data": audio } }
                    ]
                }],
                "generationConfig": {
                    "temperature": 0,
                    "maxOutputTokens": 8192
                }
            }
        });

        let response = self.post_with_fallback(
            http,
            "/v1internal:generateContent",
            &body,
            token,
            "transcription",
        )?;
        extract_response_text(&response).map_err(ApiError::Other)
    }

    fn project(&mut self, http: &Client, token: &str) -> std::result::Result<String, ApiError> {
        if let Some(project) = &self.project_id {
            return Ok(project.clone());
        }

        let response = self.post_with_fallback(
            http,
            "/v1internal:loadCodeAssist",
            &json!({ "metadata": { "pluginType": "GEMINI" } }),
            token,
            "project discovery",
        )?;
        let project = response
            .get("cloudaicompanionProject")
            .and_then(Value::as_str)
            .filter(|project| !project.trim().is_empty())
            .ok_or_else(|| {
                ApiError::Other(anyhow!(
                    "Antigravity did not return a Cloud Code project for the signed-in account"
                ))
            })?
            .to_string();
        self.project_id = Some(project.clone());
        Ok(project)
    }

    fn model(
        &mut self,
        http: &Client,
        token: &str,
        project: &str,
    ) -> std::result::Result<String, ApiError> {
        if let Some(model) = &self.model_id {
            return Ok(model.clone());
        }

        let model = match self.post_with_fallback(
            http,
            "/v1internal:fetchAvailableModels",
            &json!({ "project": project }),
            token,
            "model discovery",
        ) {
            Ok(response) => {
                select_flash_model(&response).unwrap_or_else(|| FALLBACK_MODEL.to_string())
            }
            Err(ApiError::Unauthorized) => return Err(ApiError::Unauthorized),
            Err(ApiError::Other(error)) => {
                log::warn!(
                    "Could not discover Antigravity's current Flash model; using {}: {}",
                    FALLBACK_MODEL,
                    error
                );
                FALLBACK_MODEL.to_string()
            }
        };
        self.model_id = Some(model.clone());
        Ok(model)
    }

    fn post_with_fallback(
        &self,
        http: &Client,
        path: &str,
        body: &Value,
        token: &str,
        operation: &str,
    ) -> std::result::Result<Value, ApiError> {
        let mut failures = Vec::new();

        for endpoint in API_ENDPOINTS {
            let url = format!("{endpoint}{path}");
            let response = match http.post(&url).bearer_auth(token).json(body).send() {
                Ok(response) => response,
                Err(error) => {
                    failures.push(format!(
                        "{}: {}",
                        endpoint_host(endpoint),
                        request_error(&error)
                    ));
                    continue;
                }
            };

            let status = response.status();
            if status.is_success() {
                return response.json::<Value>().map_err(|error| {
                    ApiError::Other(anyhow!(
                        "Antigravity {operation} returned invalid JSON from {}: {error}",
                        endpoint_host(endpoint)
                    ))
                });
            }
            if status == StatusCode::UNAUTHORIZED {
                return Err(ApiError::Unauthorized);
            }

            let message = response
                .text()
                .map(|text| provider_error_message(&text))
                .unwrap_or_else(|_| "response body unavailable".to_string());
            failures.push(format!(
                "{}: HTTP {status} ({message})",
                endpoint_host(endpoint)
            ));
            if !FALLBACK_STATUSES.contains(&status) {
                break;
            }
        }

        Err(ApiError::Other(anyhow!(
            "Antigravity {operation} failed across all endpoints: {}",
            failures.join("; ")
        )))
    }

    fn access_token(&self, force_refresh: bool) -> Result<String> {
        let current = self.token_source.read().ok();
        let needs_refresh = force_refresh
            || current
                .as_ref()
                .map(|token| token.needs_refresh_at(Utc::now()))
                .transpose()?
                .unwrap_or(true);

        if needs_refresh {
            let _guard = refresh_lock()
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            // Another caller may have refreshed while this one waited.
            let refreshed_by_peer = !force_refresh
                && self
                    .token_source
                    .read()
                    .ok()
                    .map(|token| token.needs_refresh_at(Utc::now()))
                    .transpose()?
                    == Some(false);
            if !refreshed_by_peer {
                refresh_with_agy(&self.agy_path)?;
            }
        }

        let token = self.token_source.read().map_err(|error| {
            anyhow!(
                "Could not read agy's login from {}: {error}. Run 'agy' in Terminal and sign in.",
                self.token_source.describe()
            )
        })?;
        if token.needs_refresh_at(Utc::now())? {
            bail!(
                "agy did not refresh its OAuth session. Run 'agy models' in Terminal, then try again."
            );
        }
        if token.access_token.trim().is_empty() {
            bail!("agy's OAuth token file contains an empty access token")
        }
        Ok(token.access_token)
    }
}

fn home_dir() -> Result<PathBuf> {
    env::var_os("HOME")
        .or_else(|| env::var_os("USERPROFILE"))
        .filter(|home| !home.is_empty())
        .map(PathBuf::from)
        .ok_or_else(|| anyhow!("Could not determine the home directory needed to find agy"))
}

/// Pick the credential store this install actually uses.
///
/// An explicit `HANDY_ANTIGRAVITY_TOKEN_PATH` always wins so tests and unusual
/// setups stay in control. Otherwise a legacy token file is used when present,
/// and current agy installs fall through to the OS keyring.
fn token_source(home: &Path) -> TokenSource {
    if let Some(path) = env::var_os("HANDY_ANTIGRAVITY_TOKEN_PATH").filter(|path| !path.is_empty())
    {
        return TokenSource::File(PathBuf::from(path));
    }

    let legacy = home.join(TOKEN_RELATIVE_PATH);
    if legacy.is_file() {
        return TokenSource::File(legacy);
    }

    TokenSource::Keyring
}

fn find_agy(home: &Path) -> Result<PathBuf> {
    if let Some(path) = env::var_os("HANDY_AGY_PATH").filter(|path| !path.is_empty()) {
        let path = PathBuf::from(path);
        if path.is_file() {
            return Ok(path);
        }
        bail!(
            "HANDY_AGY_PATH does not point to a file: {}",
            path.display()
        );
    }

    for name in AGY_BINARY_NAMES {
        if let Some(path) = find_on_path(name) {
            return Ok(path);
        }
    }

    agy_install_candidates(home)
        .into_iter()
        .find(|path| path.is_file())
        .ok_or_else(|| {
            anyhow!(
                "Antigravity CLI (agy) was not found. Install and sign in to agy, or set HANDY_AGY_PATH."
            )
        })
}

/// Well-known install locations, checked only after `PATH`. A packaged GUI app
/// does not always inherit the user's shell `PATH`.
#[cfg(not(windows))]
fn agy_install_candidates(home: &Path) -> Vec<PathBuf> {
    vec![
        home.join(".local/bin/agy"),
        home.join("bin/agy"),
        PathBuf::from("/opt/homebrew/bin/agy"),
        PathBuf::from("/usr/local/bin/agy"),
        PathBuf::from("/usr/bin/agy"),
    ]
}

#[cfg(windows)]
fn agy_install_candidates(home: &Path) -> Vec<PathBuf> {
    let mut candidates = Vec::new();
    for name in AGY_BINARY_NAMES {
        candidates.push(home.join(".local").join("bin").join(name));
        candidates.push(home.join("bin").join(name));
    }
    for variable in ["LOCALAPPDATA", "APPDATA", "ProgramFiles"] {
        let Some(base) = env::var_os(variable).filter(|value| !value.is_empty()) else {
            continue;
        };
        for name in AGY_BINARY_NAMES {
            candidates.push(
                PathBuf::from(&base)
                    .join("Antigravity")
                    .join("bin")
                    .join(name),
            );
            candidates.push(PathBuf::from(&base).join("Antigravity").join(name));
        }
    }
    candidates
}

/// On Windows an executable needs its extension; elsewhere the bare name is it.
#[cfg(windows)]
const AGY_BINARY_NAMES: &[&str] = &["agy.exe", "agy.cmd", "agy.bat", "agy"];
#[cfg(not(windows))]
const AGY_BINARY_NAMES: &[&str] = &["agy"];

fn find_on_path(binary: &str) -> Option<PathBuf> {
    env::var_os("PATH").and_then(|path| {
        env::split_paths(&path)
            .map(|directory| directory.join(binary))
            .find(|candidate| candidate.is_file())
    })
}

fn refresh_with_agy(agy_path: &Path) -> Result<()> {
    let mut child = Command::new(agy_path)
        .arg("models")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .with_context(|| format!("Failed to start {}", agy_path.display()))?;
    let started = Instant::now();

    loop {
        if let Some(status) = child
            .try_wait()
            .context("Failed while waiting for agy to refresh its login")?
        {
            if status.success() {
                return Ok(());
            }
            bail!(
                "agy could not refresh its login (exit status {status}). Run 'agy models' in Terminal."
            );
        }
        if started.elapsed() >= AGY_REFRESH_TIMEOUT {
            let _ = child.kill();
            let _ = child.wait();
            bail!("Timed out waiting for 'agy models' to refresh the login")
        }
        thread::sleep(Duration::from_millis(100));
    }
}

fn read_token_file(path: &Path) -> Result<TokenDetails> {
    let contents =
        fs::read_to_string(path).with_context(|| format!("failed to read {}", path.display()))?;
    parse_token_payload(&contents).with_context(|| format!("failed to parse {}", path.display()))
}

/// Read agy's session out of the OS credential store.
///
/// The read is done on a helper thread because the platform store can raise a
/// GUI approval prompt: Handy is not the process that created the entry, so the
/// OS asks the user to allow access. Without the timeout an ignored prompt would
/// wedge model loading indefinitely.
fn read_token_from_keyring() -> Result<TokenDetails> {
    let (sender, receiver) = mpsc::channel();
    thread::spawn(move || {
        let _ = sender.send(read_keyring_secret());
    });

    match receiver.recv_timeout(KEYCHAIN_READ_TIMEOUT) {
        Ok(secret) => parse_token_payload(&secret?),
        Err(mpsc::RecvTimeoutError::Timeout) => bail!(
            "timed out waiting for access to the OS keyring. Approve Handy's request for the '{}' entry and try again",
            KEYRING_SERVICE
        ),
        Err(mpsc::RecvTimeoutError::Disconnected) => {
            bail!("the OS keyring read did not complete")
        }
    }
}

#[cfg(target_os = "macos")]
fn read_keyring_secret() -> Result<String> {
    let secret =
        security_framework::passwords::get_generic_password(KEYRING_SERVICE, KEYRING_ACCOUNT)
            .map_err(|error| {
                anyhow!("the login keychain has no readable '{KEYRING_SERVICE}' entry ({error})")
            })?;
    String::from_utf8(secret).context("the keychain entry is not valid UTF-8")
}

/// go-keyring stores Secret Service items with `service` and `username`
/// attributes, which is exactly what `secret-tool lookup` queries.
#[cfg(target_os = "linux")]
fn read_keyring_secret() -> Result<String> {
    let output = Command::new("secret-tool")
        .args([
            "lookup",
            "service",
            KEYRING_SERVICE,
            "username",
            KEYRING_ACCOUNT,
        ])
        .stdin(Stdio::null())
        .output()
        .context("failed to run 'secret-tool' to read agy's login from the keyring")?;
    if !output.status.success() {
        bail!("'secret-tool' found no '{KEYRING_SERVICE}' entry for agy");
    }
    let secret =
        String::from_utf8(output.stdout).context("the keyring entry is not valid UTF-8")?;
    if secret.trim().is_empty() {
        bail!("the keyring entry for agy is empty");
    }
    Ok(secret)
}

/// Read the generic credential go-keyring writes to the Windows Credential
/// Manager under the "service:account" target name.
///
/// `CredReadW` hands back a blob that go-keyring wrote as UTF-8, so it is
/// decoded as UTF-8 rather than as a UTF-16 Windows string.
#[cfg(windows)]
fn read_keyring_secret() -> Result<String> {
    use windows::core::HSTRING;
    use windows::Win32::Foundation::ERROR_NOT_FOUND;
    use windows::Win32::Security::Credentials::{
        CredFree, CredReadW, CREDENTIALW, CRED_TYPE_GENERIC,
    };

    let target = HSTRING::from(keyring_target_name());
    let mut credential: *mut CREDENTIALW = std::ptr::null_mut();

    // SAFETY: `target` outlives the call, and `credential` is a valid out-pointer.
    // On success Windows allocates the buffer and we free it with `CredFree`.
    unsafe {
        CredReadW(&target, CRED_TYPE_GENERIC, None, &mut credential).map_err(|error| {
            if error.code() == ERROR_NOT_FOUND.to_hresult() {
                anyhow!(
                    "Credential Manager has no '{}' entry. Run 'agy' in Terminal and sign in",
                    keyring_target_name()
                )
            } else {
                anyhow!(
                    "could not read the '{}' credential ({error})",
                    keyring_target_name()
                )
            }
        })?;
    }

    if credential.is_null() {
        bail!("Credential Manager returned an empty credential for agy");
    }

    // SAFETY: `credential` is non-null and owned by us until `CredFree`.
    let secret = unsafe {
        let blob = (*credential).CredentialBlob;
        let length = (*credential).CredentialBlobSize as usize;
        let bytes = if blob.is_null() || length == 0 {
            Vec::new()
        } else {
            std::slice::from_raw_parts(blob, length).to_vec()
        };
        CredFree(credential as *const _);
        bytes
    };

    if secret.is_empty() {
        bail!("the Credential Manager entry for agy is empty");
    }
    String::from_utf8(secret).context("the Credential Manager entry is not valid UTF-8")
}

#[cfg(not(any(target_os = "macos", target_os = "linux", windows)))]
fn read_keyring_secret() -> Result<String> {
    bail!(
        "reading agy's keyring session is not supported on this platform. Point HANDY_ANTIGRAVITY_TOKEN_PATH at a file containing agy's OAuth session"
    )
}

/// agy stores the same JSON envelope in a file and in the keyring, except that
/// go-keyring may base64-encode the value behind a marker prefix.
fn parse_token_payload(payload: &str) -> Result<TokenDetails> {
    let payload = payload.trim();
    let decoded = match payload.strip_prefix(KEYRING_BASE64_PREFIX) {
        Some(encoded) => {
            let bytes = BASE64
                .decode(encoded.trim())
                .context("stored login is not valid base64")?;
            String::from_utf8(bytes).context("stored login is not valid UTF-8")?
        }
        None => payload.to_string(),
    };
    let token: TokenFile =
        serde_json::from_str(&decoded).context("stored login is not a recognized agy session")?;
    Ok(token.token)
}

fn encode_wav(samples: &[f32]) -> Result<Vec<u8>> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: 16_000,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut cursor = Cursor::new(Vec::new());
    {
        let mut writer = hound::WavWriter::new(&mut cursor, spec)
            .context("Failed to initialize the Antigravity WAV encoder")?;
        for sample in samples {
            let finite = if sample.is_finite() { *sample } else { 0.0 };
            let pcm = (finite.clamp(-1.0, 1.0) * i16::MAX as f32).round() as i16;
            writer
                .write_sample(pcm)
                .context("Failed to encode audio for Antigravity")?;
        }
        writer
            .finalize()
            .context("Failed to finalize audio for Antigravity")?;
    }
    Ok(cursor.into_inner())
}

fn transcription_prompt(language: &str, translate_to_english: bool) -> String {
    let mut prompt = String::from(
        "Transcribe the attached audio verbatim. Preserve meaningful punctuation and capitalization. Output only the transcript text, with no preamble, Markdown, labels, or explanation.",
    );
    if language != "auto" && !language.trim().is_empty() {
        prompt.push_str(&format!(" The spoken language is {language}."));
    }
    if translate_to_english {
        prompt.push_str(
            " Translate the spoken content into English instead of returning the source language.",
        );
    }
    prompt
}

fn select_flash_model(response: &Value) -> Option<String> {
    response
        .pointer("/tieredModelIds/flash/0")
        .and_then(Value::as_str)
        .or_else(|| {
            response
                .get("defaultAgentModelId")
                .and_then(Value::as_str)
                .filter(|model| model.contains("flash"))
        })
        .or_else(|| {
            response
                .get("models")
                .and_then(Value::as_object)
                .and_then(|models| {
                    models
                        .keys()
                        .find(|model| model.contains("flash-tiered"))
                        .or_else(|| {
                            models.keys().find(|model| {
                                model.contains("flash")
                                    && !model.contains("image")
                                    && !model.contains("lite")
                                    && !model.contains("tab")
                            })
                        })
                        .map(String::as_str)
                })
        })
        .map(str::to_string)
}

fn extract_response_text(response: &Value) -> Result<String> {
    let parts = response
        .pointer("/response/candidates/0/content/parts")
        .or_else(|| response.pointer("/candidates/0/content/parts"))
        .and_then(Value::as_array)
        .ok_or_else(|| anyhow!("Antigravity returned no transcription candidate"))?;
    let text = parts
        .iter()
        .filter(|part| part.get("thought").and_then(Value::as_bool) != Some(true))
        .filter_map(|part| part.get("text").and_then(Value::as_str))
        .collect::<String>();
    if text.trim().is_empty() {
        bail!("Antigravity returned an empty transcription")
    }
    Ok(text)
}

fn request_error(error: &reqwest::Error) -> String {
    if error.is_timeout() {
        "request timed out".to_string()
    } else if error.is_connect() {
        "connection failed".to_string()
    } else {
        "request failed".to_string()
    }
}

fn provider_error_message(body: &str) -> String {
    let message = serde_json::from_str::<Value>(body)
        .ok()
        .and_then(|value| {
            value
                .pointer("/error/message")
                .and_then(Value::as_str)
                .map(str::to_string)
        })
        .unwrap_or_else(|| body.trim().to_string());
    message.chars().take(240).collect()
}

fn endpoint_host(endpoint: &str) -> &str {
    endpoint.strip_prefix("https://").unwrap_or(endpoint)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Current agy builds keep the session in the OS keyring, where go-keyring
    /// base64-encodes the value. Handy must read that shape, not just a file.
    #[test]
    fn parses_base64_wrapped_keyring_payload() {
        let plain = r#"{"auth_method":"consumer","token":{"access_token":"secret","refresh_token":"unused","token_type":"Bearer","expiry":"2030-01-02T03:04:05Z"}}"#;
        let wrapped = format!("{KEYRING_BASE64_PREFIX}{}", BASE64.encode(plain));

        let from_wrapped = parse_token_payload(&wrapped).unwrap();
        let from_plain = parse_token_payload(plain).unwrap();

        assert_eq!(from_wrapped.access_token, "secret");
        assert_eq!(from_wrapped.access_token, from_plain.access_token);
        assert_eq!(from_wrapped.expiry().unwrap(), from_plain.expiry().unwrap());
    }

    #[test]
    fn keyring_payload_with_trailing_whitespace_still_parses() {
        let plain = r#"{"token":{"access_token":"secret","expiry":"2030-01-02T03:04:05Z"}}"#;
        let wrapped = format!("{KEYRING_BASE64_PREFIX}{}\n", BASE64.encode(plain));
        assert_eq!(
            parse_token_payload(&wrapped).unwrap().access_token,
            "secret"
        );
    }

    #[test]
    fn rejects_payload_that_is_not_an_agy_session() {
        assert!(parse_token_payload("not json at all").is_err());
        // A bare Google credential file (no "token" envelope) is not agy's shape.
        assert!(parse_token_payload(r#"{"access_token":"x","expiry_date":1}"#).is_err());
    }

    /// An install with no legacy token file must fall through to the keyring
    /// rather than reporting the signed-in account as missing.
    #[test]
    fn defaults_to_keyring_when_no_legacy_token_file_exists() {
        let home = std::env::temp_dir().join("handy-antigravity-absent-home");
        assert_eq!(token_source(&home), TokenSource::Keyring);
    }

    #[test]
    fn prefers_legacy_token_file_when_present() {
        let home =
            std::env::temp_dir().join(format!("handy-antigravity-legacy-{}", std::process::id()));
        let token = home.join(TOKEN_RELATIVE_PATH);
        fs::create_dir_all(token.parent().unwrap()).unwrap();
        fs::write(&token, "{}").unwrap();

        let source = token_source(&home);
        fs::remove_dir_all(&home).ok();

        assert_eq!(source, TokenSource::File(token));
    }

    /// go-keyring documents the Windows equivalent of a service/account pair as
    /// a single `cmdkey /generic:"service:user"` target, so the joined name is
    /// what Credential Manager must be asked for.
    #[test]
    fn windows_target_name_joins_service_and_account() {
        assert_eq!(keyring_target_name(), "gemini:antigravity");
    }

    /// A bare "agy" is not executable on Windows, so discovery has to try the
    /// extension variants before giving up.
    #[test]
    fn agy_binary_names_cover_the_platform() {
        assert!(AGY_BINARY_NAMES.contains(&"agy"));
        if cfg!(windows) {
            assert!(
                AGY_BINARY_NAMES.contains(&"agy.exe"),
                "Windows discovery must look for agy.exe"
            );
        }
    }

    #[test]
    fn agy_install_candidates_are_absolute_and_named() {
        let home = PathBuf::from(if cfg!(windows) {
            "C:\\Users\\test"
        } else {
            "/home/test"
        });
        let candidates = agy_install_candidates(&home);
        assert!(!candidates.is_empty(), "no fallback install locations");
        assert!(candidates.iter().all(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.starts_with("agy"))
        }));
    }

    #[test]
    fn describes_each_source_for_actionable_errors() {
        assert!(TokenSource::Keyring.describe().contains(KEYRING_SERVICE));
        assert_eq!(
            TokenSource::File(PathBuf::from("/tmp/session.json")).describe(),
            "/tmp/session.json"
        );
    }

    /// Live check against this machine's real agy session. Ignored by default:
    /// it touches the OS keyring and may raise an approval prompt. Run with
    /// `cargo test --lib live_keyring_read_smoke -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn live_keyring_read_smoke() {
        let details = read_token_from_keyring().expect("keyring read failed");
        assert!(
            !details.access_token.trim().is_empty(),
            "empty access token"
        );
        let expiry = details.expiry().expect("invalid expiry");
        println!("LIVE expiry        = {expiry}");
        println!(
            "LIVE needs_refresh = {}",
            details.needs_refresh_at(Utc::now()).unwrap()
        );
        println!("LIVE token_len     = {}", details.access_token.len());
    }

    #[test]
    fn parses_agy_token_and_refresh_window() {
        let token: TokenFile = serde_json::from_str(
            r#"{"auth_method":"consumer","token":{"access_token":"secret","refresh_token":"unused","token_type":"Bearer","expiry":"2030-01-02T03:04:05Z"}}"#,
        )
        .unwrap();
        assert_eq!(token.token.access_token, "secret");
        assert!(!token
            .token
            .needs_refresh_at(
                DateTime::parse_from_rfc3339("2030-01-02T02:00:00Z")
                    .unwrap()
                    .into()
            )
            .unwrap());
        assert!(token
            .token
            .needs_refresh_at(
                DateTime::parse_from_rfc3339("2030-01-02T03:03:30Z")
                    .unwrap()
                    .into()
            )
            .unwrap());
    }

    #[test]
    fn encodes_valid_mono_16khz_wav_and_sanitizes_samples() {
        let bytes = encode_wav(&[-2.0, -0.5, f32::NAN, 0.5, 2.0]).unwrap();
        assert_eq!(&bytes[0..4], b"RIFF");
        assert_eq!(&bytes[8..12], b"WAVE");
        let mut reader = hound::WavReader::new(Cursor::new(bytes)).unwrap();
        assert_eq!(reader.spec().channels, 1);
        assert_eq!(reader.spec().sample_rate, 16_000);
        assert_eq!(reader.spec().bits_per_sample, 16);
        let samples = reader
            .samples::<i16>()
            .collect::<std::result::Result<Vec<_>, _>>()
            .unwrap();
        assert_eq!(samples.len(), 5);
        assert_eq!(samples[0], -i16::MAX);
        assert_eq!(samples[2], 0);
        assert_eq!(samples[4], i16::MAX);
    }

    #[test]
    fn selects_current_tiered_flash_model() {
        let response = json!({
            "defaultAgentModelId": "gemini-older-flash",
            "tieredModelIds": { "flash": ["gemini-current-flash-tiered"] }
        });
        assert_eq!(
            select_flash_model(&response).as_deref(),
            Some("gemini-current-flash-tiered")
        );
    }

    #[test]
    fn extracts_text_from_cloud_code_envelope() {
        let response = json!({
            "response": { "candidates": [{ "content": { "parts": [
                { "text": "hello" }, { "thought": true, "text": "hidden reasoning" }, { "text": " world" }
            ] } }] }
        });
        assert_eq!(extract_response_text(&response).unwrap(), "hello world");
    }

    #[test]
    fn prompt_is_explicit_about_language_and_translation() {
        let prompt = transcription_prompt("fr", true);
        assert!(prompt.contains("spoken language is fr"));
        assert!(prompt.contains("Translate"));
        assert!(prompt.contains("only the transcript text"));
    }

    #[test]
    fn provider_errors_are_bounded_and_structured() {
        let body = json!({ "error": { "message": "quota exhausted" } }).to_string();
        assert_eq!(provider_error_message(&body), "quota exhausted");
        assert_eq!(provider_error_message("plain failure"), "plain failure");
    }
}
