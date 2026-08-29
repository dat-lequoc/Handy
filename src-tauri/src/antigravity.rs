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
use std::sync::{Mutex, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

const TOKEN_RELATIVE_PATH: &str = ".gemini/antigravity-cli/antigravity-oauth-token";
const TOKEN_REFRESH_MARGIN_SECONDS: i64 = 60;
const AGY_REFRESH_TIMEOUT: Duration = Duration::from_secs(60);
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

/// Batch transcription client backed by the signed-in Antigravity CLI account.
///
/// Handy never owns or refreshes Google OAuth credentials. It reads agy's token
/// file and asks agy itself to refresh the session when it is close to expiry.
pub struct AntigravityClient {
    agy_path: PathBuf,
    token_path: PathBuf,
    project_id: Option<String>,
    model_id: Option<String>,
}

impl AntigravityClient {
    pub fn new() -> Result<Self> {
        let home = home_dir()?;
        let token_path = token_path(&home);
        let agy_path = find_agy(&home)?;
        let client = Self {
            agy_path,
            token_path,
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
        let current = read_token(&self.token_path).ok();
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
                && read_token(&self.token_path)
                    .ok()
                    .map(|token| token.needs_refresh_at(Utc::now()))
                    .transpose()?
                    == Some(false);
            if !refreshed_by_peer {
                refresh_with_agy(&self.agy_path)?;
            }
        }

        let token = read_token(&self.token_path).map_err(|error| {
            anyhow!(
                "Could not read agy's login at {}: {error}. Run 'agy' in Terminal and sign in.",
                self.token_path.display()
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

fn token_path(home: &Path) -> PathBuf {
    env::var_os("HANDY_ANTIGRAVITY_TOKEN_PATH")
        .filter(|path| !path.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| home.join(TOKEN_RELATIVE_PATH))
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

    if let Some(path) = find_on_path("agy") {
        return Ok(path);
    }

    let candidates = [
        home.join(".local/bin/agy"),
        home.join("bin/agy"),
        PathBuf::from("/opt/homebrew/bin/agy"),
        PathBuf::from("/usr/local/bin/agy"),
        PathBuf::from("/usr/bin/agy"),
    ];
    candidates
        .into_iter()
        .find(|path| path.is_file())
        .ok_or_else(|| {
            anyhow!(
                "Antigravity CLI (agy) was not found. Install and sign in to agy, or set HANDY_AGY_PATH."
            )
        })
}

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

fn read_token(path: &Path) -> Result<TokenDetails> {
    let contents =
        fs::read_to_string(path).with_context(|| format!("failed to read {}", path.display()))?;
    let token: TokenFile = serde_json::from_str(&contents)
        .with_context(|| format!("failed to parse {}", path.display()))?;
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
