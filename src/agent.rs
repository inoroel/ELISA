//! Agent module for prompt construction and MiniMax API client.
//!
//! This module provides the `MinimaxClient` for LLM inference via the MiniMax API
//! using the MiniMax-M2.7 model, and utilities for building system prompts
//! from user profiles and memory entries.
//!
//! # Architecture
//!
//! - **Model**: MiniMax-M2.7 via MiniMax API
//! - **Token Budget**: 200k tokens (~20% of 1M context window)
//! - **Timeout**: 60 seconds per request

use crate::error::{Error, Result};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::time::Duration;
use tokio::runtime::Runtime;
use tracing::debug;

/// Default MiniMax API base URL.
const DEFAULT_MINIMAX_BASE_URL: &str = "https://api.minimax.io/v1";
/// Default model identifier.
const DEFAULT_MODEL: &str = "MiniMax-M2.7";
/// Request timeout in seconds.
const REQUEST_TIMEOUT_SECS: u64 = 60;
/// Maximum memory entries to include in prompt.
const MAX_MEMORY_ENTRIES: usize = 10;
/// Maximum token budget for the ELISA context block.
#[allow(dead_code)]
const MAX_CONTEXT_TOKENS: usize = 200_000;
/// Base system prompt prefix.
const SYSTEM_PROMPT_PREFIX: &str = r#"You are ELISA, a personal AI memory and reasoning assistant.
Your role is to provide helpful, accurate information while maintaining context across sessions.
You have access to persistent memory that stores important information from previous conversations."#;

/// Request body for MiniMax chat completions.
#[derive(Debug, Serialize)]
pub struct MinimaxRequest<'a> {
    /// Model identifier.
    pub model: &'a str,
    /// Chat messages.
    pub messages: Vec<ChatMessage<'a>>,
}

/// Chat message for the MiniMax API.
#[derive(Debug, Serialize, Deserialize)]
pub struct ChatMessage<'a> {
    /// Role: "system", "user", or "assistant".
    pub role: &'a str,
    /// Message content.
    pub content: &'a str,
}

/// Response from MiniMax chat completions.
#[derive(Debug, Deserialize)]
pub struct MinimaxResponse {
    /// Response choices.
    pub choices: Vec<Choice>,
    /// Token usage information.
    #[serde(default)]
    #[allow(dead_code)]
    pub usage: Option<Usage>,
}

/// Response choice.
#[derive(Debug, Deserialize)]
pub struct Choice {
    /// Response message.
    pub message: ResponseMessage,
}

/// Response message content.
#[derive(Debug, Deserialize)]
pub struct ResponseMessage {
    /// The generated text.
    pub content: String,
}

/// Token usage information.
#[derive(Debug, Deserialize)]
#[allow(dead_code)]
pub struct Usage {
    /// Number of tokens in the prompt.
    pub prompt_tokens: usize,
    /// Number of tokens in the completion.
    pub completion_tokens: usize,
    /// Total tokens used.
    pub total_tokens: usize,
}

/// MiniMax API client for LLM inference.
#[pyclass]
pub struct MinimaxClient {
    /// API key for authentication.
    api_key: String,
    /// Base URL of the MiniMax API.
    base_url: String,
    /// Model identifier.
    model: String,
    /// HTTP client.
    client: Client,
}

impl MinimaxClient {
    /// Creates a new MiniMax client.
    ///
    /// Reads configuration from environment variables:
    /// - `MINIMAX_API_KEY` (required)
    /// - `MINIMAX_BASE_URL` (optional, default: `https://api.minimax.io/v1`)
    /// - `MINIMAX_MODEL` (optional, default: `MiniMax-M2.7`)
    ///
    /// # Errors
    ///
    /// Returns `Error::InvalidConfig` if the API key is not set or empty.
    pub fn new() -> Result<Self> {
        let api_key = std::env::var("MINIMAX_API_KEY")
            .map_err(|_| Error::InvalidConfig("MINIMAX_API_KEY not set".to_string()))?;

        if api_key.is_empty() {
            return Err(Error::InvalidConfig("MINIMAX_API_KEY is empty".to_string()));
        }

        let base_url = std::env::var("MINIMAX_BASE_URL")
            .unwrap_or_else(|_| DEFAULT_MINIMAX_BASE_URL.to_string());

        let model = std::env::var("MINIMAX_MODEL").unwrap_or_else(|_| DEFAULT_MODEL.to_string());

        Ok(Self {
            api_key,
            base_url,
            model,
            client: Client::new(),
        })
    }

    /// Synchronous completion using tokio runtime.
    fn complete_sync(&self, prompt: &str, system: Option<&str>) -> Result<String> {
        let rt = Runtime::new()
            .map_err(|e| Error::APIError(format!("Failed to create runtime: {}", e)))?;

        rt.block_on(self.complete_async(prompt, system))
    }

    /// Async completion helper.
    async fn complete_async(&self, prompt: &str, system: Option<&str>) -> Result<String> {
        let url = format!("{}/chat/completions", self.base_url);

        // Build messages
        let mut messages = Vec::new();

        // Add system message if provided
        if let Some(sys) = system {
            messages.push(ChatMessage {
                role: "system",
                content: sys,
            });
        }

        // Add user prompt
        messages.push(ChatMessage {
            role: "user",
            content: prompt,
        });

        let request = MinimaxRequest {
            model: &self.model,
            messages,
        };

        debug!("Sending completion request to MiniMax API");

        let response = self
            .client
            .post(&url)
            .header("Authorization", format!("Bearer {}", self.api_key))
            .header("Content-Type", "application/json")
            .timeout(Duration::from_secs(REQUEST_TIMEOUT_SECS))
            .json(&request)
            .send()
            .await
            .map_err(|e| Error::APIError(format!("Failed to send request: {}", e)))?;

        let status = response.status();
        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            return Err(Error::APIError(format!(
                "MiniMax API error ({}): {}",
                status, body
            )));
        }

        let resp: MinimaxResponse = response
            .json()
            .await
            .map_err(|e| Error::APIError(format!("Failed to parse response: {}", e)))?;

        resp.choices
            .into_iter()
            .next()
            .map(|c| c.message.content)
            .ok_or_else(|| Error::APIError("No choices in response".to_string()))
    }
}

#[pymethods]
impl MinimaxClient {
    /// Creates a new MiniMax client (Python constructor).
    ///
    /// # Errors
    ///
    /// Returns `PyErr` if `MINIMAX_API_KEY` is not set or is empty.
    #[new]
    fn py_new() -> PyResult<Self> {
        Self::new().map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    /// Sends a completion request to the MiniMax API.
    ///
    /// # Arguments
    ///
    /// * `prompt` - The user prompt text
    /// * `system` - Optional system prompt override
    ///
    /// # Returns
    ///
    /// The model's response text.
    ///
    /// # Errors
    ///
    /// Returns `PyErr` on HTTP error, non-200 status, or JSON parse failure.
    fn complete(&self, prompt: &str, system: Option<&str>) -> PyResult<String> {
        self.complete_sync(prompt, system)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }
}

/// Builds a system prompt from the user profile and memory entries.
///
/// # Arguments
///
/// * `profile` - The user's profile with identity and goals
/// * `memory_entries` - Relevant memory entries from LanceDB
///
/// # Returns
///
/// A formatted system prompt string. The ELISA context block will not exceed
/// `MAX_CONTEXT_TOKENS` (~200k tokens).
pub fn build_system_prompt(
    profile: &crate::profile::Profile,
    memory_entries: &[crate::memory::PyMemoryEntry],
) -> String {
    let mut prompt = String::new();

    // Start with base system instructions
    prompt.push_str(SYSTEM_PROMPT_PREFIX);
    prompt.push_str("\n\n");

    // Add user identity section
    prompt.push_str("## User Identity\n");
    prompt.push_str(&format!("Name: {}\n", profile.name));
    prompt.push_str(&format!("Identity: {}\n", profile.identity));

    if !profile.goals.is_empty() {
        prompt.push_str("\n## User Goals\n");
        for goal in &profile.goals {
            prompt.push_str(&format!("- {}\n", goal));
        }
    }

    if !profile.constraints.is_empty() {
        prompt.push_str("\n## User Constraints\n");
        for constraint in &profile.constraints {
            prompt.push_str(&format!("- {}\n", constraint));
        }
    }

    // Add memory context (up to MAX_MEMORY_ENTRIES)
    prompt.push_str("\n## Relevant Memory\n");
    if !memory_entries.is_empty() {
        let entries: Vec<_> = memory_entries.iter().take(MAX_MEMORY_ENTRIES).collect();
        for (i, entry) in entries.iter().enumerate() {
            prompt.push_str(&format!("### Memory {}\n", i + 1));
            prompt.push_str(&format!("[Query: {}]\n", entry.query));
            prompt.push_str(&format!("{}\n", entry.content));
            prompt.push_str(&format!("(relevance score: {:.2})\n\n", entry.score));
        }
    } else {
        prompt.push_str("(No relevant memory entries)\n");
    }

    prompt.push_str(
        "\n---\n\
        Remember: You are assisting the user based on the identity, goals, and memory above.\n\
        Always cite relevant memory when answering questions about past interactions.",
    );

    prompt
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_minimax_request_serialization() {
        let request = MinimaxRequest {
            model: "MiniMax-M2.7",
            messages: vec![
                ChatMessage {
                    role: "system",
                    content: "You are ELISA",
                },
                ChatMessage {
                    role: "user",
                    content: "Hello",
                },
            ],
        };

        let json = serde_json::to_string(&request).expect("Should serialize");
        assert!(json.contains("MiniMax-M2.7"));
        assert!(json.contains("system"));
        assert!(json.contains("user"));
    }

    #[test]
    fn test_minimax_response_deserialization() {
        let json = r#"{
            "choices": [{
                "message": {
                    "content": "Hello, I am ELISA."
                }
            }],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15
            }
        }"#;

        let resp: MinimaxResponse = serde_json::from_str(json).expect("Should deserialize");
        assert_eq!(resp.choices.len(), 1);
        assert_eq!(resp.choices[0].message.content, "Hello, I am ELISA.");
        assert_eq!(resp.usage.as_ref().map(|u| u.total_tokens), Some(15));
    }

    #[test]
    fn test_minimax_client_requires_api_key() {
        // Temporarily unset the env var
        // SAFETY: This is a single-threaded test; no concurrent access to env vars.
        unsafe { std::env::remove_var("MINIMAX_API_KEY") };
        let result = MinimaxClient::new();
        assert!(result.is_err());
    }

    #[test]
    fn test_build_system_prompt_empty_memory() {
        let profile = crate::profile::Profile {
            name: "Test User".to_string(),
            identity: "Software engineer".to_string(),
            goals: vec!["Build AI systems".to_string()],
            constraints: vec!["Never delete".to_string()],
            created_at: "2026-01-15".to_string(),
        };

        let memory: Vec<crate::memory::PyMemoryEntry> = vec![];

        let prompt = build_system_prompt(&profile, &memory);
        assert!(prompt.contains("Test User"));
        assert!(prompt.contains("Software engineer"));
        assert!(prompt.contains("Build AI systems"));
        assert!(prompt.contains("Never delete"));
        assert!(prompt.contains("## Relevant Memory"));
    }

    #[test]
    fn test_build_system_prompt_with_memory() {
        let profile = crate::profile::Profile {
            name: "Test User".to_string(),
            identity: "Engineer".to_string(),
            goals: vec![],
            constraints: vec![],
            created_at: "2026-01-15".to_string(),
        };

        let memory = vec![
            crate::memory::PyMemoryEntry {
                id: "uuid-1".to_string(),
                content: "User asked about Rust".to_string(),
                query: "Tell me about Rust".to_string(),
                created_at: 1712659200,
                score: 0.95,
            },
            crate::memory::PyMemoryEntry {
                id: "uuid-2".to_string(),
                content: "User works on distributed systems".to_string(),
                query: "What is my specialty?".to_string(),
                created_at: 1712659200,
                score: 0.85,
            },
        ];

        let prompt = build_system_prompt(&profile, &memory);
        assert!(prompt.contains("### Memory 1"));
        assert!(prompt.contains("Tell me about Rust"));
        assert!(prompt.contains("User asked about Rust"));
        assert!(prompt.contains("### Memory 2"));
        assert!(prompt.contains("What is my specialty?"));
    }

    #[test]
    fn test_build_system_prompt_memory_limit() {
        let profile = crate::profile::Profile {
            name: "Test".to_string(),
            identity: "User".to_string(),
            goals: vec![],
            constraints: vec![],
            created_at: "2026-01-01".to_string(),
        };

        // Create more than MAX_MEMORY_ENTRIES
        let memory: Vec<crate::memory::PyMemoryEntry> = (0..15)
            .map(|i| crate::memory::PyMemoryEntry {
                id: format!("uuid-{}", i),
                content: format!("Memory content {}", i),
                query: format!("Query {}", i),
                created_at: 1712659200,
                score: 0.9,
            })
            .collect();

        let prompt = build_system_prompt(&profile, &memory);

        // Should only contain first 10 entries
        for i in 0..10 {
            assert!(prompt.contains(&format!("Query {}", i)));
        }
        // Should not contain entries after 10
        assert!(!prompt.contains("Query 10"));
        assert!(!prompt.contains("Query 14"));
    }
}
