//! User profile loader and validator for ELISA.
//!
//! Loads and validates `.elisa_profile.md` which contains the user's identity,
//! goals, and constraints. This file is managed by the user directly and is
//! read-only for agents.
//!
//! # Profile Format
//!
//! The profile uses YAML frontmatter:
//! ```yaml
//! ---
//! name: "User Name"
//! identity: "Senior software engineer..."
//! goals: ["Goal 1", "Goal 2"]
//! constraints: ["Constraint 1", "Constraint 2"]
//! created_at: "2026-01-15"
//! ---
//! ```

use crate::error::{Error, Result};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use std::fs;
use std::path::PathBuf;

/// Default profile path.
const DEFAULT_PROFILE_PATH: &str = "~/.elisa_profile.md";

/// Profile frontmatter fields.
#[derive(Debug, serde::Deserialize)]
struct ProfileFrontmatter {
    name: String,
    identity: String,
    goals: Vec<String>,
    constraints: Vec<String>,
    created_at: String,
}

/// User profile with identity and context for prompt construction.
#[pyclass]
pub struct Profile {
    /// User's display name.
    pub name: String,
    /// User's identity description.
    pub identity: String,
    /// User's goals.
    pub goals: Vec<String>,
    /// User's constraints.
    pub constraints: Vec<String>,
    /// Creation date.
    pub created_at: String,
}

impl Profile {
    /// Loads the profile from the default or configured path.
    ///
    /// Reads `ELISA_PROFILE_PATH` env var or `~/.elisa_profile.md`.
    ///
    /// # Errors
    ///
    /// Returns `Error::NotFound` if the profile file doesn't exist.
    /// Returns `Error::SerializationError` if YAML parsing fails.
    fn load() -> Result<Self> {
        let path = Self::profile_path()?;

        let content = fs::read_to_string(&path)
            .map_err(|e| Error::NotFound(format!("Profile not found at {:?}: {}", path, e)))?;

        Self::parse(&content)
    }

    /// Returns the profile file path.
    fn profile_path() -> Result<PathBuf> {
        let path = std::env::var("ELISA_PROFILE_PATH")
            .unwrap_or_else(|_| DEFAULT_PROFILE_PATH.to_string());

        // Expand tilde
        let expanded = if path.starts_with("~/") {
            if let Some(home) = dirs::home_dir() {
                path.replace("~", home.to_string_lossy().as_ref())
            } else {
                path
            }
        } else {
            path
        };

        Ok(PathBuf::from(expanded))
    }

    /// Parses profile content from markdown with YAML frontmatter.
    ///
    /// # Arguments
    ///
    /// * `content` - Full file content including frontmatter and body
    ///
    /// # Errors
    ///
    /// Returns `Error::ValidationError` if required fields are missing.
    fn parse(content: &str) -> Result<Self> {
        // Extract YAML frontmatter between --- markers
        let start = content.find("---").ok_or_else(|| {
            Error::ValidationError("Missing frontmatter start marker".to_string())
        })?;

        let after_start = &content[start + 3..];
        let end = after_start
            .find("---")
            .ok_or_else(|| Error::ValidationError("Missing frontmatter end marker".to_string()))?;

        let yaml_content = &after_start[..end];

        let fm: ProfileFrontmatter = serde_yaml::from_str(yaml_content)
            .map_err(|e| Error::SerializationError(format!("Failed to parse YAML: {}", e)))?;

        Ok(Self {
            name: fm.name,
            identity: fm.identity,
            goals: fm.goals,
            constraints: fm.constraints,
            created_at: fm.created_at,
        })
    }
}

/// Loads the user profile.
///
/// # Returns
///
/// A `Profile` object with the user's identity, goals, and constraints.
///
/// # Errors
///
/// Returns `PyErr` if the profile file doesn't exist, is empty, or cannot be parsed.
#[pyfunction]
pub fn load_profile() -> PyResult<Profile> {
    Profile::load().map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

/// Formats the profile for inclusion in a system prompt.
///
/// # Arguments
///
/// * `profile` - The profile to format
///
/// # Returns
///
/// A formatted string with the user's identity block.
pub fn format_for_prompt(profile: &Profile) -> String {
    let mut output = String::new();
    output.push_str("## Identity\n");
    output.push_str(&format!("Name: {}\n", profile.name));
    output.push_str(&format!("Identity: {}\n", profile.identity));

    if !profile.goals.is_empty() {
        output.push_str("\n## Goals\n");
        for goal in &profile.goals {
            output.push_str(&format!("- {}\n", goal));
        }
    }

    if !profile.constraints.is_empty() {
        output.push_str("\n## Constraints\n");
        for constraint in &profile.constraints {
            output.push_str(&format!("- {}\n", constraint));
        }
    }

    output
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_profile() {
        let content = r#"---
name: "Test User"
identity: "Senior software engineer"
goals: ["Build AI systems", "Maintain memory"]
constraints: ["Never delete without confirmation"]
created_at: "2026-01-15"
---

Additional content after frontmatter.
"#;

        let profile = Profile::parse(content).expect("Failed to parse profile");
        assert_eq!(profile.name, "Test User");
        assert_eq!(profile.identity, "Senior software engineer");
        assert_eq!(profile.goals.len(), 2);
        assert_eq!(profile.constraints.len(), 1);
        assert_eq!(profile.created_at, "2026-01-15");
    }

    #[test]
    fn test_parse_profile_empty_arrays() {
        let content = r#"---
name: "Minimal User"
identity: "Just a user"
goals: []
constraints: []
created_at: "2026-01-01"
---
"#;

        let profile = Profile::parse(content).expect("Failed to parse profile");
        assert_eq!(profile.name, "Minimal User");
        assert!(profile.goals.is_empty());
        assert!(profile.constraints.is_empty());
    }

    #[test]
    fn test_parse_profile_missing_end_marker() {
        let content = r#"---
name: "Test User"
identity: "Engineer"
created_at: "2026-01-15"

No closing marker.
"#;

        let result = Profile::parse(content);
        assert!(result.is_err());
    }

    #[test]
    fn test_format_for_prompt() {
        let profile = Profile {
            name: "Test User".to_string(),
            identity: "Software engineer".to_string(),
            goals: vec!["Goal 1".to_string()],
            constraints: vec!["Constraint 1".to_string()],
            created_at: "2026-01-15".to_string(),
        };

        let output = format_for_prompt(&profile);
        assert!(output.contains("## Identity"));
        assert!(output.contains("Test User"));
        assert!(output.contains("Software engineer"));
        assert!(output.contains("## Goals"));
        assert!(output.contains("Goal 1"));
        assert!(output.contains("## Constraints"));
        assert!(output.contains("Constraint 1"));
    }

    #[test]
    fn test_format_for_prompt_minimal() {
        let profile = Profile {
            name: "Minimal".to_string(),
            identity: "Just a user".to_string(),
            goals: vec![],
            constraints: vec![],
            created_at: "2026-01-01".to_string(),
        };

        let output = format_for_prompt(&profile);
        assert!(output.contains("## Identity"));
        assert!(output.contains("Minimal"));
        assert!(!output.contains("## Goals"));
        assert!(!output.contains("## Constraints"));
    }
}
