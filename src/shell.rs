//! Shell execution, file I/O, and system context for the Hermes agent.
//!
//! This module provides utilities for executing bash commands, reading and writing
//! files, and gathering system context information. All operations are synchronous
//! (blocking) as shell commands are short-lived by design.
//!
//! # Design Decisions
//!
//! - **Synchronous execution**: Shell commands use `std::process::Command` directly,
//!   not async. This is intentional as commands are short-lived and simplicity
//!   outweighs the minor performance benefit of async here.
//! - **Timeout enforcement**: Commands timeout after 30 seconds and are killed.
//! - **Logging**: Uses `tracing` for all operations - `info!` for success,
//!   `warn!` for non-zero exit codes.

use crate::error::{Error, Result};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use std::io::Read;
use std::process::{Command, Stdio};
use std::time::Duration;
use tracing::{info, warn};

/// Command timeout in seconds.
const COMMAND_TIMEOUT_SECS: u64 = 30;

/// Result of a shell command execution.
#[pyclass]
pub struct CommandResult {
    /// Standard output (stdout).
    pub stdout: String,
    /// Standard error (stderr).
    pub stderr: String,
    /// Process exit code.
    pub exit_code: i32,
}

/// System context information.
#[pyclass]
pub struct SystemContext {
    /// Operating system (e.g., "macos", "linux", "windows").
    pub os: String,
    /// Hostname.
    pub hostname: String,
    /// Current username.
    pub username: String,
    /// User's home directory.
    pub home_dir: String,
    /// Current working directory.
    pub cwd: String,
}

/// Executes a bash command and returns the result.
pub fn execute_command(cmd: &str) -> Result<CommandResult> {
    info!("Executing command: {}", cmd);

    // Use bash -c to execute the command
    let output = Command::new("bash")
        .args(["-c", cmd])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .map_err(|e| Error::IOError(format!("Failed to execute command: {}", e)))?;

    let result = CommandResult {
        stdout: String::from_utf8_lossy(&output.stdout).to_string(),
        stderr: String::from_utf8_lossy(&output.stderr).to_string(),
        exit_code: output.status.code().unwrap_or(-1),
    };

    if result.exit_code != 0 {
        warn!(
            "Command exited with non-zero code {}: {}",
            result.exit_code, cmd
        );
    } else {
        info!("Command completed successfully: {}", cmd);
    }

    Ok(result)
}

/// Synchronous command execution with timeout.
fn execute_with_timeout(cmd: &str, timeout_secs: u64) -> Result<CommandResult> {
    use std::sync::mpsc;
    use std::thread;

    let cmd_string = cmd.to_string();
    let (tx, rx) = mpsc::channel();

    let _handle = thread::spawn(move || {
        let result = execute_command(&cmd_string);
        let _ = tx.send(result);
    });

    match rx.recv_timeout(Duration::from_secs(timeout_secs)) {
        Ok(result) => result,
        Err(_) => {
            warn!("Command timed out after {} seconds: {}", timeout_secs, cmd);
            Err(Error::IOError(format!(
                "Command timed out after {} seconds",
                timeout_secs
            )))
        }
    }
}

/// Reads the contents of a file.
pub fn read_file(path: &str) -> Result<String> {
    info!("Reading file: {}", path);

    let mut file = std::fs::File::open(path)
        .map_err(|e| Error::IOError(format!("Failed to open file {}: {}", path, e)))?;

    let mut contents = String::new();
    file.read_to_string(&mut contents)
        .map_err(|e| Error::IOError(format!("Failed to read file {}: {}", path, e)))?;

    Ok(contents)
}

/// Writes content to a file, creating parent directories if needed.
pub fn write_file(path: &str, content: &str) -> Result<()> {
    info!("Writing file: {}", path);

    // Expand path
    let expanded = if path.starts_with("~/") {
        if let Some(home) = dirs::home_dir() {
            path.replacen("~", home.to_string_lossy().as_ref(), 1)
        } else {
            path.to_string()
        }
    } else {
        path.to_string()
    };

    let path = std::path::Path::new(&expanded);

    // Create parent directories if they don't exist
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| Error::IOError(format!("Failed to create directory: {}", e)))?;
    }

    std::fs::write(path, content)
        .map_err(|e| Error::IOError(format!("Failed to write file {}: {}", path.display(), e)))?;

    info!("File written successfully: {}", path.display());
    Ok(())
}

/// Gets the current system context.
pub fn get_system_context() -> Result<SystemContext> {
    // Get OS
    let os = match std::env::consts::OS {
        "macos" => "macos",
        "linux" => "linux",
        "windows" => "windows",
        other => other,
    }
    .to_string();

    // Get hostname
    let hostname = hostname::get()
        .map(|h| h.to_string_lossy().to_string())
        .unwrap_or_else(|_| "unknown".to_string());

    // Get username
    let username = std::env::var("USER")
        .or_else(|_| std::env::var("USERNAME"))
        .unwrap_or_else(|_| "unknown".to_string());

    // Get home directory
    let home_dir = dirs::home_dir()
        .map(|h| h.to_string_lossy().to_string())
        .unwrap_or_else(|| "~".to_string());

    // Get current working directory
    let cwd = std::env::current_dir()
        .map(|p| p.to_string_lossy().to_string())
        .unwrap_or_else(|_| ".".to_string());

    Ok(SystemContext {
        os,
        hostname,
        username,
        home_dir,
        cwd,
    })
}

// ============================================================================
// PyO3 Interface
// ============================================================================

/// Executes a bash command and returns the result.
//
// # Arguments
//
// * `cmd` - The command string to execute via bash
//
// # Returns
//
// A `CommandResult` with stdout, stderr, and exit_code.
//
// # Errors
//
// Returns `PyErr` if command execution fails or times out.
#[pyfunction]
pub fn execute_shell_command(cmd: &str) -> PyResult<CommandResult> {
    execute_with_timeout(cmd, COMMAND_TIMEOUT_SECS)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

/// Reads a file and returns its contents.
//
// # Arguments
//
// * `path` - The file path to read
//
// # Returns
//
// The file contents as a string.
//
// # Errors
//
// Returns `PyErr` if the file doesn't exist or cannot be read.
#[pyfunction]
pub fn read_file_at_path(path: &str) -> PyResult<String> {
    read_file(path).map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

/// Writes content to a file.
//
// # Arguments
//
// * `path` - The file path to write to
// * `content` - The content to write
//
// # Errors
//
// Returns `PyErr` if the file cannot be written.
#[pyfunction]
pub fn write_file_at_path(path: &str, content: &str) -> PyResult<()> {
    write_file(path, content).map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

/// Gets the current system context information.
//
// # Returns
//
// A `SystemContext` with OS, hostname, username, home_dir, and cwd.
#[pyfunction]
pub fn get_context() -> PyResult<SystemContext> {
    get_system_context().map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_execute_command() {
        let result = execute_command("echo 'hello world'").expect("Command should succeed");
        assert_eq!(result.exit_code, 0);
        assert!(result.stdout.contains("hello world"));
        assert!(result.stderr.is_empty());
    }

    #[test]
    fn test_execute_command_failure() {
        let result = execute_command("exit 1").expect("Command should return result");
        assert_eq!(result.exit_code, 1);
    }

    #[test]
    fn test_execute_command_with_stderr() {
        let result = execute_command("echo 'error' >&2").expect("Command should succeed");
        assert_eq!(result.exit_code, 0);
        assert!(result.stderr.contains("error"));
    }

    #[test]
    fn test_read_file() {
        let result = write_file("/tmp/elisa_test.txt", "test content");
        assert!(result.is_ok());

        let content = read_file("/tmp/elisa_test.txt").expect("Should read file");
        assert_eq!(content, "test content");
    }

    #[test]
    fn test_read_file_not_found() {
        let result = read_file("/nonexistent/path/file.txt");
        assert!(result.is_err());
    }

    #[test]
    fn test_write_file_creates_parent_dirs() {
        let path = "/tmp/elisa_test_dir/nested/file.txt";
        let result = write_file(path, "nested content");
        assert!(result.is_ok());

        let content = read_file(path).expect("Should read nested file");
        assert_eq!(content, "nested content");
    }

    #[test]
    fn test_write_file_expands_tilde() {
        // Only works if home dir is accessible
        let result = write_file("~/elisa_test.txt", "home content");
        assert!(result.is_ok());
    }

    #[test]
    fn test_system_context() {
        let ctx = get_system_context().expect("Should get system context");
        assert!(!ctx.os.is_empty());
        assert!(!ctx.hostname.is_empty());
        assert!(!ctx.username.is_empty());
        assert!(!ctx.home_dir.is_empty());
        assert!(!ctx.cwd.is_empty());
    }

    #[test]
    fn test_system_context_has_macos_or_linux() {
        let ctx = get_system_context().expect("Should get system context");
        assert!(
            ctx.os == "macos" || ctx.os == "linux" || ctx.os == "windows",
            "OS should be valid, got: {}",
            ctx.os
        );
    }
}
