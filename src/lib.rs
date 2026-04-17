//! ELISA: Engine for Long-term Intelligence and Semantic Access
//!
//! A high-performance semantic memory library using LanceDB for vector storage
//! and Ollama embeddings, with MiniMax LLM inference.

mod agent;
mod error;
pub mod memory;
mod models;
mod profile;
mod shell;

pub use agent::{MinimaxClient, build_system_prompt};
pub use error::{Error, Result};
pub use memory::{PyMemoryEntry, SessionRecord, clear, initialize, retrieve, save};
pub use profile::{Profile, format_for_prompt, load_profile};
pub use shell::{
    CommandResult, SystemContext, execute_shell_command, get_context, read_file_at_path,
    write_file_at_path,
};

use pyo3::prelude::*;

#[pymodule]
fn elisa_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // Memory module
    m.add_class::<PyMemoryEntry>()?;
    m.add_function(wrap_pyfunction!(initialize, m)?)?;
    m.add_function(wrap_pyfunction!(retrieve, m)?)?;
    m.add_function(wrap_pyfunction!(save, m)?)?;
    m.add_function(wrap_pyfunction!(clear, m)?)?;

    // Profile module
    m.add_class::<Profile>()?;
    m.add_function(wrap_pyfunction!(load_profile, m)?)?;

    // Agent module
    m.add_class::<MinimaxClient>()?;

    // Shell module
    m.add_class::<CommandResult>()?;
    m.add_class::<SystemContext>()?;
    m.add_function(wrap_pyfunction!(execute_shell_command, m)?)?;
    m.add_function(wrap_pyfunction!(read_file_at_path, m)?)?;
    m.add_function(wrap_pyfunction!(write_file_at_path, m)?)?;
    m.add_function(wrap_pyfunction!(get_context, m)?)?;

    Ok(())
}

#[cfg(test)]
mod tests {

    #[test]
    fn test_module_imports() {
        // Basic sanity check
        let _ = crate::Error::InvalidConfig("test".to_string());
    }
}
