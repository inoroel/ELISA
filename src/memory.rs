//! Semantic memory storage using LanceDB and Ollama embeddings.
//!
//! This module provides persistent semantic memory for the Hermes Agent,
//! using LanceDB as an embedded vector database and Ollama for embeddings.
//!
//! # Architecture
//!
//! - **Storage**: LanceDB embedded at `~/.elisa/memory.lance`
//! - **Embeddings**: Ollama `nomic-embed-text-v2-moe` at `localhost:11434`
//! - **Dimensions**: 768 (Matryoshka truncation supported)
//!
//! # Graceful Degradation
//!
//! - Ollama offline: Falls back to basic retrieval
//! - LanceDB empty: Returns empty vector
//! - Never aborts sessions due to infrastructure issues

use crate::error::{Error, Result};
use arrow_array::cast::AsArray;
use arrow_array::types::Int64Type;
use arrow_array::{Array, FixedSizeListArray, Float32Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use chrono::Utc;
use lancedb::arrow::RecordBatchStream;
use lancedb::connect;
use lancedb::query::{ExecutableQuery, QueryBase, Select};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use std::pin::Pin;
use std::sync::Arc;
use tokio::runtime::Runtime;
use tokio_stream::StreamExt;
use tracing::{debug, info, warn};
use uuid::Uuid;

/// Default Ollama base URL
const OLLAMA_BASE_URL: &str = "http://localhost:11434";
/// Default embedding model
const EMBEDDING_MODEL: &str = "nomic-embed-text-v2-moe";
/// Vector dimension (768 for nomic-embed-text-v2-moe)
const VECTOR_DIMENSION: usize = 768;
/// LanceDB database name
const DB_NAME: &str = "memory";
/// Default memory directory
const DEFAULT_MEMORY_DIR: &str = "~/.elisa";

/// Memory entry returned from retrieve operations.
#[pyclass]
#[pyo3(get_all)]
pub struct PyMemoryEntry {
    /// Unique identifier (UUID v4).
    pub id: String,
    /// The stored content/summary.
    pub content: String,
    /// The original query that was saved.
    pub query: String,
    /// Unix timestamp when entry was created.
    pub created_at: i64,
    /// Similarity score (0-1, higher is better).
    pub score: f32,
}

/// Session record for building prompt context.
pub struct SessionRecord {
    /// Unique identifier.
    pub id: String,
    /// Content/summary text.
    pub content: String,
    /// Original query.
    pub query: String,
    /// Creation timestamp.
    pub created_at: i64,
}

impl SessionRecord {
    /// Formats the session record for inclusion in a prompt.
    ///
    /// Returns a formatted string like:
    /// ```text
    /// [Memory: id=uuid, query="original query"]
    /// Content: the stored summary
    /// ```
    pub fn format_for_prompt(&self) -> String {
        format!(
            "[Memory: id={}, query=\"{}\"]\nContent: {}",
            self.id, self.query, self.content
        )
    }
}

/// Shared store for LanceDB operations.
pub struct Store {
    /// LanceDB connection URI.
    db_uri: String,
    /// LanceDB table name.
    table_name: String,
    /// Number of writes since last optimization.
    write_count: usize,
    /// Base URL for Ollama API.
    ollama_base_url: String,
    /// HTTP client for Ollama requests.
    client: reqwest::Client,
}

impl Store {
    /// Opens or creates the LanceDB memory store at `~/.elisa/memory.lance`.
    ///
    /// # Errors
    ///
    /// Returns `Error::DatabaseError` if the database cannot be opened or created.
    pub async fn open() -> Result<Self> {
        let memory_dir = Self::memory_dir()?;
        Self::open_at(&memory_dir).await
    }

    /// Opens or creates the LanceDB memory store at a specific directory.
    pub async fn open_at(memory_dir: &std::path::Path) -> Result<Self> {
        let db_path = memory_dir.join("memory.lance");

        info!("Opening memory store at {:?}", db_path);

        // Ensure parent directory exists
        if let Some(parent) = db_path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| Error::IOError(format!("Failed to create directory: {}", e)))?;
        }

        let db_uri = format!("file://{}", db_path.display());

        // Connect to LanceDB
        let conn = connect(&db_uri)
            .execute()
            .await
            .map_err(|e| Error::DatabaseError(format!("Failed to connect to LanceDB: {}", e)))?;

        // Check if table exists, if not create it
        let table_names = conn
            .table_names()
            .execute()
            .await
            .map_err(|e| Error::DatabaseError(format!("Failed to list tables: {}", e)))?;

        if !table_names.contains(&DB_NAME.to_string()) {
            // Create table with empty data by providing the explicit schema.
            // Using create_empty_table as supported by lancedb v0.27.
            conn.create_empty_table(DB_NAME, std::sync::Arc::new(sessions_schema()))
                .execute()
                .await
                .map_err(|e| Error::DatabaseError(format!("Failed to create table: {}", e)))?;
        } else {
            debug!("Opened existing memory table");
        }

        let ollama_base_url =
            std::env::var("OLLAMA_BASE_URL").unwrap_or_else(|_| OLLAMA_BASE_URL.to_string());

        Ok(Self {
            db_uri,
            table_name: DB_NAME.to_string(),
            write_count: 0,
            ollama_base_url,
            client: reqwest::Client::new(),
        })
    }

    /// Returns the memory directory path.
    fn memory_dir() -> Result<std::path::PathBuf> {
        let dir =
            std::env::var("ELISA_MEMORY_DIR").unwrap_or_else(|_| DEFAULT_MEMORY_DIR.to_string());
        // Expand tilde manually
        let expanded = if dir.starts_with("~/") {
            if let Some(home) = dirs::home_dir() {
                dir.replace("~", home.to_string_lossy().as_ref())
            } else {
                dir
            }
        } else {
            dir
        };

        Ok(std::path::PathBuf::from(expanded))
    }

    /// Internal helper to get the table.
    async fn get_table(&self) -> Result<lancedb::Table> {
        let conn = connect(&self.db_uri)
            .execute()
            .await
            .map_err(|e| Error::DatabaseError(format!("Failed to connect: {}", e)))?;

        conn.open_table(&self.table_name)
            .execute()
            .await
            .map_err(|e| Error::DatabaseError(format!("Failed to open table: {}", e)))
    }

    /// Saves a query and content to the memory store.
    ///
    /// Embeds the content via Ollama, then writes to LanceDB.
    /// Optimizes the table every 20 writes.
    ///
    /// # Arguments
    ///
    /// * `query` - The original query string
    /// * `content` - The content/summary to store
    ///
    /// # Returns
    ///
    /// The UUID of the created entry.
    pub async fn save_session(&mut self, query: &str, content: &str) -> Result<String> {
        let id = Uuid::new_v4().to_string();
        let created_at = Utc::now().timestamp();

        debug!(
            "Embedding content of length {} for session {}",
            content.len(),
            id
        );

        // Embed content via Ollama using async reqwest
        let embedding = self.embed_async(content).await?;

        // Ensure dimension is exactly 768
        if embedding.len() != VECTOR_DIMENSION {
            return Err(Error::ValidationError(format!(
                "Embedding dimension {} does not match expected {}",
                embedding.len(),
                VECTOR_DIMENSION
            )));
        }

        // Build record batch
        let batch = build_record_batch(&id, content, query, created_at, &embedding)?;

        // Add to table - wrap RecordBatch as Result and use RecordBatchIterator
        let table = self.get_table().await?;
        let schema = batch.schema();
        let batches: Vec<std::result::Result<RecordBatch, arrow_schema::ArrowError>> =
            vec![Ok(batch)];
        let reader = arrow_array::RecordBatchIterator::new(batches.into_iter(), schema);
        let boxed_reader: Box<dyn arrow_array::RecordBatchReader + Send> = Box::new(reader);
        table
            .add(boxed_reader)
            .execute()
            .await
            .map_err(|e| Error::DatabaseError(format!("Failed to add record: {}", e)))?;

        self.write_count += 1;
        debug!("Write count: {}", self.write_count);

        // Optimize every 20 writes
        if self.write_count >= 20 {
            info!("Optimizing table after {} writes", self.write_count);
            use lancedb::table::OptimizeAction;
            table
                .optimize(OptimizeAction::default())
                .await
                .map_err(|e| Error::DatabaseError(format!("Failed to optimize: {}", e)))?;
            self.write_count = 0;
        }

        info!("Saved session {} with id {}", query, id);
        Ok(id)
    }

    /// Async embedding helper using reqwest.
    async fn embed_async(&self, text: &str) -> Result<Vec<f32>> {
        #[derive(serde::Serialize)]
        struct EmbedRequest<'a> {
            model: &'a str,
            input: &'a str,
        }

        #[derive(serde::Deserialize)]
        struct EmbedResponse {
            embeddings: Vec<Vec<f32>>,
        }
        let url = format!("{}/api/embed", self.ollama_base_url);

        let response = self
            .client
            .post(&url)
            .json(&EmbedRequest {
                model: EMBEDDING_MODEL,
                input: text,
            })
            .send()
            .await
            .map_err(|e| Error::APIError(format!("Failed to send embedding request: {}", e)))?;

        if !response.status().is_success() {
            let status = response.status();
            let body = response.text().await.unwrap_or_default();
            return Err(Error::APIError(format!(
                "Ollama API error ({}): {}",
                status, body
            )));
        }

        let resp: EmbedResponse = response
            .json()
            .await
            .map_err(|e| Error::APIError(format!("Failed to parse embedding response: {}", e)))?;

        resp.embeddings
            .into_iter()
            .next()
            .ok_or_else(|| Error::APIError("No embedding returned".to_string()))
    }

    /// Retrieves relevant memory entries for a query.
    ///
    /// First attempts to embed the query via Ollama and perform cosine similarity search.
    /// If Ollama is offline, falls back to basic retrieval.
    ///
    /// # Arguments
    ///
    /// * `query` - The query string to search for
    /// * `top_k` - Maximum number of results to return
    ///
    /// # Returns
    ///
    /// A vector of `PyMemoryEntry` sorted by relevance score.
    pub async fn retrieve(&self, query: &str, top_k: usize) -> Result<Vec<PyMemoryEntry>> {
        debug!("Retrieving for query: {} (top_k={})", query, top_k);

        let table = match self.get_table().await {
            Ok(t) => t,
            Err(e) => {
                warn!("Failed to get table: {}, returning empty results", e);
                return Ok(vec![]);
            }
        };

        // Try embedding first
        let embedding = match self.embed_async(query).await {
            Ok(v) => v,
            Err(e) => {
                warn!(
                    "Ollama embed failed ({}), falling back to basic retrieval",
                    e
                );
                return self.basic_search(&table, top_k).await;
            }
        };

        // Ensure dimension is exactly 768
        if embedding.len() != VECTOR_DIMENSION {
            return Err(Error::ValidationError(format!(
                "Query embedding dimension {} does not match expected {}",
                embedding.len(),
                VECTOR_DIMENSION
            )));
        }

        // Perform vector search
        self.vector_search(&table, &embedding, top_k).await
    }

    /// Vector similarity search using nearest neighbor.
    async fn vector_search(
        &self,
        table: &lancedb::Table,
        query_vector: &[f32],
        top_k: usize,
    ) -> Result<Vec<PyMemoryEntry>> {
        let results = table
            .query()
            .nearest_to(query_vector)
            .map_err(|e| Error::DatabaseError(format!("Query failed: {}", e)))?
            .limit(top_k)
            .execute()
            .await
            .map_err(|e| Error::DatabaseError(format!("Execute failed: {}", e)))?;

        self.process_query_results(results).await
    }

    /// Basic search when Ollama is offline (no vector search).
    async fn basic_search(
        &self,
        table: &lancedb::Table,
        top_k: usize,
    ) -> Result<Vec<PyMemoryEntry>> {
        debug!("Performing basic search (Ollama offline)");

        let results = table
            .query()
            .limit(top_k)
            .execute()
            .await
            .map_err(|e| Error::DatabaseError(format!("Execute failed: {}", e)))?;

        self.process_query_results(results).await
    }

    /// Process query results into PyMemoryEntry vector.
    async fn process_query_results(
        &self,
        mut stream: Pin<Box<dyn RecordBatchStream>>,
    ) -> Result<Vec<PyMemoryEntry>> {
        let mut entries = Vec::new();

        while let Some(batch_result) = stream.next().await {
            let batch = batch_result
                .map_err(|e| Error::DatabaseError(format!("Failed to iterate results: {}", e)))?;

            // Get columns by index (schema order: id, content, query, created_at)
            let schema = batch.schema();
            let columns = batch.columns();

            let batch_rows = batch.num_rows();

            // Find column indices using column_with_name
            let (id_idx, _) = schema
                .as_ref()
                .column_with_name("id")
                .ok_or_else(|| Error::DatabaseError("Missing id column".to_string()))?;
            let (content_idx, _) = schema
                .as_ref()
                .column_with_name("content")
                .ok_or_else(|| Error::DatabaseError("Missing content column".to_string()))?;
            let (query_idx, _) = schema
                .as_ref()
                .column_with_name("query")
                .ok_or_else(|| Error::DatabaseError("Missing query column".to_string()))?;
            let (created_idx, _) = schema
                .as_ref()
                .column_with_name("created_at")
                .ok_or_else(|| Error::DatabaseError("Missing created_at column".to_string()))?;

            let id_arr = columns[id_idx].as_string_opt::<i32>().ok_or_else(|| {
                Error::DatabaseError("id column is not a string array".to_string())
            })?;
            let content_arr = columns[content_idx].as_string_opt::<i32>().ok_or_else(|| {
                Error::DatabaseError("content column is not a string array".to_string())
            })?;
            let query_arr = columns[query_idx].as_string_opt::<i32>().ok_or_else(|| {
                Error::DatabaseError("query column is not a string array".to_string())
            })?;
            let created_arr = columns[created_idx]
                .as_primitive_opt::<Int64Type>()
                .ok_or_else(|| {
                    Error::DatabaseError("created_at column is not an Int64 array".to_string())
                })?;

            for i in 0..batch_rows {
                entries.push(PyMemoryEntry {
                    id: id_arr.value(i).to_string(),
                    content: content_arr.value(i).to_string(),
                    query: query_arr.value(i).to_string(),
                    created_at: created_arr.value(i),
                    score: 0.0, // LanceDB nearest_to doesn't return scores in this API
                });
            }
        }

        Ok(entries)
    }

    /// Clears all entries from the memory store.
    pub async fn clear(&self) -> Result<()> {
        info!("Clearing all memory entries");

        let table = self.get_table().await?;

        // Query all ids and delete them
        let results = table
            .query()
            .select(Select::Columns(vec!["id".to_string()]))
            .limit(100000)
            .execute()
            .await
            .map_err(|e| Error::DatabaseError(format!("Query failed: {}", e)))?;

        let mut ids_to_delete = Vec::new();

        let mut stream: Pin<Box<dyn RecordBatchStream>> = results;
        while let Some(batch_result) = stream.next().await {
            let batch = batch_result
                .map_err(|e| Error::DatabaseError(format!("Failed to iterate results: {}", e)))?;

            let schema = batch.schema();
            let columns = batch.columns();

            if let Some((id_idx, _)) = schema.as_ref().column_with_name("id") {
                let id_arr = columns[id_idx].as_string_opt::<i32>().ok_or_else(|| {
                    Error::DatabaseError("id column is not a string array".to_string())
                })?;
                for i in 0..batch.num_rows() {
                    ids_to_delete.push(id_arr.value(i).to_string());
                }
            }
        }

        if !ids_to_delete.is_empty() {
            // Build delete expression
            let delete_expr = ids_to_delete
                .iter()
                .map(|id| format!("id = '{}'", id))
                .collect::<Vec<_>>()
                .join(" OR ");

            table
                .delete(&delete_expr)
                .await
                .map_err(|e| Error::DatabaseError(format!("Delete failed: {}", e)))?;
        }

        info!("Cleared {} entries", ids_to_delete.len());
        Ok(())
    }
}

/// Returns the Arrow schema for the sessions table.
///
/// Schema:
/// - `id`: Utf8 (UUID v4)
/// - `content`: Utf8 (the text/summary)
/// - `query`: Utf8 (the original query)
/// - `created_at`: Int64 (Unix timestamp)
/// - `vector`: FixedSizeList<Float32, 768>
pub fn sessions_schema() -> Schema {
    let fields = vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("content", DataType::Utf8, false),
        Field::new("query", DataType::Utf8, false),
        Field::new("created_at", DataType::Int64, false),
        Field::new(
            "vector",
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::Float32, true)),
                VECTOR_DIMENSION as i32,
            ),
            false,
        ),
    ];

    Schema::new(fields)
}

/// Embeds text using Ollama's embedding API.
///
/// # Arguments
///
/// * `client` - HTTP client
/// * `base_url` - Ollama base URL
/// * `text` - Text to embed
///
/// # Returns
///
/// A vector of f32 values representing the embedding.
///
/// # Errors
///
/// Returns `Error::APIError` if the request fails or Ollama is offline.
#[allow(dead_code)]
pub async fn embed(client: &reqwest::Client, base_url: &str, text: &str) -> Result<Vec<f32>> {
    #[derive(serde::Serialize)]
    struct EmbedRequest<'a> {
        model: &'a str,
        input: &'a str,
    }

    #[derive(serde::Deserialize)]
    struct EmbedResponse {
        embeddings: Vec<Vec<f32>>,
    }

    let url = format!("{}/api/embed", base_url);

    let response = client
        .post(&url)
        .json(&EmbedRequest {
            model: EMBEDDING_MODEL,
            input: text,
        })
        .send()
        .await
        .map_err(|e| Error::APIError(format!("Failed to send embedding request: {}", e)))?;

    if !response.status().is_success() {
        let status = response.status();
        let body = response.text().await.unwrap_or_default();
        return Err(Error::APIError(format!(
            "Ollama API error ({}): {}",
            status, body
        )));
    }

    let resp: EmbedResponse = response
        .json()
        .await
        .map_err(|e| Error::APIError(format!("Failed to parse embedding response: {}", e)))?;

    resp.embeddings
        .into_iter()
        .next()
        .ok_or_else(|| Error::APIError("No embedding returned".to_string()))
}

/// Builds a RecordBatch for insertion into LanceDB.
///
/// # Arguments
///
/// * `id` - UUID string
/// * `content` - Content text
/// * `query` - Query text
/// * `created_at` - Unix timestamp
/// * `vector` - 768-dimensional embedding vector
///
/// # Returns
///
/// A `RecordBatch` ready for LanceDB insertion.
///
/// # Errors
///
/// Returns `Error::ValidationError` if vector dimension is not 768.
pub fn build_record_batch(
    id: &str,
    content: &str,
    query: &str,
    created_at: i64,
    vector: &[f32],
) -> Result<RecordBatch> {
    if vector.len() != VECTOR_DIMENSION {
        return Err(Error::ValidationError(format!(
            "Vector dimension {} does not match expected {}",
            vector.len(),
            VECTOR_DIMENSION
        )));
    }

    // Build FixedSizeListArray for vector
    let values = Float32Array::from(vector.to_vec());
    let vector_array = FixedSizeListArray::try_new(
        Arc::new(Field::new("item", DataType::Float32, true)),
        VECTOR_DIMENSION as i32,
        Arc::new(values),
        None,
    )
    .map_err(|e| Error::SerializationError(format!("Failed to create vector array: {}", e)))?;

    // Build columns
    let id_array = StringArray::from(vec![id]);
    let content_array = StringArray::from(vec![content]);
    let query_array = StringArray::from(vec![query]);
    let created_array = arrow_array::Int64Array::from(vec![created_at]);

    // Build schema
    let schema = sessions_schema();

    // Build record batch with proper Arc-wrapped arrays
    RecordBatch::try_new(
        Arc::new(schema),
        vec![
            Arc::new(id_array) as Arc<dyn Array>,
            Arc::new(content_array) as Arc<dyn Array>,
            Arc::new(query_array) as Arc<dyn Array>,
            Arc::new(created_array) as Arc<dyn Array>,
            Arc::new(vector_array) as Arc<dyn Array>,
        ],
    )
    .map_err(|e| Error::SerializationError(format!("Failed to build record batch: {}", e)))
}

// ============================================================================
// PyO3 Interface
// ============================================================================

/// Global store instance for Python access.
static STORE: std::sync::OnceLock<tokio::sync::RwLock<Store>> = std::sync::OnceLock::new();

/// Initializes the memory store.
///
/// This must be called before any other memory operations.
#[pyfunction]
pub fn initialize() -> PyResult<()> {
    let rt = Runtime::new()
        .map_err(|e| PyRuntimeError::new_err(format!("Failed to create runtime: {}", e)))?;

    let result = rt.block_on(async {
        let store = Store::open()
            .await
            .map_err(|e| Error::DatabaseError(format!("Failed to open store: {}", e)))?;

        let _ = STORE.set(store.into());
        Ok::<(), Error>(())
    });

    result.map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

/// Retrieves memory entries for a query.
///
/// # Arguments
///
/// * `query` - The query string to search for
/// * `top_k` - Maximum number of results (default: 5)
///
/// # Returns
///
/// A list of `MemoryEntry` objects sorted by relevance.
#[pyfunction]
pub fn retrieve(query: &str, top_k: Option<usize>) -> PyResult<Vec<PyMemoryEntry>> {
    let top_k = top_k.unwrap_or(5);

    let rt = Runtime::new()
        .map_err(|e| PyRuntimeError::new_err(format!("Failed to create runtime: {}", e)))?;

    let result = rt.block_on(async {
        let store = STORE.get().ok_or_else(|| {
            Error::DatabaseError("Store not initialized. Call initialize() first.".to_string())
        })?;

        let store = store.read().await;

        store.retrieve(query, top_k).await
    });

    result.map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

/// Saves a query and content to memory.
///
/// # Arguments
///
/// * `query` - The original query string
/// * `content` - The content/summary to store
///
/// # Returns
///
/// The UUID of the created entry.
#[pyfunction]
pub fn save(query: &str, content: &str) -> PyResult<String> {
    let rt = Runtime::new()
        .map_err(|e| PyRuntimeError::new_err(format!("Failed to create runtime: {}", e)))?;

    let result = rt.block_on(async {
        let store = STORE.get().ok_or_else(|| {
            Error::DatabaseError("Store not initialized. Call initialize() first.".to_string())
        })?;

        let mut store = store.write().await;

        store.save_session(query, content).await
    });

    result.map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

/// Clears all entries from the memory store.
#[pyfunction]
pub fn clear() -> PyResult<()> {
    let rt = Runtime::new()
        .map_err(|e| PyRuntimeError::new_err(format!("Failed to create runtime: {}", e)))?;

    let result = rt.block_on(async {
        let store = STORE.get().ok_or_else(|| {
            Error::DatabaseError("Store not initialized. Call initialize() first.".to_string())
        })?;

        let store = store.read().await;

        store.clear().await
    });

    result.map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_session_record_format_for_prompt() {
        let record = SessionRecord {
            id: "test-uuid-1234".to_string(),
            content: "This is a test summary".to_string(),
            query: "What is testing?".to_string(),
            created_at: 1712659200,
        };

        let formatted = record.format_for_prompt();
        assert!(formatted.contains("test-uuid-1234"));
        assert!(formatted.contains("What is testing?"));
        assert!(formatted.contains("This is a test summary"));
    }

    #[test]
    fn test_sessions_schema() {
        let schema = sessions_schema();
        let fields = schema.fields();

        assert_eq!(fields.len(), 5);
        assert_eq!(fields[0].name(), "id");
        assert_eq!(fields[1].name(), "content");
        assert_eq!(fields[2].name(), "query");
        assert_eq!(fields[3].name(), "created_at");
        assert_eq!(fields[4].name(), "vector");

        // Check vector field is FixedSizeList<Float32, 768>
        if let DataType::FixedSizeList(child, size) = fields[4].data_type() {
            assert_eq!(size, &768);
            assert_eq!(child.data_type(), &DataType::Float32);
        } else {
            panic!("Expected FixedSizeList for vector field");
        }
    }

    #[test]
    fn test_build_record_batch() {
        let vector = vec![0.1f32; 768];
        let result =
            build_record_batch("test-id", "Test content", "Test query", 1712659200, &vector);

        assert!(result.is_ok());
        let batch = result.unwrap();
        assert_eq!(batch.num_rows(), 1);
        assert_eq!(batch.num_columns(), 5);
    }

    #[test]
    fn test_build_record_batch_wrong_dimension() {
        let vector = vec![0.1f32; 512]; // Wrong dimension
        let result =
            build_record_batch("test-id", "Test content", "Test query", 1712659200, &vector);

        assert!(result.is_err());
    }

    #[test]
    fn test_memory_entry_pyclass() {
        let entry = PyMemoryEntry {
            id: "test-id".to_string(),
            content: "Test content".to_string(),
            query: "Test query".to_string(),
            created_at: 1712659200,
            score: 0.95,
        };

        assert_eq!(entry.id, "test-id");
        assert_eq!(entry.score, 0.95);
    }
}
