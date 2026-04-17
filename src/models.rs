//! Data models for the ELISA library.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// A document to be indexed.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[allow(dead_code)]
pub struct Document {
    /// Unique identifier for the document.
    pub id: String,
    /// Text content of the document.
    pub content: String,
    /// Optional metadata key-value pairs.
    pub metadata: Option<HashMap<String, String>>,
}

#[allow(dead_code)]
impl Document {
    /// Creates a new document.
    pub fn new(id: String, content: String) -> Self {
        Self {
            id,
            content,
            metadata: None,
        }
    }

    /// Creates a document with metadata.
    pub fn with_metadata(id: String, content: String, metadata: HashMap<String, String>) -> Self {
        Self {
            id,
            content,
            metadata: Some(metadata),
        }
    }
}

/// A search result.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[allow(dead_code)]
pub struct SearchResult {
    /// Document ID.
    pub id: String,
    /// Text content.
    pub content: String,
    /// Metadata (if available).
    pub metadata: Option<HashMap<String, String>>,
    /// Similarity score (0-1, higher is better).
    pub score: f32,
    /// Rank (1-based).
    pub rank: usize,
}

#[allow(dead_code)]
impl SearchResult {
    /// Creates a new search result.
    pub fn new(id: String, content: String, score: f32, rank: usize) -> Self {
        Self {
            id,
            content,
            metadata: None,
            score,
            rank,
        }
    }
}

/// Statistics about the indexed data.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[allow(dead_code)]
pub struct IndexStats {
    /// Total number of indexed documents.
    pub total_documents: usize,
    /// Number of vectors.
    pub total_vectors: usize,
    /// Dimension of each vector.
    pub vector_dimension: usize,
    /// Index name.
    pub index_name: String,
    /// Database path.
    pub db_path: String,
}

impl Default for IndexStats {
    fn default() -> Self {
        Self {
            total_documents: 0,
            total_vectors: 0,
            vector_dimension: 768,
            index_name: "elisa_index".to_string(),
            db_path: String::new(),
        }
    }
}

/// Vector record for database storage.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[allow(dead_code)]
pub struct VectorRecord {
    /// Unique ID.
    pub id: String,
    /// Vector embedding.
    pub vector: Vec<f32>,
    /// Text content.
    pub content: String,
    /// Metadata as JSON string.
    pub metadata: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_document_creation() {
        let doc = Document::new("1".to_string(), "Hello world".to_string());
        assert_eq!(doc.id, "1");
        assert_eq!(doc.content, "Hello world");
        assert!(doc.metadata.is_none());
    }

    #[test]
    fn test_document_with_metadata() {
        let mut metadata = HashMap::new();
        metadata.insert("source".to_string(), "test".to_string());
        let doc = Document::with_metadata("1".to_string(), "Hello".to_string(), metadata);
        assert!(doc.metadata.is_some());
        assert_eq!(
            doc.metadata.as_ref().unwrap().get("source"),
            Some(&"test".to_string())
        );
    }

    #[test]
    fn test_search_result() {
        let result = SearchResult::new("1".to_string(), "content".to_string(), 0.95, 1);
        assert_eq!(result.score, 0.95);
        assert_eq!(result.rank, 1);
    }
}
