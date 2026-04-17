//! Integration tests for ELISA's memory subsystem.
//!
//! These tests require:
//! - Ollama running on localhost:11434
//! - The `nomic-embed-text-v2-moe` model pulled
//!
//! Run with: `cargo test -- --ignored`

use elisa_rs::memory::Store;

/// Verify Ollama is reachable.
#[tokio::test]
#[ignore = "requires Ollama running"]
async fn test_ollama_health() {
    let client = reqwest::Client::new();
    let resp = client
        .get("http://localhost:11434/api/tags")
        .send()
        .await
        .expect("Ollama should be reachable at localhost:11434");

    assert!(resp.status().is_success(), "Ollama returned non-200 status");
}

/// Verify that Ollama generates embeddings with the correct dimension (768).
#[tokio::test]
#[ignore = "requires Ollama running"]
async fn test_ollama_embedding_dimension() {
    let client = reqwest::Client::new();

    #[derive(serde::Serialize)]
    struct EmbedReq<'a> {
        model: &'a str,
        input: &'a str,
    }

    #[derive(serde::Deserialize)]
    struct EmbedResp {
        embeddings: Vec<Vec<f32>>,
    }

    let resp = client
        .post("http://localhost:11434/api/embed")
        .json(&EmbedReq {
            model: "nomic-embed-text-v2-moe",
            input: "test embedding dimension",
        })
        .send()
        .await
        .expect("Embedding request should succeed");

    assert!(resp.status().is_success());

    let body: EmbedResp = resp.json().await.expect("Should parse embedding response");
    assert_eq!(body.embeddings.len(), 1, "Should return exactly 1 embedding");
    assert_eq!(
        body.embeddings[0].len(),
        768,
        "Embedding dimension should be 768"
    );
}

/// Verify that Store::open() creates the LanceDB in a temp directory.
#[tokio::test]
#[ignore = "requires Ollama running"]
async fn test_lancedb_store_open() {
    let tmp = tempfile::tempdir().expect("Failed to create temp dir");
    let _store = Store::open_at(tmp.path())
        .await
        .expect("Store::open_at should succeed");


}

/// Save a session and retrieve it via semantic search.
#[tokio::test]
#[ignore = "requires Ollama running"]
async fn test_lancedb_save_and_retrieve() {
    let tmp = tempfile::tempdir().expect("Failed to create temp dir");
    let mut store = Store::open_at(tmp.path())
        .await
        .expect("Store::open should succeed");

    // Save a memory entry
    let entry_id = store
        .save_session("capital do Brasil", "A capital do Brasil é Brasília.")
        .await
        .expect("save_session should succeed");

    assert!(!entry_id.is_empty(), "entry_id should not be empty");

    // Retrieve with a semantically related query
    let results = store
        .retrieve("qual a capital brasileira?", 5)
        .await
        .expect("retrieve should succeed");

    assert!(!results.is_empty(), "Should find at least one result");
    assert!(
        results[0].content.contains("Brasília"),
        "Top result should contain 'Brasília', got: {}",
        results[0].content
    );
}

/// Save multiple entries and retrieve them ordered by relevance.
#[tokio::test]
#[ignore = "requires Ollama running"]
async fn test_lancedb_multiple_entries_relevance() {
    let tmp = tempfile::tempdir().expect("Failed to create temp dir");
    let mut store = Store::open_at(tmp.path())
        .await
        .expect("Store::open should succeed");

    // Save diverse topics
    store
        .save_session("receita de bolo", "Para fazer bolo de chocolate, use 3 ovos, 2 xícaras de farinha e 1 xícara de chocolate em pó.")
        .await
        .expect("save 1");

    store
        .save_session("linguagem Rust", "Rust é uma linguagem de programação focada em segurança de memória e performance.")
        .await
        .expect("save 2");

    store
        .save_session("clima hoje", "A temperatura em São Paulo hoje é de 25 graus com chance de chuva à tarde.")
        .await
        .expect("save 3");

    // Query about programming
    let results = store
        .retrieve("linguagem de programação segura", 3)
        .await
        .expect("retrieve should succeed");

    assert!(!results.is_empty(), "Should find results");
    assert!(
        results[0].content.contains("Rust"),
        "Top result about programming should mention Rust, got: {}",
        results[0].content
    );
}

/// Save and then clear all entries.
#[tokio::test]
#[ignore = "requires Ollama running"]
async fn test_lancedb_clear() {
    let tmp = tempfile::tempdir().expect("Failed to create temp dir");
    let mut store = Store::open_at(tmp.path())
        .await
        .expect("Store::open should succeed");

    // Save a memory entry
    store
        .save_session("teste clear", "Este registro será apagado.")
        .await
        .expect("save_session should succeed");

    // Verify it exists
    let results = store
        .retrieve("teste clear", 5)
        .await
        .expect("retrieve should succeed");
    assert!(!results.is_empty(), "Should find the entry before clear");

    // Clear everything
    store.clear().await.expect("clear should succeed");

    // Verify it's gone
    let results_after = store
        .retrieve("teste clear", 5)
        .await
        .expect("retrieve after clear should succeed");
    assert!(
        results_after.is_empty(),
        "Should find no results after clear, found {}",
        results_after.len()
    );
}

/// Full RAG cycle: save → embed → retrieve → validate content integrity.
#[tokio::test]
#[ignore = "requires Ollama running"]
async fn test_full_rag_cycle() {
    let tmp = tempfile::tempdir().expect("Failed to create temp dir");
    let mut store = Store::open_at(tmp.path())
        .await
        .expect("Store::open should succeed");

    let test_content = "ELISA é uma infraestrutura de IA pessoal escrita em Rust. \
                         Usa LanceDB para armazenamento vetorial e Ollama para embeddings locais.";

    let entry_id = store
        .save_session("sobre a ELISA", test_content)
        .await
        .expect("save_session should succeed");

    assert!(!entry_id.is_empty());

    // Retrieve using a paraphrased query
    let results = store
        .retrieve("o que é a ELISA e como funciona?", 5)
        .await
        .expect("retrieve should succeed");

    assert!(!results.is_empty(), "Should find the entry");

    let top = &results[0];
    assert!(
        top.content.contains("Rust"),
        "Content should be preserved exactly"
    );
    assert!(
        top.content.contains("LanceDB"),
        "Content should contain LanceDB"
    );
    assert!(!top.id.is_empty(), "Entry should have a UUID");
    assert!(top.created_at > 0, "Should have a timestamp");
}
