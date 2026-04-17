*English · [Português](README.pt-BR.md)*

# ELISA — Engine for Long-term Intelligence and Semantic Access

ELISA is the **long-term semantic memory layer** that transforms [Hermes Agent](https://github.com/nousresearch/hermes-agent) from a stateless executor into a persistent personal AI infrastructure. Built natively in **Rust** for maximum performance, it acts as a native Python extension via **PyO3**, providing deep real-time context to agentic loops.

With local embedded RAG ([LanceDB](https://lancedb.github.io/lancedb/) + [Ollama](https://ollama.com) embeddings), ELISA semantically retrieves sessions from weeks and months ago, injecting relevant historical conclusions into the current session — no remote intermediaries, zero IPC overhead.

---

## 🧠 Architecture (PyO3 Memory Plugin)

ELISA operates as a **native memory plugin** for Hermes Agent v0.8.0, loaded directly by the agent's Python runtime.

```text
Hermes Agent (Python 3.11)
  └── plugins/memory/elisa/
        ├── __init__.py  → ElisaProvider (MemoryProvider ABC)
        └── elisa_rs.so  → Compiled Rust extension (PyO3 / abi3)
              ├── initialize()   → Opens LanceDB at ~/.elisa/memory.lance
              ├── retrieve(q, k) → Ollama embed → cosine search → top-k
              └── save(q, c)     → Ollama embed → LanceDB write
```

### Hermes v0.8.0 Lifecycle

| MemoryProvider Hook | What ELISA Does |
| :--- | :--- |
| `initialize(session_id)` | Opens the LanceDB store |
| `system_prompt_block()` | Injects memory status into the system prompt |
| `prefetch(query)` | Embeds via Ollama → cosine similarity search → returns top-5 |
| `sync_turn(user, assistant)` | Saves the turn with embedding to LanceDB (filters trivial turns) |
| `on_session_end(messages)` | Shutdown logging (extensible for summarization) |
| `shutdown()` | Closes connections |

### Key Features

- **Direct FFI**: Python → Rust with no subprocesses. `.so` loaded once via `import`.
- **Local RAG**: `nomic-embed-text-v2-moe` embeddings (768 dims, MoE) via Ollama localhost.
- **Embedded Vector DB**: LanceDB — zero daemon, data stored at `~/.elisa/memory.lance`.
- **Graceful Degradation**: Ollama offline → basic retrieval. Empty LanceDB → session without memory. Never aborts.

---

## 🏗 Project Structure

```text
elisa/
├── src/
│   ├── lib.rs            # PyO3 entrypoint — registers functions and classes
│   ├── memory.rs         # RAG pipeline: LanceDB store + Ollama embeddings + retrieve/save
│   ├── agent.rs          # MiniMax API client + system prompt construction
│   ├── shell.rs          # Shell command execution and file I/O
│   ├── profile.rs        # .elisa_profile.md loader and validator
│   ├── error.rs          # Centralized error types (thiserror)
│   └── models.rs         # Data models (Document, SearchResult, VectorRecord)
├── python/
│   ├── elisa_rs/         # Native lib compiled via maturin (elisa_rs.abi3.so)
│   └── elisa_provider.py # MemoryProvider for Hermes Agent v0.8.0
├── tests/
│   └── integration_test.rs
├── Cargo.toml
├── Cargo.lock
└── pyproject.toml
```

### Rust Modules Exposed to Python (`lib.rs`)

| Module | Exposed Classes / Functions |
| :--- | :--- |
| **memory** | `PyMemoryEntry`, `initialize()`, `retrieve()`, `save()`, `clear()` |
| **profile** | `Profile`, `load_profile()`, `format_for_prompt()` |
| **agent** | `MinimaxClient` (`.complete()`) |
| **shell** | `CommandResult`, `SystemContext`, `execute_shell_command()`, `read_file_at_path()`, `write_file_at_path()`, `get_context()` |

---

## 🔒 Memory Layer Separation

| Layer | Managed By | Persistence |
| :--- | :--- | :--- |
| **`.elisa_profile.md`** | User (manual edit) | Immutable identity — read-only for agents |
| **LanceDB** (`~/.elisa/memory.lance`) | **ELISA** (`memory.rs`) | Long-term semantic archive across sessions |
| **`MEMORY.md`** | Hermes Agent | Working memory for the active project |
| **`USER.md`** | Hermes Agent | Incremental user preferences |

**Constraint**: ELISA never reads/writes `MEMORY.md` or `USER.md`. Hermes never touches `.elisa_profile.md`.

---

## 💻 Prerequisites

- **Rust 1.85+** (Edition 2024)
- **Python 3.9+**
- **Hermes Agent v0.8.0+** — minimum version with `MemoryProvider` ABC and session hooks
- **Maturin v1.7+** — Rust → Python build toolchain
- **Ollama** with the embedding model:
  ```bash
  ollama serve &
  ollama pull nomic-embed-text-v2-moe
  ```

---

## 🛠 Installation

```bash
# 1. Create/activate venv and ensure pip is available
python3 -m venv .venv
source .venv/bin/activate
python3 -m ensurepip --upgrade

# 2. Install the build toolchain
python3 -m pip install maturin

# 3. Compile the native extension in release mode
maturin develop --release

# 4. Install the plugin into Hermes Agent
mkdir -p ~/.hermes/hermes-agent/plugins/memory/elisa
ln -sf "$(pwd)/python/elisa_provider.py" \
       ~/.hermes/hermes-agent/plugins/memory/elisa/__init__.py
ln -sf "$(pwd)/python/elisa_rs/elisa_rs.abi3.so" \
       ~/.hermes/hermes-agent/plugins/memory/elisa/elisa_rs.so

# 5. Set the provider in ~/.hermes/config.yaml
#    Under the 'memory:' section, set:
#      provider: 'elisa'
```

### Verification

```bash
hermes memory status
# Expected output:
#   Plugin:    installed ✓
#   Status:    available ✓
```

> **Note:** Symlinks may be lost after a `hermes update`. Re-run step 4 if needed.

---

## ⚙️ Environment Variables

```bash
# == Required (used by agent.rs for MiniMax inference) ==
export MINIMAX_API_KEY="your_key"

# == Optional (with default values) ==
export MINIMAX_BASE_URL="https://api.minimax.io/v1"    # default
export MINIMAX_MODEL="MiniMax-M2.7"                    # default
export OLLAMA_BASE_URL="http://localhost:11434"         # default
export ELISA_MEMORY_DIR="~/.elisa/"                    # default
export ELISA_PROFILE_PATH="~/.elisa_profile.md"        # default
export ELISA_LOG_LEVEL="info"                          # trace|debug|info|warn|error
```

---

## 🧪 Development

```bash
# Unit tests (mockito for HTTP, tempfile for LanceDB)
cargo test

# Lint
cargo clippy -- -D warnings

# Format
cargo fmt

# After any change in src/: rebuild
maturin develop --release
```

> **⚠️** Do not change the `768` vector dimension without reindexing: `rm -rf ~/.elisa/memory.lance` and recreate.

---

## 📊 LanceDB Schema

| Field | Arrow Type | Description |
| :--- | :--- | :--- |
| `id` | `Utf8` | UUID v4 |
| `content` | `Utf8` | Stored content/summary |
| `query` | `Utf8` | Original user query |
| `created_at` | `Int64` | Unix timestamp (seconds) |
| `vector` | `FixedSizeList<Float32>[768]` | nomic-embed-text-v2-moe embedding |

---

## 📝 License

MIT
