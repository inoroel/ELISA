*[English](README.md) · Português*

# ELISA — Engine for Long-term Intelligence and Semantic Access

ELISA é a **camada de memória semântica de longo prazo** que transforma o [Hermes Agent](https://github.com/nousresearch/hermes-agent) de um executor *stateless* em uma infraestrutura contínua de IA pessoal com estado persistente. Construída nativamente em **Rust** para máxima performance, atua como extensão nativa Python via **PyO3**, provendo contexto profundo em tempo real para os loops agênticos.

Com RAG local embarcado ([LanceDB](https://lancedb.github.io/lancedb/) + embeddings [Ollama](https://ollama.com)), a ELISA recupera semanticamente sessões de semanas e meses atrás, injetando conclusões históricas relevantes na sessão atual — sem intermediários remotos e zero overhead de IPC.

---

## 🧠 Arquitetura (PyO3 Memory Plugin)

ELISA opera como um **plugin de memória nativo** do Hermes Agent v0.8.0, carregado diretamente pelo runtime Python do agente.

```text
Hermes Agent (Python 3.11)
  └── plugins/memory/elisa/
        ├── __init__.py  → ElisaProvider (MemoryProvider ABC)
        └── elisa_rs.so  → Extensão Rust compilada (PyO3 / abi3)
              ├── initialize()   → Abre LanceDB em ~/.elisa/memory.lance
              ├── retrieve(q, k) → Ollama embed → cosine search → top-k
              └── save(q, c)     → Ollama embed → LanceDB write
```

### Ciclo de Vida no Hermes v0.8.0

| Hook do MemoryProvider | O que a ELISA faz |
| :--- | :--- |
| `initialize(session_id)` | Abre o LanceDB store |
| `system_prompt_block()` | Injeta status da memória no system prompt |
| `prefetch(query)` | Embed via Ollama → busca por similaridade cosseno → retorna top-5 |
| `sync_turn(user, assistant)` | Salva o turno com embedding no LanceDB (filtra turnos triviais) |
| `on_session_end(messages)` | Log de encerramento (extensível para sumarização) |
| `shutdown()` | Fecha conexões |

### Características

- **FFI Direta**: Python → Rust sem subprocessos. `.so` carregado uma vez via `import`.
- **RAG Local**: Embeddings `nomic-embed-text-v2-moe` (768 dims, MoE) via Ollama localhost.
- **Banco Vetorial Embarcado**: LanceDB — zero daemon, dados em `~/.elisa/memory.lance`.
- **Graceful Degradation**: Ollama offline → basic retrieval. LanceDB vazio → sessão sem memória. Nunca aborta.

---

## 🏗 Estrutura do Projeto

```text
elisa/
├── src/
│   ├── lib.rs            # PyO3 entrypoint — registra funções e classes no módulo Python
│   ├── memory.rs         # Pipeline RAG: LanceDB store + Ollama embeddings + retrieve/save
│   ├── agent.rs          # Cliente MiniMax API + construção de system prompt
│   ├── shell.rs          # Execução de comandos shell e I/O de arquivos
│   ├── profile.rs        # Carregamento e validação do .elisa_profile.md
│   ├── error.rs          # Tipos de erro centralizados (thiserror)
│   └── models.rs         # Modelos de dados (Document, SearchResult, VectorRecord)
├── python/
│   ├── elisa_rs/         # Lib nativa compilada via maturin (elisa_rs.abi3.so)
│   └── elisa_provider.py # MemoryProvider para o Hermes Agent v0.8.0
├── tests/
│   └── integration_test.rs
├── Cargo.toml
├── Cargo.lock
└── pyproject.toml
```

### Módulos Rust Expostos ao Python (`lib.rs`)

| Módulo | Classes / Funções expostas |
| :--- | :--- |
| **memory** | `PyMemoryEntry`, `initialize()`, `retrieve()`, `save()`, `clear()` |
| **profile** | `Profile`, `load_profile()`, `format_for_prompt()` |
| **agent** | `MinimaxClient` (`.complete()`) |
| **shell** | `CommandResult`, `SystemContext`, `execute_shell_command()`, `read_file_at_path()`, `write_file_at_path()`, `get_context()` |

---

## 🔒 Separação de Layers de Memória

| Layer | Gerenciado por | Persistência |
| :--- | :--- | :--- |
| **`.elisa_profile.md`** | Usuário (edição manual) | Identidade imutável — read-only para agentes |
| **LanceDB** (`~/.elisa/memory.lance`) | **ELISA** (`memory.rs`) | Arquivo semântico de longo prazo entre sessões |
| **`MEMORY.md`** | Hermes Agent | Memória de trabalho do projeto ativo |
| **`USER.md`** | Hermes Agent | Preferências incrementais do usuário |

**Restrição**: ELISA nunca lê/escreve `MEMORY.md` ou `USER.md`. Hermes nunca toca `.elisa_profile.md`.

---

## 💻 Pré-Requisitos

- **Rust 1.85+** (Edition 2024)
- **Python 3.9+**
- **Hermes Agent v0.8.0+** — versão mínima com `MemoryProvider` ABC e hooks de sessão
- **Maturin v1.7+** — build toolchain Rust → Python
- **Ollama** com o modelo de embeddings:
  ```bash
  ollama serve &
  ollama pull nomic-embed-text-v2-moe
  ```

---

## 🛠 Instalação

```bash
# 1. Crie/ative a venv e garanta pip disponível
python3 -m venv .venv
source .venv/bin/activate
python3 -m ensurepip --upgrade

# 2. Instale o build toolchain
python3 -m pip install maturin

# 3. Compile a extensão nativa em modo release
maturin develop --release

# 4. Instale o plugin no Hermes Agent
mkdir -p ~/.hermes/hermes-agent/plugins/memory/elisa
ln -sf "$(pwd)/python/elisa_provider.py" \
       ~/.hermes/hermes-agent/plugins/memory/elisa/__init__.py
ln -sf "$(pwd)/python/elisa_rs/elisa_rs.abi3.so" \
       ~/.hermes/hermes-agent/plugins/memory/elisa/elisa_rs.so

# 5. Configure o provider no ~/.hermes/config.yaml
#    Na seção 'memory:', defina:
#      provider: 'elisa'
```

### Verificação

```bash
hermes memory status
# Deve exibir:
#   Plugin:    installed ✓
#   Status:    available ✓
```

> **Nota:** Os symlinks podem ser perdidos após um `hermes update`. Reexecute o passo 4 se necessário.

---

## ⚙️ Variáveis de Ambiente

```bash
# == Obrigatória (usada pelo agent.rs para inferência MiniMax) ==
export MINIMAX_API_KEY="sua_chave"

# == Opcionais (com valores default) ==
export MINIMAX_BASE_URL="https://api.minimax.io/v1"    # default
export MINIMAX_MODEL="MiniMax-M2.7"                    # default
export OLLAMA_BASE_URL="http://localhost:11434"         # default
export ELISA_MEMORY_DIR="~/.elisa/"                    # default
export ELISA_PROFILE_PATH="~/.elisa_profile.md"        # default
export ELISA_LOG_LEVEL="info"                          # trace|debug|info|warn|error
```

---

## 🧪 Desenvolvimento

```bash
# Testes unitários (mockito para HTTP, tempfile para LanceDB)
cargo test

# Lint
cargo clippy -- -D warnings

# Formatação
cargo fmt

# Após qualquer mudança em src/: recompilar
maturin develop --release
```

> **⚠️** Não altere a dimensão vetorial `768` sem reindexar: `rm -rf ~/.elisa/memory.lance` e recriar.

---

## 📊 Schema LanceDB

| Campo | Tipo Arrow | Descrição |
| :--- | :--- | :--- |
| `id` | `Utf8` | UUID v4 |
| `content` | `Utf8` | Conteúdo/resumo armazenado |
| `query` | `Utf8` | Query original do usuário |
| `created_at` | `Int64` | Unix timestamp (segundos) |
| `vector` | `FixedSizeList<Float32>[768]` | Embedding nomic-embed-text-v2-moe |

---

## 📝 Licença

MIT
