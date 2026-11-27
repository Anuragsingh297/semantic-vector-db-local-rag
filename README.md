# Semantic Vector Database with Local RAG

A high-performance **C++17 semantic vector database** implementing custom **HNSW (Hierarchical Navigable Small World)**, **KD-Tree**, and **Brute Force** nearest-neighbour search algorithms, paired with a **FastAPI REST API**, interactive **web interface** (vector insertion, search, live benchmarking, and 2D PCA visualization), and an **Ollama-powered Local RAG pipeline** for private document indexing and question answering.

## Key Architecture & Features
- **Custom C++17 Search Engine (`cpp_core/`):**
  - **HNSW (`hnsw.hpp`):** Multi-layer navigable small-world graph with probabilistic layer assignment, greedy upper-layer descent, and beam search (`efConstruction`, `efSearch`, `M`) for sub-linear approximate nearest-neighbour retrieval.
  - **KD-Tree (`kd_tree.hpp`):** Recursive median-split spatial tree with branch-and-bound pruning for exact k-NN search.
  - **Brute Force (`brute_force.hpp`):** Exact baseline scanner for ground-truth Recall@K evaluation.
- **REST API & Web Interface (`api/`, `web/`):**
  - Endpoints for `/vectors/insert`, `/search`, `/benchmark`, `/visualize/pca`, `/rag/index`, and `/rag/query`.
  - Built-in single-page web UI for interactive document ingestion, multi-index semantic search, latency/recall benchmarking, and real-time 2D PCA vector projection.
- **Local RAG Pipeline with Ollama (`api/ollama_client.py`, `api/rag_pipeline.py`):**
  - Overlapping document chunking, local dense embeddings via **Ollama (`nomic-embed-text`)**, top-K semantic retrieval, and grounded LLM question answering (`llama3.2`) — completely local with zero external API calls.

## Tech Stack
- **Core Engine:** C++17, CMake (`HNSW`, `KD-Tree`, `Brute Force`)
- **API & RAG Layer:** Python, FastAPI, Uvicorn, Ollama (`nomic-embed-text`, `llama3.2`), NumPy, Scikit-Learn (`PCA`)
- **Frontend & Visualization:** HTML5 Canvas, Vanilla JS, Matplotlib, Seaborn

## Project Structure
~~~text
semantic-vector-db-local-rag/
├── cpp_core/
│   ├── CMakeLists.txt
│   ├── include/
│   │   ├── vector_math.hpp        # L2 & cosine distance primitives
│   │   ├── brute_force.hpp        # Exact linear k-NN baseline
│   │   ├── kd_tree.hpp            # Recursive spatial KD-Tree k-NN
│   │   └── hnsw.hpp               # Multi-layer HNSW approximate k-NN graph
│   └── src/
│       └── benchmark.cpp          # Latency, QPS & Recall@10 C++17 benchmark
├── api/
│   ├── ollama_client.py           # Local Ollama embedding & generation client
│   ├── vector_store.py            # Multi-index search, benchmarking & PCA engine
│   ├── rag_pipeline.py            # Chunking, indexing & context-grounded QA
│   └── server.py                  # FastAPI REST API serving backend + Web UI
├── web/
│   └── index.html                 # Web UI for search, benchmarks, RAG & PCA
├── scripts/
│   └── generate_reports.py        # Exports benchmark & PCA visualization plots
├── reports/
│   ├── cpp_benchmark.json         # Measured C++17 latency, QPS & Recall@10
│   └── figures/                   # Benchmark comparison & PCA scatter plots
└── requirements.txt
~~~

## How to Run Locally
~~~bash
# 1. Compile and run the C++17 benchmark (HNSW vs KD-Tree vs Brute Force)
g++ -std=c++17 -O3 -Icpp_core/include cpp_core/src/benchmark.cpp -o vectordb_bench
./vectordb_bench

# 2. Install Python API dependencies
pip install -r requirements.txt

# 3. (Optional) Start Ollama locally for embeddings & RAG generation
ollama pull nomic-embed-text
ollama pull llama3.2

# 4. Launch the REST API + Web Interface
uvicorn api.server:app --reload
# Open http://127.0.0.1:8000 in your browser
~~~

## Author
**Anurag Singh** — B.Tech, IIT (BHU) Varanasi
