

![Project Golem Demo](Golem.gif)

# Project Golem: Neural Memory Visualizer

**A 3D interface for visualizing RAG (Retrieval-Augmented Generation) memory structures in real-time.**

## 🧠 What is this?

Project Golem is an experiment in **visualizing semantic space**. Instead of treating a Vector Database as a black box, Golem projects high-dimensional embeddings (1536d via OpenAI) down to a 3D interactive "cortex."

When you query the system, it doesn't just return text—it "lights up" the specific neural pathways related to your query, allowing you to visually debug and understand how your AI associates concepts.

## 🛠️ Tech Stack

| Component | Technology |
|-----------|------------|
| **Embeddings** | OpenAI `text-embedding-3-small` (1536 dimensions) |
| **Vector Database** | Milvus (localhost:19530) |
| **Dimensionality Reduction** | UMAP (1536d → 3d) |
| **Frontend** | Three.js & WebGL |
| **Backend** | Flask (Python) |

## 🚀 Quick Start

### 1. Start Milvus

```bash
docker run -d -p 19530:19530 milvusdb/milvus:latest
```

### 2. Set OpenAI API Key

```bash
export OPENAI_API_KEY='sk-your-key-here'
```

### 3. Prepare Your Data

Create a `data/` folder and put your markdown files there:

```bash
mkdir -p data
cp your-doc.md data/
```

Example structure:
```
data/
├── doc1.md           # Category: "default"
├── notes.md          # Category: "default"
└── docs/
    └── guide.md      # Category: "docs"
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Build the Cortex

```bash
python ingest.py
```

This will:
- Load all `.md` files from `data/`
- Generate embeddings via OpenAI
- Calculate 3D positions with UMAP
- Store vectors in Milvus
- Save visualization data to `golem_cortex.json`

### 6. Start the Server

```bash
python GolemServer.py
```

The server exits if `golem_cortex.json` or `index.html` is missing.

### 7. Visualize

Open http://localhost:8000 in your browser.

## 🕹️ Controls

| Action | Control |
|--------|---------|
| Rotate Camera | Left Click + Drag |
| Pan | Right Click + Drag |
| Zoom | Scroll |
| Query Brain | Type in search bar + Enter |

## 📁 Data Folder

The `data/` folder is where you put your knowledge base:

- **Flat structure**: All files in `data/` get the category "default"
- **Nested structure**: Files in subfolders get categorized by folder name

Different categories are rendered in different colors for easy visual distinction.

## ⚙️ Configuration

Edit these variables in `ingest.py`:

| Variable | Default | Description |
|----------|---------|-------------|
| `DATA_DIR` | `"./data"` | Where to load markdown files |
| `MILVUS_URI` | `"http://localhost:19530"` | Milvus server address |
| `COLLECTION_NAME` | `"golem_memories"` | Milvus collection name |
| `OPENAI_BASE_URL` | `"https://api.openai.com/v1"` | OpenAI API endpoint |
| `OPENAI_EMBEDDING_MODEL` | `"text-embedding-3-small"` | Embedding model |

## 🎨 How It Works

```
Your Markdown Files
        ↓
   [Chunk into 800 char pieces]
        ↓
   [OpenAI Embedding → 1536d vectors]
        ↓
   [UMAP → 3D coordinates]
        ↓
   [KNN → Find connections]
        ↓
   Milvus + golem_cortex.json
        ↓
   [Three.js Visualization]
```

## License

Apache 2.0
