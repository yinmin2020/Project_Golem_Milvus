# 📁 Data Folder

Place your markdown files here for the neural memory visualization.

## How it works

1. Put any `.md` files in this folder (or subfolders)
2. Run `python ingest.py` to process them
3. Start the server with `python GolemServer.py`

## Folder Structure Examples

```
data/
├── doc1.md           # Category: "default"
├── notes.md          # Category: "default"
├── docs/
│   ├── guide.md      # Category: "docs"
│   └── api.md        # Category: "docs"
└── tech/
    └── ai.md         # Category: "tech"
```

Files in subfolders will be grouped by their folder name as "category" for color coding.
