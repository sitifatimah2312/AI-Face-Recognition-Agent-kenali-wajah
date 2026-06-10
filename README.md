# AI Face Recognition Agent — Kenali Wajah

> **GPU-accelerated face detection & recognition agent.**  
> Detects faces via RetinaFace/SCRFD, recognizes via ArcFace embeddings (InsightFace).

---

## ✨ Features

- **GPU-accelerated** — auto CUDA detection, falls back to CPU
- **Face detection** — RetinaFace / SCRFD via InsightFace
- **Face recognition** — ArcFace (512-dim embeddings, cosine similarity)
- **CLI interface** — register & recognize from terminal
- **Embedding cache** — persists registered faces across sessions
- **Configurable** — threshold, model, device via `config.py` or env vars

---

## 🚀 Quick Start

```bash
# 1. Clone & enter
git clone https://github.com/sitifatimah2312/AI-Face-Recognition-Agent-kenali-wajah.git
cd AI-Face-Recognition-Agent-kenali-wajah

# 2. Setup (virtual env + deps)
bash setup.sh

# 3. Activate
source .venv/bin/activate
```

### Register a face

```bash
python face_agent.py register --label "alice" --image path/to/alice.jpg
```

### Recognize faces

```bash
python face_agent.py recognize --image path/to/group.jpg
```

### Annotated output (draws bounding boxes)

```bash
python face_agent.py recognize --image path/to/group.jpg --draw
```

---

## 📋 Commands

| Command | Description |
|---------|-------------|
| `register --label NAME --image PATH` | Register a face |
| `recognize --image PATH [--top-k N] [--draw]` | Detect & recognize |
| `list` | Show all registered faces |
| `clear` | Remove all registered faces |

---

## 🧪 Demo

```bash
python examples/demo.py
```

Registers 3 synthetic faces (Alice, Bob, Charlie) and tests recognition.

---

## ⚙️ Configuration

Edit `config.py` or set environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `FACE_DEVICE` | auto | `cuda` / `cpu` |
| `DETECTION_CONFIDENCE` | 0.5 | Min detection score |
| `SIMILARITY_THRESHOLD` | 0.42 | Recognition match threshold (cosine) |
| `MAX_FACES` | 0 (unlimited) | Max faces to detect per image |

---

## 🏗️ Project Structure

```
├── config.py          # Configuration & device detection
├── detector.py        # Face detection wrapper
├── recognizer.py      # Face recognition + embedding comparison
├── face_agent.py      # Main CLI agent
├── setup.sh           # Auto-installer
├── requirements.txt   # Python dependencies
├── examples/
│   └── demo.py        # End-to-end demo
└── data/
    └── known_faces/   # Face embeddings cache
```

---

## 🧠 How It Works

1. **Detection** — RetinaFace / SCRFD finds face bounding boxes & landmarks
2. **Alignment** — Faces are aligned using detected landmarks
3. **Embedding** — ArcFace model extracts a 512-dimensional feature vector
4. **Comparison** — Cosine similarity against registered embeddings
5. **Decision** — Match if similarity ≥ threshold (default 0.42)

---

## 📦 Dependencies

- `insightface` — detection + recognition models
- `onnxruntime-gpu` — GPU inference engine
- `opencv-python` — image I/O & preprocessing
- `numpy` — vector operations
- `Pillow` — image utilities
- `python-dotenv` — environment config

---

## 📄 License

MIT
