# YouTube Transcriber

A web-based tool to convert YouTube videos to text using OpenAI's Whisper AI.

## Features

- Paste any YouTube URL to transcribe, or upload an audio/video file
- **Multi-language support**: English, Russian, and Armenian
- Choose from multiple Whisper models (tiny, base, small, medium, large) for English
- Specialized fine-tuned models for Russian and Armenian from HuggingFace
- **Compact Armenian model**: 442 MB on Apple Silicon (MLX 4-bit) instead of 3.1 GB, about 6× faster
- The Armenian model loads at startup, so the first job doesn't wait
- One model in memory at a time; jobs run one after another
- Real-time progress updates
- Download MP3 audio and transcript text files

## Supported Languages

| Language | Model | Engine |
|----------|-------|--------|
| English | OpenAI Whisper (selectable size) | openai-whisper |
| Russian | [ditord/whisper-large-v3-russian](https://huggingface.co/ditord/whisper-large-v3-russian) | transformers |
| Armenian (Mac, Apple Silicon) | [ditord/whisper-large-v3-turbo-armenian-mlx-4bit](https://huggingface.co/ditord/whisper-large-v3-turbo-armenian-mlx-4bit) (442 MB) | MLX |
| Armenian (Linux, Docker) | [ditord/whisper-large-v3-turbo-armenian-ct2-int8](https://huggingface.co/ditord/whisper-large-v3-turbo-armenian-ct2-int8) (780 MB) | faster-whisper |

Other Armenian versions: [8-bit MLX](https://huggingface.co/ditord/whisper-large-v3-turbo-armenian-mlx-8bit) (824 MB) and [float16 transformers](https://huggingface.co/ditord/whisper-large-v3-turbo-armenian-fp16) (1.5 GB). All are conversions of [Chillarmo/whisper-large-v3-turbo-armenian](https://huggingface.co/Chillarmo/whisper-large-v3-turbo-armenian) (Apache 2.0), made with `tools/convert_model.py`.

**Long audio:** the Russian and Armenian models were trained on single short sentences, so the app cuts audio at pauses (Silero voice detector) into pieces of up to 10 seconds and transcribes each one. On a 55-second Armenian test clip this lowered the character error rate from 8.9% (the previous 30-second chunks, which dropped text) to 4.7%.

**Fallback:** if a specialized model can't be loaded, the app unloads it and uses standard Whisper `turbo` with the right language setting.

## Quick Start (macOS)

```bash
./run.sh
```

Then open http://127.0.0.1:5000

---

## Docker (Recommended)

> In Docker the app runs on Linux, so Armenian uses faster-whisper (CPU, or an NVIDIA GPU) instead of the Mac GPU. On an Apple Silicon Mac, `./run.sh` is several times faster.

The easiest way to run YouTube Transcriber on any system.

### Prerequisites

Install Docker for your platform:

| Platform | Install |
|----------|---------|
| **macOS** | [Docker Desktop for Mac](https://docs.docker.com/desktop/install/mac-install/) |
| **Windows** | [Docker Desktop for Windows](https://docs.docker.com/desktop/install/windows-install/) |
| **Linux** | [Docker Engine](https://docs.docker.com/engine/install/) + [Docker Compose](https://docs.docker.com/compose/install/linux/) |

---

### macOS / Linux

```bash
# Clone the repository
git clone -b docker https://github.com/ditord/youtube-transcriber.git
cd youtube-transcriber

# Build and run
docker compose up -d

# Open in browser
open http://localhost:5000    # macOS
xdg-open http://localhost:5000  # Linux
```

**Commands:**
```bash
docker compose up -d          # Start in background
docker compose logs -f        # View logs
docker compose down           # Stop
docker compose up -d --build  # Rebuild after updates
```

---

### Windows (PowerShell)

```powershell
# Clone the repository
git clone -b docker https://github.com/ditord/youtube-transcriber.git
cd youtube-transcriber

# Build and run
docker compose up -d

# Open in browser
start http://localhost:5000
```

**Commands:**
```powershell
docker compose up -d          # Start in background
docker compose logs -f        # View logs
docker compose down           # Stop
docker compose up -d --build  # Rebuild after updates
```

---

### Windows (Command Prompt)

```cmd
REM Clone the repository
git clone -b docker https://github.com/ditord/youtube-transcriber.git
cd youtube-transcriber

REM Build and run
docker compose up -d

REM Open in browser
start http://localhost:5000
```

---

### Run without Docker Compose

**macOS / Linux:**
```bash
docker build -t youtube-transcriber .
docker run -d \
  --name youtube-transcriber \
  -p 5000:5000 \
  -v $(pwd)/downloads:/app/downloads \
  youtube-transcriber
```

**Windows (PowerShell):**
```powershell
docker build -t youtube-transcriber .
docker run -d `
  --name youtube-transcriber `
  -p 5000:5000 `
  -v ${PWD}/downloads:/app/downloads `
  youtube-transcriber
```

---

### Notes

- Models are cached in Docker volumes, so they persist between restarts
- First transcription in each language will download the model (~1-3GB)
- Downloads are saved to `./downloads/` directory
- Works on Intel/AMD (x86_64) and Apple Silicon (ARM64)

---

## Linux Server Setup (Manual)

### 1. Install System Dependencies

```bash
# Update system
sudo apt update && sudo apt upgrade -y

# Install Python 3.11 and required packages
sudo apt install -y python3.11 python3.11-venv python3-pip ffmpeg git
```

### 2. Install yt-dlp

```bash
sudo curl -L https://github.com/yt-dlp/yt-dlp/releases/latest/download/yt-dlp -o /usr/local/bin/yt-dlp
sudo chmod a+rx /usr/local/bin/yt-dlp
```

### 3. Clone the Repository

```bash
cd ~
git clone https://github.com/ditord/youtube-transcriber.git
cd youtube-transcriber
```

### 4. Create Virtual Environment

```bash
python3.11 -m venv venv
source venv/bin/activate
```

### 5. Install Python Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 6. Run the Server

For local network access (replace `YOUR_SERVER_IP` with actual IP):

```bash
HOST=0.0.0.0 PORT=5000 python3 app.py
```

Access from any device on your network: `http://YOUR_SERVER_IP:5000`

---

## Run as a Service (Systemd)

Create a systemd service for auto-start:

```bash
sudo nano /etc/systemd/system/youtube-transcriber.service
```

Paste this (update paths and username):

```ini
[Unit]
Description=YouTube Transcriber
After=network.target

[Service]
Type=simple
User=YOUR_USERNAME
WorkingDirectory=/home/YOUR_USERNAME/youtube-transcriber
Environment="HOST=0.0.0.0"
Environment="PORT=5000"
ExecStart=/home/YOUR_USERNAME/youtube-transcriber/venv/bin/python app.py
Restart=always
RestartSec=3

[Install]
WantedBy=multi-user.target
```

Enable and start:

```bash
sudo systemctl daemon-reload
sudo systemctl enable youtube-transcriber
sudo systemctl start youtube-transcriber
```

Check status:

```bash
sudo systemctl status youtube-transcriber
```

View logs:

```bash
sudo journalctl -u youtube-transcriber -f
```

---

## Firewall (if needed)

```bash
sudo ufw allow 5000/tcp
```

---

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `HOST` | `127.0.0.1` | Bind address (`0.0.0.0` for network access) |
| `PORT` | `5000` | Server port |
| `DEBUG` | `false` | Flask debug mode (development only; never on a network) |
| `ENGINE` | auto | `mlx` (Apple Silicon), `faster-whisper` (elsewhere) or `transformers` |
| `PRELOAD_LANGUAGE` | `armenian` | Model to load at startup; `none` to skip |
| `ARMENIAN_MLX_MODEL` | `ditord/whisper-large-v3-turbo-armenian-mlx-4bit` | Use `...-mlx-8bit` for the larger MLX version |
| `ARMENIAN_CT2_MODEL` | `ditord/whisper-large-v3-turbo-armenian-ct2-int8` | faster-whisper model |
| `ARMENIAN_HF_MODEL` | `ditord/whisper-large-v3-turbo-armenian-fp16` | transformers model |
| `MAX_PIECE_SECONDS` | `10` | Longest audio piece sent to the Russian/Armenian models |
| `FALLBACK_WHISPER_MODEL` | `turbo` | Standard Whisper used if a specialized model fails |
| `CPU_THREADS` | `0` (auto) | CPU threads for faster-whisper |
| `BATCH_SIZE` | `4` | Pieces per batch for the transformers engine |

The `/health` endpoint shows the engine and the loaded model.

---

## Pre-downloading Models

Models are downloaded automatically on first use, but the initial download can be slow. To pre-download models before running the app:

### Install HuggingFace CLI (if not installed)

```bash
pip install huggingface_hub
```

### Download Russian Model (~3GB)

```bash
hf download ditord/whisper-large-v3-russian
```

### Download Armenian Model

```bash
hf download ditord/whisper-large-v3-turbo-armenian-mlx-4bit   # Mac, 442 MB
hf download ditord/whisper-large-v3-turbo-armenian-ct2-int8   # Linux/Docker, 780 MB
```

### Custom Cache Location (Optional)

By default, models are cached in `~/.cache/huggingface/hub/`. To use a custom location:

```bash
export HF_HOME=/path/to/your/models
hf download ditord/whisper-large-v3-russian
hf download ditord/whisper-large-v3-turbo-armenian-ct2-int8
```

Set `HF_HOME` before running the app to use models from your custom location.

---

## Whisper Models (English)

| Model | Size | Speed | Accuracy |
|-------|------|-------|----------|
| tiny | 39 MB | Fastest | Lower |
| base | 74 MB | Fast | Good |
| small | 244 MB | Medium | Better |
| medium | 769 MB | Slower | Great |
| large | 1.5 GB | Slowest | Best |

English Whisper models are downloaded automatically on first use.

---

## Tools

- `tools/convert_model.py`: converts a fine-tuned Whisper model into float16, MLX (16/8/4-bit) and CTranslate2 int8.
- `tools/write_model_cards.py`: writes the HuggingFace model cards for those conversions.
- `tools/check_models.py`: compares the converted models with the original on Common Voice clips.
- `tools/smoke_test.py`: loads each engine's Armenian model and transcribes one file.
