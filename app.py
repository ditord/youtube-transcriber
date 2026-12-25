import os
import uuid
import subprocess
import threading
from flask import Flask, render_template, request, jsonify, send_file
from werkzeug.utils import secure_filename

from engines import LANGUAGES, ModelManager

app = Flask(__name__)
app.config['DOWNLOAD_FOLDER'] = os.path.join(os.path.dirname(__file__), 'downloads')
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # 500 MB max upload size
ALLOWED_EXTENSIONS = {'mp3', 'wav', 'flac', 'm4a', 'ogg', 'wma', 'aac', 'mp4', 'webm', 'mkv', 'avi', 'mov'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# Store job status
jobs = {}

# One model in memory at a time; jobs run one after another.
models = ModelManager()


def run_transcription(job, audio_path, model_name, language):
    """Transcribe audio_path into transcript.txt next to it and mark the job complete."""
    job['status'] = 'transcribing'
    job['message'] = 'Waiting for the previous job to finish...'

    def status(msg):
        job['message'] = msg

    transcript = models.transcribe(audio_path, language, model_name, status)

    txt_path = os.path.join(os.path.dirname(audio_path), 'transcript.txt')
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write(transcript)

    job['status'] = 'completed'
    job['message'] = 'Transcription complete!'
    job['txt_path'] = txt_path
    job['transcript_preview'] = transcript[:500] + '...' if len(transcript) > 500 else transcript


def fail(job, err):
    job['status'] = 'error'
    job['message'] = str(err)
    import traceback
    print(traceback.format_exc(), flush=True)


def process_video(job_id, youtube_url, model_name, language):
    """Download and transcribe YouTube video in background."""
    job = jobs[job_id]
    job_folder = os.path.join(app.config['DOWNLOAD_FOLDER'], job_id)
    os.makedirs(job_folder, exist_ok=True)

    mp3_path = os.path.join(job_folder, 'audio.mp3')
    try:
        # Step 1: Download audio
        job['status'] = 'downloading'
        job['message'] = 'Downloading audio from YouTube...'

        result = subprocess.run([
            'yt-dlp', '-x', '--audio-format', 'mp3',
            '-o', mp3_path.replace('.mp3', '.%(ext)s'),
            '--no-playlist',
            '--',  # everything after this is a URL, never an option
            youtube_url
        ], capture_output=True, text=True)

        if result.returncode != 0:
            job['status'] = 'error'
            job['message'] = f'Download failed: {result.stderr.strip()[-500:]}'
            return

        # Find the actual mp3 file (yt-dlp might name it differently)
        for f in os.listdir(job_folder):
            if f.endswith('.mp3'):
                actual_mp3 = os.path.join(job_folder, f)
                if actual_mp3 != mp3_path:
                    os.rename(actual_mp3, mp3_path)
                break

        if not os.path.exists(mp3_path):
            job['status'] = 'error'
            job['message'] = 'MP3 file not created'
            return

        # Step 2: Transcribe
        job['mp3_path'] = mp3_path
        run_transcription(job, mp3_path, model_name, language)

    except Exception as e:
        fail(job, e)

def process_audio(job_id, audio_path, model_name, language):
    """Transcribe uploaded audio file in background."""
    job = jobs[job_id]
    try:
        job['audio_path'] = audio_path
        run_transcription(job, audio_path, model_name, language)
    except Exception as e:
        fail(job, e)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/transcribe', methods=['POST'])
def transcribe():
    data = request.json
    youtube_url = data.get('url')
    model_name = data.get('model', 'base')
    language = data.get('language', 'english')

    if not youtube_url:
        return jsonify({'error': 'No URL provided'}), 400
    youtube_url = youtube_url.strip()
    if not youtube_url.lower().startswith(('https://', 'http://')):
        return jsonify({'error': 'Please paste a full http(s) video URL'}), 400

    job_id = str(uuid.uuid4())
    jobs[job_id] = {
        'status': 'starting',
        'message': 'Starting...',
        'url': youtube_url
    }

    # Start processing in background thread
    thread = threading.Thread(target=process_video, args=(job_id, youtube_url, model_name, language))
    thread.start()

    return jsonify({'job_id': job_id})

@app.route('/upload', methods=['POST'])
def upload():
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    if not allowed_file(file.filename):
        return jsonify({'error': f'Invalid file type. Allowed: {", ".join(ALLOWED_EXTENSIONS)}'}), 400

    model_name = request.form.get('model', 'base')
    language = request.form.get('language', 'english')

    job_id = str(uuid.uuid4())
    job_folder = os.path.join(app.config['DOWNLOAD_FOLDER'], job_id)
    os.makedirs(job_folder, exist_ok=True)

    # Save uploaded file
    filename = secure_filename(file.filename)
    audio_path = os.path.join(job_folder, filename)
    file.save(audio_path)

    jobs[job_id] = {
        'status': 'starting',
        'message': 'Processing uploaded file...',
        'filename': filename
    }

    # Start processing in background thread
    thread = threading.Thread(target=process_audio, args=(job_id, audio_path, model_name, language))
    thread.start()

    return jsonify({'job_id': job_id})

@app.route('/health')
def health():
    return jsonify({'ok': True, **models.describe()})

@app.route('/status/<job_id>')
def status(job_id):
    if job_id not in jobs:
        return jsonify({'error': 'Job not found'}), 404
    return jsonify(jobs[job_id])

@app.route('/download/<job_id>/<file_type>')
def download(job_id, file_type):
    if job_id not in jobs:
        return jsonify({'error': 'Job not found'}), 404

    job = jobs[job_id]
    if job['status'] != 'completed':
        return jsonify({'error': 'Job not completed'}), 400

    if file_type == 'audio':
        # Handle both YouTube (mp3_path) and uploaded files (audio_path)
        audio_path = job.get('mp3_path') or job.get('audio_path')
        if audio_path and os.path.exists(audio_path):
            filename = os.path.basename(audio_path)
            return send_file(audio_path, as_attachment=True, download_name=filename)
        return jsonify({'error': 'Audio file not found'}), 404
    elif file_type == 'txt':
        return send_file(job['txt_path'], as_attachment=True, download_name='transcript.txt')
    else:
        return jsonify({'error': 'Invalid file type'}), 400

if __name__ == '__main__':
    os.makedirs(app.config['DOWNLOAD_FOLDER'], exist_ok=True)
    host = os.environ.get('HOST', '127.0.0.1')
    port = int(os.environ.get('PORT', 5000))
    debug = os.environ.get('DEBUG', 'false').lower() == 'true'

    # Load the most-used model at startup, in the background, so the first job doesn't wait.
    # The debug reloader starts the app twice; only preload in the process that serves.
    preload = os.environ.get('PRELOAD_LANGUAGE', 'armenian').lower()
    if preload in LANGUAGES and (not debug or os.environ.get('WERKZEUG_RUN_MAIN') == 'true'):
        print(f"Engine: {models.engine}. Preloading {preload} model...", flush=True)
        threading.Thread(target=models.preload, args=(preload,), daemon=True).start()

    app.run(host=host, port=port, debug=debug)
