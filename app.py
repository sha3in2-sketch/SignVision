from flask import Flask, request, jsonify, send_from_directory
import subprocess
import os
import sys
import threading
from pathlib import Path
import time
import json

app = Flask(__name__)

# Store running processes and their outputs
running_processes = {}
process_outputs = {}
script_display_names = {
    'test.py': 'SignVision',
    'air_pen.py': 'Air Pen'
}

def run_script(script_name):
    """Run a Python script and capture output"""
    try:
        print(f"🚀 Starting: {script_name}")

        # Clear previous output
        process_outputs[script_name] = []

        process = subprocess.Popen(
            [sys.executable, script_name],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            universal_newlines=True
        )
        running_processes[script_name] = process

        # Start thread to read output
        def read_output():
            while True:
                output = process.stdout.readline()
                if output == '' and process.poll() is not None:
                    break
                if output:
                    output = output.strip()
                    print(f"[{script_name}] {output}")

                    # Store ALL output for web display
                    if output:
                        process_outputs[script_name].append(output)

                        # Keep only last 50 lines
                        if len(process_outputs[script_name]) > 50:
                            process_outputs[script_name] = process_outputs[script_name][-50:]

        threading.Thread(target=read_output, daemon=True).start()
        return process

    except Exception as e:
        print(f"❌ Error running {script_name}: {e}")
        return None


def check_available_scripts():
    """Check available Python scripts in current directory"""
    scripts = {}
    current_dir = Path(__file__).parent

    # Check for test.py
    if (current_dir / 'test.py').exists():
        scripts['test.py'] = 'Hybrid SignVision'

    # Check for air_pen.py
    if (current_dir / 'air_pen.py').exists():
        scripts['air_pen.py'] = 'Air Pen'

    return scripts


# Serve HTML directly
@app.route('/')
def index():
    return """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Sign Language Gesture Recognition</title>
    <link rel="stylesheet" href="/style.css">
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>Sign Language Gesture Recognition</h1>
            <p>Control and monitor your sign language detection scripts</p>
        </div>

        <div class="controls-grid">
            <!-- SignVision Card -->
            <div class="control-card">
                <div class="card-header">
                    <div class="card-title">Hybrid SignVision</div>
                    <div class="status status-offline" id="signvision-status">Offline</div>
                </div>
                <div class="button-group">
                    <button class="btn btn-primary" id="start-signvision">Start Detection</button>
                    <button class="btn btn-danger" id="stop-signvision" disabled>Stop Detection</button>
                </div>
                <ul class="feature-list">
                    <li>Real-time hand gesture recognition</li>
                    <li>Multiple sign language support</li>
                    <li>High accuracy detection</li>
                </ul>
                <div class="script-info">
                    <strong>File:</strong> test.py
                </div>
            </div>

            <!-- Air Pen Card -->
            <div class="control-card">
                <div class="card-header">
                    <div class="card-title">Air Pen</div>
                    <div class="status status-offline" id="airpen-status">Offline</div>
                </div>
                <div class="button-group">
                    <button class="btn btn-primary" id="start-airpen">Start Air Pen</button>
                    <button class="btn btn-danger" id="stop-airpen" disabled>Stop Air Pen</button>
                </div>
                <ul class="feature-list">
                    <li>Virtual drawing in air</li>
                    <li>Gesture-based controls</li>
                    <li>Real-time visualization</li>
                </ul>
                <div class="script-info">
                    <strong>File:</strong> air_pen.py
                </div>
            </div>
        </div>

        <!-- Transcript Display -->
        <div class="transcript-container">
            <div class="transcript-header">
                <div class="transcript-title">Live Transcript</div>
                <div class="script-selector">
                    <select id="script-filter">
                        <option value="all">All Scripts</option>
                        <option value="test.py">SignVision</option>
                        <option value="air_pen.py">Air Pen</option>
                    </select>
                </div>
                <div class="transcript-status" id="transcript-status">Waiting for input...</div>
            </div>
            <div class="transcript-output" id="transcript-output">
                <div class="transcript-message">Gesture recognition output will appear here...</div>
            </div>
        </div>

        <!-- Console -->
        <div class="console-container">
            <div class="console-header">
                <div class="console-title">Console Output</div>
                <button class="btn btn-secondary" id="clear-console">Clear Console</button>
            </div>
            <div class="console-output" id="console-output">
                <div class="console-message info">System ready - select a script to start</div>
            </div>
        </div>
    </div>

    <script src="/script.js"></script>
</body>
</html>
"""





def run_script(script_name):
    """Run a Python script and capture output (unbuffered + UTF-8 I/O)."""
    try:
        print(f"🚀 Starting: {script_name}")

        # Clear previous output
        process_outputs[script_name] = []

        # Force unbuffered mode (-u) and UTF-8 I/O so prints with emojis won't crash on Windows
        args = [sys.executable, "-u", script_name]
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"   # ensure stdout/stderr use utf-8
        env["PYTHONUTF8"] = "1"             # also enable python utf8 mode (py3.7+)

        process = subprocess.Popen(
            args,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            universal_newlines=True,
            env=env,
            cwd=str(Path(__file__).parent)  # ensure relative imports/files resolve
        )

        running_processes[script_name] = process

        # Start thread to read output
        def read_output():
            try:
                while True:
                    output = process.stdout.readline()
                    if output == '' and process.poll() is not None:
                        break
                    if output:
                        output = output.rstrip("\n")
                        print(f"[{script_name}] {output}")

                        # Store ALL output for web display (including camera messages)
                        if output:
                            process_outputs.setdefault(script_name, []).append(output)

                            # Keep only last 50 lines to prevent memory issues
                            if len(process_outputs[script_name]) > 50:
                                process_outputs[script_name] = process_outputs[script_name][-50:]
            except Exception as e:
                print(f"❌ read_output error for {script_name}: {e}")

        threading.Thread(target=read_output, daemon=True).start()
        return process
    except Exception as e:
        print(f"❌ Error running {script_name}: {e}")
        return None


@app.route('/style.css')
def serve_css():
    return send_from_directory('.', 'style.css')


@app.route('/script.js')
def serve_js():
    return send_from_directory('.', 'script.js')


@app.route('/start_script', methods=['POST'])
def start_script():
    data = request.get_json()
    if not data:
        return jsonify({'status': 'error', 'message': 'No JSON data received'})

    script_name = data.get('script_name')
    print(f"📨 Received start request for: {script_name}")

    if not os.path.exists(script_name):
        return jsonify({'status': 'error', 'message': f'Script {script_name} not found'})

    if script_name in running_processes:
        process = running_processes[script_name]
        if process.poll() is None:
            return jsonify({'status': 'error', 'message': f'{script_name} is already running'})

    process = run_script(script_name)
    if process:
        return jsonify({'status': 'success', 'message': f'Started {script_name}. Camera should open shortly.'})
    else:
        return jsonify({'status': 'error', 'message': f'Failed to start {script_name}'})


@app.route('/stop_script', methods=['POST'])
def stop_script():
    data = request.get_json()
    script_name = data.get('script_name')

    print(f"📨 Received stop request for: {script_name}")

    if script_name in running_processes:
        process = running_processes[script_name]
        try:
            process.terminate()

            for i in range(10):
                if process.poll() is not None:
                    break
                time.sleep(0.5)

            if process.poll() is None:
                process.kill()

            del running_processes[script_name]
            if script_name in process_outputs:
                del process_outputs[script_name]

            return jsonify({'status': 'success', 'message': f'Stopped {script_name}'})

        except Exception as e:
            print(f"❌ Error stopping {script_name}: {e}")
            return jsonify({'status': 'error', 'message': f'Error stopping {script_name}'})

    return jsonify({'status': 'success', 'message': 'Script stopped or was not running'})


@app.route('/script_status', methods=['GET'])
def script_status():
    status = {}
    for script_name, process in list(running_processes.items()):
        if process.poll() is None:
            status[script_name] = 'running'
        else:
            status[script_name] = 'stopped'
            del running_processes[script_name]
            if script_name in process_outputs:
                del process_outputs[script_name]

    return jsonify(status)


@app.route('/get_output', methods=['GET'])
def get_output():
    """Get the latest output from running scripts"""
    script_filter = request.args.get('filter', 'all')
    all_output = []

    for script_name in running_processes:
        if script_name in process_outputs and process_outputs[script_name]:

            if script_filter == 'all' or script_filter == script_name:

                relevant_outputs = []
                for line in process_outputs[script_name]:
                    if is_relevant_transcript_line(line, script_name):
                        relevant_outputs.append(f"[{script_display_names.get(script_name, script_name)}] {line}")

                all_output.extend(relevant_outputs[-10:])

    return jsonify({'output': all_output})


def is_relevant_transcript_line(line, script_name):
    """Check if a line should be shown in the transcript"""
    if not line or line.strip() == '':
        return False

    camera_phrases = ['camera opened', 'camera index=', 'backend=', '🎥']
    if any(phrase in line.lower() for phrase in camera_phrases):
        return False

    if script_name == 'test.py':
        gesture_phrases = ['detected:', 'gesture:', 'sign:', 'letter:', 'word:', '🖐️', '✋', '🤚']
        return any(phrase in line.lower() for phrase in gesture_phrases)

    if script_name == 'air_pen.py':
        drawing_phrases = ['drawing', 'gesture:', 'started drawing', 'stopped drawing', '✏️', '🛑']
        return any(phrase in line.lower() for phrase in drawing_phrases)

    return True


@app.route('/list_scripts', methods=['GET'])
def list_scripts():
    scripts = check_available_scripts()
    print(f"📁 Available scripts: {scripts}")
    return jsonify(scripts)


if __name__ == '__main__':
    print(f"🚀 Starting Sign Language Web App from: {Path(__file__).parent}")
    print(f"📁 Found scripts: {check_available_scripts()}")
    app.run(debug=True, host='0.0.0.0', port=5000, use_reloader=False)
