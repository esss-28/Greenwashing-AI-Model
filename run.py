"""
Unified launcher — starts FastAPI backend + Dash frontend in parallel.
Run: python run.py
"""
import subprocess
import sys
import time
import threading
import os
import signal

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BACKEND_DIR = os.path.join(BASE_DIR, "backend")
FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")

processes = []


def stream_output(proc, prefix):
    for line in iter(proc.stdout.readline, b""):
        print(f"[{prefix}] {line.decode().rstrip()}")


def start_backend():
    print("[LAUNCHER] Starting FastAPI backend on :8000 …")
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"],
        cwd=BACKEND_DIR,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    processes.append(proc)
    t = threading.Thread(target=stream_output, args=(proc, "API"), daemon=True)
    t.start()
    return proc


def start_frontend():
    print("[LAUNCHER] Starting Plotly Dash frontend on :8050 …")
    proc = subprocess.Popen(
        [sys.executable, "dashboard.py"],
        cwd=FRONTEND_DIR,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    processes.append(proc)
    t = threading.Thread(target=stream_output, args=(proc, "DASH"), daemon=True)
    t.start()
    return proc


def shutdown(sig, frame):
    print("\n[LAUNCHER] Shutting down…")
    for p in processes:
        p.terminate()
    sys.exit(0)


if __name__ == "__main__":
    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    backend = start_backend()
    time.sleep(15)  # give backend time to load analysis

    frontend = start_frontend()

    print("\n" + "=" * 60)
    print("  ESG ANALYTICS PLATFORM — RUNNING")
    print("  API:       http://localhost:8000/docs")
    print("  Dashboard: http://localhost:8050")
    print("=" * 60 + "\n")

    # Keep alive
    try:
        backend.wait()
    except KeyboardInterrupt:
        shutdown(None, None)
