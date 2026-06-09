#!/usr/bin/env python3
"""
Launch the Cognitive Architecture web UI.
Usage: python start_web.py [--port 7860] [--host 0.0.0.0]
"""
import sys
import argparse
from pathlib import Path
import socket

def get_local_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "localhost"

def main():
    parser = argparse.ArgumentParser(description="Cognitive Architecture Web UI")
    parser.add_argument("--host", default="0.0.0.0", help="Host to bind (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=7860, help="Port (default: 7860)")
    args = parser.parse_args()

    local_ip = get_local_ip()

    print("\n" + "="*52)
    print("  Cognitive Architecture  —  Web UI")
    print("="*52)
    print(f"  Local:    http://localhost:{args.port}")
    print(f"  Network:  http://{local_ip}:{args.port}")
    print("="*52)
    print("  Press Ctrl+C to stop\n")

    sys.path.insert(0, str(Path(__file__).parent))

    import uvicorn
    from web.server import app
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")

if __name__ == "__main__":
    main()
