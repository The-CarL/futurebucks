"""Launch the installed application on the local machine."""

import argparse
import os
from pathlib import Path
import sys
import threading
import webbrowser


def main() -> None:
    parser = argparse.ArgumentParser(description="Open the FutureBucks household planner.")
    parser.add_argument("--port", type=int, default=8501)
    parser.add_argument("--headless", action="store_true", help="Do not open a browser.")
    parser.add_argument("--classic", action="store_true", help="Open the Streamlit editor and analysis tools.")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("port must be between 1 and 65535")
    if args.classic:
        os.execv(sys.executable, [
            sys.executable, "-m", "streamlit", "run", str(Path(__file__).with_name("app.py")),
            "--server.address=127.0.0.1", f"--server.port={args.port}",
            f"--server.headless={str(args.headless).lower()}",
        ])

    if not Path(__file__).with_name("web_dist").joinpath("index.html").is_file():
        parser.exit(1, "The planner frontend needs a build. In the project directory run "
                    "'npm --prefix web ci' and 'npm --prefix web run build', then launch again.\n")
    import uvicorn

    from futurebucks.planner_api import create_app

    server = uvicorn.Server(uvicorn.Config(create_app(), host="127.0.0.1", port=args.port))
    finished = threading.Event()

    def open_when_ready() -> None:
        while not finished.wait(0.1):
            if server.started:
                webbrowser.open(f"http://127.0.0.1:{args.port}/")
                return

    if not args.headless:
        threading.Thread(target=open_when_ready, daemon=True).start()
    try:
        server.run()
    finally:
        finished.set()
