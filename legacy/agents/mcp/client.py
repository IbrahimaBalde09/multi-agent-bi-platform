from pathlib import Path
import subprocess
import sys

SERVER_PATH = (
    Path(__file__)
    .resolve()
    .parent
    / "sales_server.py"
)


def start_server():
    """
    Lance le serveur MCP.
    """

    return subprocess.Popen(
        [sys.executable, str(SERVER_PATH)]
    )