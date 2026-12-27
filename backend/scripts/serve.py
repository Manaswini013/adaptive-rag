"""Launch Adaptive RAG on loopback, preferring port 8000 when available."""
from __future__ import annotations

import argparse
import errno
import socket
import threading
import time
import webbrowser
from pathlib import Path

import uvicorn
from filelock import FileLock, Timeout

from app.config import settings

HOST = "127.0.0.1"
DEFAULT_PORT = 8000


def reserve_socket(port: int | None = None) -> socket.socket:
    """Return the bound socket itself so no other process can take the selected port."""
    candidates = [port] if port is not None else [*range(DEFAULT_PORT, DEFAULT_PORT + 11), 0]
    for candidate in candidates:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            sock.bind((HOST, candidate))
            return sock
        except OSError as exc:
            sock.close()
            busy = exc.errno in {errno.EADDRINUSE, errno.EACCES, 10048, 10013}
            if not busy or port is not None or candidate == 0:
                raise
    raise RuntimeError("No available local port")


def show_app(port: int, no_browser: bool, *, running: bool = False) -> None:
    url = f"http://{HOST}:{port}/"
    message = "Adaptive RAG is already running" if running else "Adaptive RAG is ready"
    print(f"{message} at {url}", flush=True)
    if not no_browser:
        try:
            if webbrowser.open(url):
                return
        except (OSError, webbrowser.Error):
            pass
        print(f"Open {url} in your browser.", flush=True)


def reopen(port_file: Path, no_browser: bool) -> None:
    # The lock is held by another launcher for the same data directory.
    # Only publish a URL once the original server has finished loading.
    for _ in range(20):
        try:
            port = int(port_file.read_text(encoding="ascii").strip())
            if 1 <= port <= 65535:
                show_app(port, no_browser, running=True)
                return
        except (OSError, ValueError):
            pass
        time.sleep(0.1)
    print("Adaptive RAG is starting in another window. Wait for its ready message.", flush=True)


def serve(sock: socket.socket, port_file: Path, no_browser: bool) -> None:
    port = sock.getsockname()[1]
    print(f"Starting Adaptive RAG on {HOST}:{port}. Keep this window open.", flush=True)
    def clear_port():
        try:
            port_file.unlink(missing_ok=True)
        except OSError as exc:
            print(f"Could not remove the saved port ({exc}).", flush=True)

    class LocalServer(uvicorn.Server):
        async def startup(self, sockets=None):
            await super().startup(sockets=sockets)
            if self.started:
                try:
                    port_file.write_text(str(port), encoding="ascii")
                except OSError as exc:
                    print(f"Could not save the port for other launchers ({exc}).", flush=True)
                threading.Thread(target=show_app, args=(port, no_browser), daemon=True).start()

        async def shutdown(self, sockets=None):
            # Uvicorn can re-raise the stop signal before run() returns.
            clear_port()
            await super().shutdown(sockets=sockets)

    server = LocalServer(uvicorn.Config("app.main:app", host=HOST, port=port, workers=1))
    try:
        server.run(sockets=[sock])
    except KeyboardInterrupt:
        return
    finally:
        clear_port()
    if not server.started:
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--port", type=int, help="Require this exact port, or use 0 for an OS-selected port")
    args = parser.parse_args()
    if args.port is not None and not 0 <= args.port <= 65535:
        parser.error("--port must be between 0 and 65535")

    data = settings.data_dir
    data.mkdir(parents=True, exist_ok=True)
    port_file = data / ".server-port"
    lock = FileLock(str(data / ".server.lock"))
    try:
        lock.acquire(timeout=0)
    except Timeout:
        reopen(port_file, args.no_browser)
        return
    try:
        # After an unclean shutdown the operating system releases the lock,
        # but the previous port file may still exist.
        port_file.unlink(missing_ok=True)
        try:
            sock = reserve_socket(args.port)
        except OSError as exc:
            hint = " Omit --port to choose automatically." if args.port is not None else ""
            raise SystemExit(f"Could not reserve a local port ({exc}).{hint}") from exc
        with sock:
            if args.port is None and sock.getsockname()[1] != DEFAULT_PORT:
                print(f"Port {DEFAULT_PORT} is unavailable. Using {sock.getsockname()[1]} instead.", flush=True)
            serve(sock, port_file, args.no_browser)
    finally:
        lock.release()


if __name__ == "__main__":
    main()
