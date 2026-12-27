"""Port conflicts should never unload a model or require killing another app."""
import socket
import sys

import pytest
from filelock import FileLock

from scripts import serve


def test_bound_socket_stays_reserved(monkeypatch):
    with socket.socket() as other:
        other.bind((serve.HOST, 0))
        other.listen()
        busy = other.getsockname()[1]
        monkeypatch.setattr(serve, "DEFAULT_PORT", busy)
        with serve.reserve_socket() as selected:
            host, port = selected.getsockname()
            assert host == "127.0.0.1"
            assert port and port != busy
            with socket.socket() as contender, pytest.raises(OSError):
                contender.bind((host, port))
            with socket.create_connection((host, busy), timeout=1):
                pass


def test_explicit_port_does_not_change_silently():
    with socket.socket() as other:
        other.bind((serve.HOST, 0))
        other.listen()
        with pytest.raises(OSError):
            serve.reserve_socket(other.getsockname()[1])


def test_ready_url_matches_actual_port(monkeypatch, capsys):
    launches = []
    monkeypatch.setattr(serve.webbrowser, "open", lambda url: launches.append(url) or True)
    serve.show_app(8011, False)
    assert launches == ["http://127.0.0.1:8011/"]
    serve.show_app(8231, True)
    assert len(launches) == 1
    assert "http://127.0.0.1:8231/" in capsys.readouterr().out


def test_second_launcher_reuses_same_directory(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(serve.settings, "data_dir", tmp_path)
    monkeypatch.setattr(sys, "argv", ["scripts.serve", "--no-browser"])
    monkeypatch.setattr(serve, "reserve_socket", lambda _: pytest.fail("opened a second socket"))
    (tmp_path / ".server-port").write_text("8021", encoding="ascii")
    with FileLock(str(tmp_path / ".server.lock")):
        serve.main()
    out = capsys.readouterr().out
    assert "already running" in out and "127.0.0.1:8021/" in out


def test_stale_port_after_crash_is_ignored(tmp_path, monkeypatch):
    monkeypatch.setattr(serve.settings, "data_dir", tmp_path)
    monkeypatch.setattr(sys, "argv", ["scripts.serve", "--port", "0", "--no-browser"])
    (tmp_path / ".server-port").write_text("8021", encoding="ascii")
    calls = []

    def fake_serve(sock, port_file, no_browser):
        assert not port_file.exists() and no_browser
        calls.append(sock.getsockname()[1])

    monkeypatch.setattr(serve, "serve", fake_serve)
    serve.main()
    assert len(calls) == 1 and calls[0] > 0


@pytest.mark.parametrize("code", [10048, 10013])
def test_windows_conflicts_fall_back_before_loading_the_model(monkeypatch, code):
    sockets = []

    class WinSocket:
        closed = False
        def setsockopt(self, *args):
            pass
        def bind(self, address):
            self.address = address
            if address[1] != 0:
                raise OSError(code, "Port is unavailable")
        def close(self):
            self.closed = True

    def create(*args):
        sock = WinSocket()
        sockets.append(sock)
        return sock

    monkeypatch.setattr(serve.socket, "socket", create)
    selected = serve.reserve_socket()
    assert selected.address == ("127.0.0.1", 0)
    assert all(s.closed for s in sockets[:-1])
    assert not selected.closed
