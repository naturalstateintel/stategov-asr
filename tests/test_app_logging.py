"""media-api prints its own INFO logs (main.configure_app_logging)."""
from __future__ import annotations

import logging

import pytest

from legtrack_media.main import configure_app_logging


@pytest.fixture
def bare_logging():
    """No root handlers (as under uvicorn) and the app loggers restored afterwards."""
    root = logging.getLogger()
    saved_root = root.handlers[:]
    saved = {n: (logging.getLogger(n).handlers[:], logging.getLogger(n).level) for n in ("legtrack_media", "media")}
    root.handlers.clear()
    for n in saved:
        logging.getLogger(n).handlers.clear()
        logging.getLogger(n).setLevel(logging.NOTSET)
    yield
    root.handlers[:] = saved_root
    for n, (handlers, level) in saved.items():
        logging.getLogger(n).handlers[:] = handlers
        logging.getLogger(n).setLevel(level)


def _no_root_handlers() -> None:
    # pytest hangs its log-capture handler on the root logger for the test call itself.
    logging.getLogger().handlers.clear()


def test_app_info_logs_reach_stdout(bare_logging, capsys) -> None:
    _no_root_handlers()
    configure_app_logging()
    logging.getLogger("legtrack_media.live_provisional").info("provisional record x for SLIQ 1")
    logging.getLogger("media.admin").info("admin line")
    out = capsys.readouterr().out
    assert "[legtrack_media.live_provisional] provisional record x for SLIQ 1" in out
    assert "[media.admin] admin line" in out


def test_called_twice_prints_once(bare_logging, capsys) -> None:
    _no_root_handlers()
    configure_app_logging()
    configure_app_logging()
    logging.getLogger("legtrack_media.internal").info("once")
    assert capsys.readouterr().out.count("once") == 1


def test_leaves_an_existing_root_handler_alone(bare_logging) -> None:
    _no_root_handlers()
    logging.getLogger().addHandler(logging.NullHandler())
    configure_app_logging()
    assert logging.getLogger("legtrack_media").handlers == []
