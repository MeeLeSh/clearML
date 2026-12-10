"""Совместимость ClearML с ограниченными средами.

ClearML по умолчанию использует ``multiprocessing.pool.ThreadPool`` для
фоновой загрузки метрик и артефактов. На Windows этот пул создаёт named pipe
(``multiprocessing.Pipe``), а в некоторых средах (контейнеры, sandbox,
ограниченные политики) создание named pipe запрещено — тогда ``Task.init``
падает с ``PermissionError``.

Модуль подменяет ``ThreadPool`` на совместимую реализацию поверх
``concurrent.futures.ThreadPoolExecutor``: те же потоки, но без named pipe.
Импортировать его нужно **до** ``import clearml``::

    import propensity.compat  # noqa: F401
    from clearml import Task

В обычной среде замена безвредна: API пула совпадает с используемым ClearML.
"""

from __future__ import annotations

import multiprocessing.pool as _mp_pool
import os
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator

__all__ = ["ThreadPool", "install", "configure_clearml_paths"]

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_CACHE_DIR = _PROJECT_ROOT / ".clearml_cache"
_SESSION_DIR = _PROJECT_ROOT / ".clearml_session"

# ClearML по умолчанию пишет кеш в ~/.clearml/cache; в ограниченных средах
# домашний каталог может быть недоступен, поэтому уводим кеш в проект.
_CACHE_DIR.mkdir(parents=True, exist_ok=True)
_SESSION_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("CLEARML_CACHE_DIR", str(_CACHE_DIR))


class _AsyncResult:
    """Минимальный аналог ``multiprocessing.pool.AsyncResult``."""

    def __init__(self, future: Future) -> None:
        self._future = future

    def get(self, timeout: float | None = None) -> Any:
        return self._future.result(timeout)

    def wait(self, timeout: float | None = None) -> None:
        try:
            self._future.result(timeout)
        except TimeoutError:
            pass

    def ready(self) -> bool:
        return self._future.done()

    def successful(self) -> bool:
        if not self._future.done():
            raise ValueError("Result is not ready")
        return self._future.exception() is None


class ThreadPool:
    """Drop-in замена ``multiprocessing.pool.ThreadPool`` без named pipe."""

    def __init__(
        self,
        processes: int | None = None,
        initializer: Callable | None = None,
        initargs: Iterable = (),
        **_: Any,
    ) -> None:
        self._executor = ThreadPoolExecutor(
            max_workers=processes or (os.cpu_count() or 1),
            initializer=initializer,
            initargs=tuple(initargs),
        )

    def _wrap_callback(
        self,
        future: Future,
        callback: Callable[[Any], None] | None,
        error_callback: Callable[[BaseException], None] | None,
    ) -> None:
        if not callback and not error_callback:
            return

        def _done(done: Future) -> None:
            error = done.exception()
            if error is not None:
                if error_callback:
                    error_callback(error)
            elif callback:
                callback(done.result())

        future.add_done_callback(_done)

    def apply_async(
        self,
        func: Callable,
        args: tuple = (),
        kwds: dict | None = None,
        callback: Callable[[Any], None] | None = None,
        error_callback: Callable[[BaseException], None] | None = None,
    ) -> _AsyncResult:
        future = self._executor.submit(func, *args, **(kwds or {}))
        self._wrap_callback(future, callback, error_callback)
        return _AsyncResult(future)

    def map_async(
        self,
        func: Callable,
        iterable: Iterable,
        chunksize: int | None = None,
        callback: Callable[[Any], None] | None = None,
        error_callback: Callable[[BaseException], None] | None = None,
    ) -> _AsyncResult:
        # последовательное выполнение в одном рабочем потоке: так пул не
        # блокирует сам себя при max_workers=1
        future = self._executor.submit(lambda: [func(item) for item in iterable])
        self._wrap_callback(future, callback, error_callback)
        return _AsyncResult(future)

    def apply(self, func: Callable, args: tuple = (), kwds: dict | None = None) -> Any:
        return func(*args, **(kwds or {}))

    def map(self, func: Callable, iterable: Iterable, chunksize: int | None = None):
        return self._executor.map(func, iterable, chunksize=chunksize)

    def imap(
        self, func: Callable, iterable: Iterable, chunksize: int = 1
    ) -> Iterator:
        return self._executor.map(func, iterable, chunksize=chunksize)

    def imap_unordered(
        self, func: Callable, iterable: Iterable, chunksize: int = 1
    ) -> Iterator:
        return self._executor.map(func, iterable, chunksize=chunksize)

    def close(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)

    def terminate(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)

    def join(self) -> None:
        self._executor.shutdown(wait=True)

    def __enter__(self) -> "ThreadPool":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.terminate()


def configure_clearml_paths() -> None:
    """Переносит сессионный кеш ClearML из ``~/.clearml`` в каталог проекта."""
    try:
        from clearml.config.cache import SessionCache

        SessionCache.SESSION_CACHE_FOLDER = str(_SESSION_DIR)
    except Exception:  # noqa: BLE001 - ClearML может быть не установлен
        pass


def install() -> None:
    """Подменяет ``multiprocessing.pool.ThreadPool`` на реализацию без pipes."""
    _mp_pool.ThreadPool = ThreadPool  # type: ignore[attr-defined]
    configure_clearml_paths()


install()
