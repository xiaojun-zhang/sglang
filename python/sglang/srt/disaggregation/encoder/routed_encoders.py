"""Match the encoders an external router names for a request against the
encoder URLs a language-only server dispatches to."""

from __future__ import annotations

import ipaddress
import logging
import math
import socket
import threading
import time
from typing import (
    Callable,
    Dict,
    FrozenSet,
    Iterable,
    List,
    Optional,
    Sequence,
    Tuple,
)
from urllib.parse import urlsplit

from sglang.srt.utils.network import NetworkAddress

logger = logging.getLogger(__name__)

_DEFAULT_PORTS = {"http": 80, "https": 443}
_UNMATCHED_WARNING_INTERVAL_S = 30.0

_Endpoint = Tuple[str, int]


def _canonical_host(host: str) -> str:
    try:
        return ipaddress.ip_address(host).compressed
    except ValueError:
        return host.lower().rstrip(".")


def _is_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False


def _encoder_endpoint(address: str) -> Optional[_Endpoint]:
    """The ``(host, port)`` an encoder URL or ``host:port`` names, with an IP
    in compressed form and a name in lower case; None when it names none."""
    address = address.strip()
    try:
        if "://" in address:
            parts = urlsplit(address)
            host = parts.hostname
            port = parts.port or _DEFAULT_PORTS.get(parts.scheme)
        else:
            parsed = NetworkAddress.parse(address)
            host, port = parsed.host, parsed.port
    except ValueError:
        return None
    if not host or port is None:
        return None
    return _canonical_host(host), port


def _host_names(endpoints: Iterable[_Endpoint]) -> List[str]:
    """The host names, not IPs, of ``endpoints``, sorted and without repeats."""
    return sorted({host for host, _ in endpoints if not _is_ip(host)})


def _start_daemon_thread(target: Callable[[], None]) -> None:
    threading.Thread(target=target, daemon=True, name="RoutedEncoderResolve").start()


class RoutedEncoderSelector:
    """Selects the registered encoder URLs a router named for a request.

    A router names an encoder by an address it reaches it at, usually its IP,
    while ``--encoder-urls`` can name the same encoder by host name. Host names
    are resolved off the request path, at most once per ``resolve_interval_s``:
    by ``resolve_in_background``, and when a hint matches no registered URL. A
    hint that starts a resolution matches nothing for its own request.
    """

    def __init__(
        self,
        *,
        resolve_interval_s: float = 5.0,
        run_in_background: Callable[[Callable[[], None]], None] = (
            _start_daemon_thread
        ),
    ):
        self._resolve_interval_s = resolve_interval_s
        self._run_in_background = run_in_background
        self._lock = threading.Lock()
        # Host name -> its IPs. The resolver replaces the dict as a whole.
        self._resolved: Dict[str, FrozenSet[str]] = {}
        self._resolving = False
        self._last_resolve = -math.inf
        self._last_warning = -math.inf

    def resolve_in_background(self, registered: Sequence[str]) -> None:
        """Start resolving the host names of the ``registered`` encoder URLs,
        so that the first hint naming one of those encoders by IP matches."""
        names = _host_names(
            endpoint
            for endpoint in map(_encoder_endpoint, registered)
            if endpoint is not None
        )
        with self._lock:
            resolve = self._claim_resolve(names=names, now=time.monotonic())
        if resolve:
            self._run_in_background(lambda: self._resolve(names))

    def select(self, *, hints: Sequence[str], registered: Sequence[str]) -> List[str]:
        """The URLs of ``registered`` that ``hints`` name, in hint order and
        without repeats; empty when the hints name none of them."""
        urls_by_endpoint: Dict[_Endpoint, str] = {}
        for url in registered:
            endpoint = _encoder_endpoint(url)
            if endpoint is not None:
                urls_by_endpoint.setdefault(endpoint, url)

        selected: List[str] = []
        unmatched: List[str] = []
        for hint in hints:
            url = self._match(
                endpoint=_encoder_endpoint(hint), urls_by_endpoint=urls_by_endpoint
            )
            if url is None:
                unmatched.append(hint)
            elif url not in selected:
                selected.append(url)

        if unmatched:
            self._on_unmatched(unmatched=unmatched, urls_by_endpoint=urls_by_endpoint)
        return selected

    def _match(
        self, *, endpoint: Optional[_Endpoint], urls_by_endpoint: Dict[_Endpoint, str]
    ) -> Optional[str]:
        if endpoint is None:
            return None
        url = urls_by_endpoint.get(endpoint)
        if url is not None:
            return url
        host, port = endpoint
        resolved = self._resolved
        for (name, name_port), url in urls_by_endpoint.items():
            if name_port == port and host in resolved.get(name, ()):
                return url
        return None

    def _on_unmatched(
        self, *, unmatched: List[str], urls_by_endpoint: Dict[_Endpoint, str]
    ) -> None:
        names = _host_names(urls_by_endpoint)
        now = time.monotonic()
        with self._lock:
            resolve = self._claim_resolve(names=names, now=now)
            warn = now - self._last_warning >= _UNMATCHED_WARNING_INTERVAL_S
            if warn:
                self._last_warning = now

        if warn:
            logger.warning(
                "Routed encoder hints %s name no registered encoder of %s%s",
                unmatched,
                list(urls_by_endpoint.values()),
                "; resolving the encoder host names" if resolve else "",
            )
        if resolve:
            self._run_in_background(lambda: self._resolve(names))

    def _claim_resolve(self, *, names: List[str], now: float) -> bool:
        """Whether a resolution of ``names`` starts now, which the caller then
        runs. The caller holds ``self._lock``."""
        if not names or self._resolving:
            return False
        if now - self._last_resolve < self._resolve_interval_s:
            return False
        self._resolving = True
        self._last_resolve = now
        return True

    def _resolve(self, names: List[str]) -> None:
        try:
            resolved = {}
            for name in names:
                try:
                    infos = socket.getaddrinfo(name, None, type=socket.SOCK_STREAM)
                except OSError as e:
                    logger.warning("Cannot resolve encoder host %s: %s", name, e)
                    # Keep the last addresses through a transient failure.
                    if name in self._resolved:
                        resolved[name] = self._resolved[name]
                    continue
                resolved[name] = frozenset(
                    _canonical_host(info[4][0]) for info in infos
                )
            self._resolved = resolved
        finally:
            with self._lock:
                self._resolving = False
