"""Bounded direct HTTP fetcher for URL ingestion.

The project does not depend on a paid scraping proxy. Every redirect target is
validated to prevent the ingestion endpoint from reaching local/private hosts.
"""

import ipaddress
import socket
from urllib.parse import urljoin, urlparse

import httpx

_ALLOWED_SCHEMES = {"http", "https"}
_REDIRECT_CODES = {301, 302, 303, 307, 308}
_MAX_REDIRECTS = 5
_MAX_RESPONSE_BYTES = 20 * 1024 * 1024


def _validate_public_url(url: str) -> None:
    parsed = urlparse(url)
    if parsed.scheme.casefold() not in _ALLOWED_SCHEMES or not parsed.hostname:
        raise ValueError("Only absolute HTTP(S) URLs are supported")
    if parsed.username or parsed.password:
        raise ValueError("URLs containing credentials are not supported")

    try:
        addresses = {
            item[4][0]
            for item in socket.getaddrinfo(
                parsed.hostname,
                parsed.port or (443 if parsed.scheme == "https" else 80),
                type=socket.SOCK_STREAM,
            )
        }
    except socket.gaierror as exc:
        raise ValueError("URL hostname could not be resolved") from exc

    if not addresses:
        raise ValueError("URL hostname did not resolve to an address")
    for address in addresses:
        ip = ipaddress.ip_address(address)
        if not ip.is_global:
            raise ValueError("Private, loopback, and link-local URLs are blocked")


def fetch_web_content(url: str) -> bytes:
    """Fetch one public page with strict redirect, timeout, and size limits."""

    current_url = url
    timeout = httpx.Timeout(30.0, connect=10.0)
    headers = {"User-Agent": "LocalRAGIngestion/1.0"}

    with httpx.Client(timeout=timeout, headers=headers, follow_redirects=False) as client:
        for redirect_count in range(_MAX_REDIRECTS + 1):
            _validate_public_url(current_url)
            with client.stream("GET", current_url) as response:
                if response.status_code in _REDIRECT_CODES:
                    location = response.headers.get("location")
                    if not location or redirect_count >= _MAX_REDIRECTS:
                        raise ValueError("URL exceeded the redirect limit")
                    current_url = urljoin(current_url, location)
                    continue

                response.raise_for_status()
                content = bytearray()
                for block in response.iter_bytes():
                    content.extend(block)
                    if len(content) > _MAX_RESPONSE_BYTES:
                        raise ValueError("Downloaded page exceeds the 20 MiB limit")
                return bytes(content)

    raise ValueError("URL could not be fetched")
