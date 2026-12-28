"""Windows Explorer actions for output paths validated by each route."""
import os
from ipaddress import ip_address
from pathlib import Path

from fastapi import Request


def _local_address(host: str):
    address = ip_address(host)
    return getattr(address, "ipv4_mapped", None) or address


def can_reveal_output(request: Request | None) -> bool:
    if os.name != "nt" or request is None or not request.client:
        return False
    if "x-forwarded-for" in request.headers or "forwarded" in request.headers:
        return False
    try:
        peer = _local_address(request.client.host)
        server = request.scope.get("server")
        return peer.is_loopback or bool(server and server[0] and peer == _local_address(server[0]))
    except ValueError:
        return False


def reveal_in_explorer(target: Path) -> None:
    explorer = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "explorer.exe"
    os.startfile(str(explorer), arguments=f'/select,"{target}"')


def open_in_explorer(target: Path) -> None:
    os.startfile(str(target))
