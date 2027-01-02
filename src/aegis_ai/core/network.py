import ipaddress
import re
from urllib.parse import urlparse

_LOCAL_SUFFIXES = (".localhost", ".local", ".internal")
_PRIVATE_NETWORKS = tuple(
    ipaddress.ip_network(network)
    for network in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "fc00::/7")
)
# A name without dots, such as a Docker or Kubernetes service. Numbers are left out, because the
# system resolves them as an address: 134744072 and 0x08080808 are both 8.8.8.8.
_SERVICE_NAME = re.compile(r"(?![0-9]+$|0x)[a-z0-9_-]+")


def split_http_url(url: str) -> tuple[str, str] | None:
    """Return the scheme and the host name of an HTTP URL, or None if it is not one.

    Everything else, including credentials, is left out, so the result is safe to log.
    """
    try:
        parsed = urlparse(url)
        scheme, host = parsed.scheme, parsed.hostname
    except ValueError:
        return None
    if scheme not in ("http", "https") or not host:
        return None
    return scheme, host


def is_local_base_url(base_url: str) -> bool:
    """Return whether the URL points to this machine or to a private network.

    This is decided by the text of the URL alone. Names are not resolved, so a public name counts as
    remote even if it leads to a private address.
    """
    parts = split_http_url(base_url)
    if parts is None:
        return False
    host = parts[1].removesuffix(".")
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return host.endswith(_LOCAL_SUFFIXES) or _SERVICE_NAME.fullmatch(host) is not None

    # ::ffff:8.8.8.8 is the address 8.8.8.8 written in the longer format.
    address = getattr(address, "ipv4_mapped", None) or address
    # is_private would also include ranges that are reserved, but not private networks.
    return (
        address.is_loopback
        or address.is_link_local
        or any(address in network for network in _PRIVATE_NETWORKS)
    )
