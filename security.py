"""Who may call an API that is meant to run on your own machine."""
import hmac
import ipaddress
from urllib.parse import urlsplit

LOCAL_NAMES = {"127.0.0.1", "localhost", "::1"}
DOC_PATHS = {"/docs", "/docs/oauth2-redirect", "/openapi.json", "/redoc"}


def is_local(address: str) -> bool:
    """True for a loopback IP address or the name localhost."""
    if address == "localhost":
        return True
    try:
        return ipaddress.ip_address(address).is_loopback
    except ValueError:
        return False


def refusal(path: str, headers, client_host: str, api_key: str, allowed_origins: list, allowed_hosts: list):
    """(status, reason) when a request must be refused, otherwise None."""
    try:
        host = headers.get("host", "")
        host_name = urlsplit(f"//{host}").hostname or ""
        origin = headers.get("origin")
        cross_origin = bool(origin) and origin not in allowed_origins and urlsplit(origin).netloc != host
    except ValueError:
        return 400, "Malformed Host or Origin header."

    if cross_origin:
        return 403, "Requests from other websites are refused. Add the site to ALLOWED_ORIGINS to permit it."
    if api_key:
        if path not in DOC_PATHS and not hmac.compare_digest(headers.get("x-api-key", "").encode(), api_key.encode()):
            return 401, "Missing or wrong X-API-Key header."
        return None
    if not is_local(client_host):
        return 403, "Set API_KEY to accept requests from other machines."
    # A website can point its own domain at 127.0.0.1; its name then shows up in the Host header.
    if host_name not in LOCAL_NAMES and host_name not in allowed_hosts:
        return 403, "Unknown Host header. Add the name to ALLOWED_HOSTS if it is yours."
    return None
