"""What a stdio upstream server inherits from Quiver's environment.

The MCP SDK starts stdio servers with a minimal environment (HOME, PATH, SHELL, TERM, USER,
LOGNAME; their Windows equivalents) so that secrets in the parent's environment don't leak
into every server. That also strips how the machine reaches the network: behind a proxy, or
with a private certificate authority, ``npx``/``uvx`` then hang or fail at the registry.

Quiver adds back the variables that describe *how to reach the network and run programs*,
by widely shared convention (curl, Python requests/pip, Node/npm, git), and never
credentials or tokens:

* proxies: ``HTTP_PROXY HTTPS_PROXY ALL_PROXY NO_PROXY`` (and lowercase), ``npm_config_*proxy``;
* certificate authorities: ``SSL_CERT_FILE SSL_CERT_DIR REQUESTS_CA_BUNDLE CURL_CA_BUNDLE
  NODE_EXTRA_CA_CERTS NODE_USE_SYSTEM_CA PIP_CERT GIT_SSL_CAINFO npm_config_cafile``;
* package registries: ``npm_config_registry PIP_INDEX_URL PIP_EXTRA_INDEX_URL UV_INDEX_URL``;
* runtime basics: ``TMPDIR TMP TEMP LANG LC_ALL LC_CTYPE TZ``.

A proxy URL may itself carry a password (``http://user:pass@proxy``); it is passed because
the server cannot reach the network without it, exactly as every other program the user runs
gets it. Per server, ``inherit_env`` changes this:

* not set: the SDK's minimal set plus the network set above (the default);
* ``false``: the SDK's minimal set only;
* ``[NAME, ...]``: the default plus these names;
* ``true``: Quiver's whole environment (secrets included; only for servers you trust).

A server's own ``env:`` entries always apply on top.
"""

from __future__ import annotations

import os
from typing import Any

NETWORK_ENV = (
    "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY", "FTP_PROXY",
    "http_proxy", "https_proxy", "all_proxy", "no_proxy", "ftp_proxy",
    "npm_config_proxy", "npm_config_https_proxy", "npm_config_noproxy",
    "NPM_CONFIG_PROXY", "NPM_CONFIG_HTTPS_PROXY", "NPM_CONFIG_NOPROXY",
    "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE", "NODE_EXTRA_CA_CERTS",
    "NODE_USE_SYSTEM_CA", "PIP_CERT", "GIT_SSL_CAINFO", "npm_config_cafile", "NPM_CONFIG_CAFILE",
    "npm_config_registry", "NPM_CONFIG_REGISTRY", "PIP_INDEX_URL", "PIP_EXTRA_INDEX_URL", "UV_INDEX_URL",
    "TMPDIR", "TMP", "TEMP", "LANG", "LC_ALL", "LC_CTYPE", "TZ",
)


def server_environment(env: dict[str, str], inherit: bool | list[str] | None,
                       source: dict[str, str] | None = None) -> dict[str, str]:
    """The variables to give a stdio server on top of the SDK's minimal set (which the SDK
    adds itself). ``env`` is the server's own ``env:`` from the config."""
    source = dict(os.environ if source is None else source)
    if inherit is True:
        names: Any = source.keys()
    elif inherit is False:
        names = ()
    else:
        names = (*NETWORK_ENV, *(inherit or ()))
    out = {n: source[n] for n in names if n in source and not source[n].startswith("()")}  # no shell functions
    out.update(env)
    return out
