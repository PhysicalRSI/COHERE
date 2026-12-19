"""Outbound HTTP proxy for isolated writer processes.

The writer may access public hosts. AGY is limited to the endpoints required by its CLI.
Name resolution uses DNS over HTTPS and the proxy connects to a validated address.
"""
from __future__ import annotations

import asyncio
import contextlib
import ipaddress
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
import urllib.request

PYTHON = "/usr/bin/python3" if os.path.exists("/usr/bin/python3") else sys.executable   # runs FORWARD inside
PORT = 18080                                 # the proxy inside the sandbox (its own loopback)
WEB_PORTS = (443, 80)
DOH = ("https://223.5.5.5/resolve?name={}&type=1", "https://1.12.12.12/dns-query?name={}&type=A",
       "https://1.1.1.1/dns-query?name={}&type=A")       # JSON answers, by address: no name to resolve first
TTL_S = 60.0                                 # an answer kept this long
# inside the sandbox: 127.0.0.1:<port> -> unix socket <path> (the egress proxy), then run the command
FORWARD = """import socket, subprocess, sys, threading
port, path = int(sys.argv[1]), sys.argv[2]
def pipe(a, b):
    try:
        while d := a.recv(65536): b.sendall(d)
    except OSError: pass
    for x in (a, b):
        try: x.shutdown(socket.SHUT_RDWR)
        except OSError: pass
def serve(listener):
    while True:
        c, u = listener.accept()[0], socket.socket(socket.AF_UNIX)
        try: u.connect(path)
        except OSError: c.close(); continue
        for a, b in ((c, u), (u, c)): threading.Thread(target=pipe, args=(a, b), daemon=True).start()
threading.Thread(target=serve, args=(socket.create_server(("127.0.0.1", port)),), daemon=True).start()
sys.exit(subprocess.call(sys.argv[3:]))
"""
_answers = {}                                # host -> (when, its addresses)


def proxy_env():
    """A sandbox's proxy variables: FORWARD's port (no credential: the egress proxy needs none); its own loopback
    direct."""
    proxy, direct = f"http://127.0.0.1:{PORT}", "localhost,127.0.0.1"
    return {"HTTPS_PROXY": proxy, "https_proxy": proxy, "HTTP_PROXY": proxy, "http_proxy": proxy,
            "NO_PROXY": direct, "no_proxy": direct}


def resolve(host):
    """``host``'s IPv4 addresses from the first DoH resolver that answers -> list ([]: none)."""
    if (hit := _answers.get(host)) and time.monotonic() - hit[0] < TTL_S:
        return hit[1]
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for url in DOH:
        try:
            with opener.open(urllib.request.Request(url.format(host), headers={"accept": "application/dns-json"}),
                             timeout=5) as answer:
                found = [a["data"] for a in json.load(answer).get("Answer") or () if a.get("type") == 1]
        except (OSError, ValueError, KeyError, TypeError):
            continue
        _answers[host] = (time.monotonic(), found)
        return found
    return []


def public(host, port):
    """The address to connect to for ``host``:``port`` on the public web, or None: refused (a port but 443 / 80, an IP
    literal, no answer, or an address that is not public: loopback, private, link-local, CGNAT, fake-ip, ...)."""
    try:
        ipaddress.ip_address(host.strip("[]"))
        return None
    except ValueError:
        pass
    found = resolve(host.lower()) if port in WEB_PORTS and host else []
    return found[0] if found and all(ipaddress.ip_address(a).is_global for a in found) else None


class Egress:
    """The HTTP CONNECT proxy: the ``allowed`` "host:port" pairs exactly and, with ``web``, the public web
    (``public``); the rest refused (``on_refuse(request line)``)."""

    def __init__(self, allowed, on_refuse, web=False):
        self.allowed, self.on_refuse, self.web = {a.lower() for a in allowed}, on_refuse, web

    async def handle(self, reader, writer):
        try:
            head = (await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 30)).decode("latin-1")
            line = head.split("\r\n", 1)[0]
            parts = line.split(" ")
            host, _, port = parts[1].rpartition(":") if len(parts) == 3 and parts[0] == "CONNECT" else ("", "", "")
            target = None if not port.isdigit() else host if parts[1].lower() in self.allowed else \
                await asyncio.to_thread(public, host, int(port)) if self.web else None
            if target is None:
                self.on_refuse(line[:200])
                writer.write(b"HTTP/1.1 403 Forbidden\r\n\r\n")
                return
            up_reader, up_writer = await asyncio.open_connection(target, int(port))
            writer.write(b"HTTP/1.1 200 Connection Established\r\n\r\n")
            await asyncio.gather(self.pipe(reader, up_writer), self.pipe(up_reader, writer))
        except (OSError, ValueError, asyncio.IncompleteReadError, asyncio.LimitOverrunError, asyncio.TimeoutError):
            pass
        finally:
            writer.close()

    @staticmethod
    async def pipe(reader, writer):
        try:
            while data := await reader.read(65536):
                writer.write(data)
                await writer.drain()
        except OSError:
            pass
        finally:
            writer.close()


@contextlib.asynccontextmanager
async def serve(on_refuse):
    """The public-web proxy on a unix socket of its own while the block runs -> the socket's path (a short one: a
    unix socket's path has at most 107 bytes)."""
    d = Path(tempfile.mkdtemp(prefix="cohere-egress-"))
    server = await asyncio.start_unix_server(Egress((), on_refuse, web=True).handle, d / "egress.sock")
    try:
        yield d / "egress.sock"
    finally:
        server.close()
        shutil.rmtree(d, ignore_errors=True)
