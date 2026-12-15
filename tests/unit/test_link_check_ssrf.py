"""The link checker must connect only to vetted addresses."""

import asyncio
import socket
import ssl
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import httpx

import src.tools.link_check_tools as lc
from src.middleware.link_validation_middleware import _resolve_fragments
from src.tools import anchor_tools

_CONNECT_TCP = "httpcore._backends.auto.AutoBackend.connect_tcp"


def _dns_record(address, port, family=socket.AF_INET):
    sockaddr = (address, port) if family == socket.AF_INET else (address, port, 0, 0)
    return (family, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", sockaddr)


class TestPublicDestination(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.enterContext(patch.object(lc, "_cache", {}))

    async def test_blocks_literal_private_and_metadata_ips(self):
        urls = [
            "http://127.0.0.1/",
            "http://10.0.0.5/admin",
            "http://169.254.169.254/latest/meta-data/",
            "http://[::1]/",
            "http://[::ffff:127.0.0.1]/",
            "http://192.168.1.1/",
        ]
        with patch(_CONNECT_TCP) as connect:
            results = await lc._check_urls_async(urls, 1)

        assert [result.error for result in results] == [
            "Destination is not a public address"
        ] * len(urls)
        assert not any(result.valid or result.operational_failure for result in results)
        connect.assert_not_awaited()

    async def test_blocks_redirect_to_hostname_with_non_public_dns_answer(self):
        start = "http://example.test/guide"
        target = "http://www.example.test/guide"
        upstream = AsyncMock(
            return_value=httpx.Response(302, headers={"Location": target})
        )
        lookup = AsyncMock(
            side_effect=[
                [_dns_record("93.184.216.34", 80)],
                [_dns_record("93.184.216.35", 80), _dns_record("10.1.2.3", 80)],
            ]
        )
        with (
            patch.object(asyncio.get_running_loop(), "getaddrinfo", lookup),
            patch.object(httpx.AsyncHTTPTransport, "handle_async_request", upstream),
        ):
            (result,) = await lc._check_urls_async([start], 1)

        assert result.error == "Destination is not a public address"
        assert not result.operational_failure
        upstream.assert_awaited_once()
        assert upstream.await_args.args[0].url.host == "93.184.216.34"
        assert [call.args for call in lookup.await_args_list] == [
            ("example.test", 80),
            ("www.example.test", 80),
        ]

    async def test_tries_another_validated_address_on_connect_error(self):
        upstream = AsyncMock(
            side_effect=[httpx.ConnectError("refused"), httpx.Response(200)]
        )
        lookup = AsyncMock(
            return_value=[
                _dns_record("93.184.216.34", 443),
                _dns_record("93.184.216.35", 443),
            ]
        )
        with (
            patch.object(asyncio.get_running_loop(), "getaddrinfo", lookup),
            patch.object(httpx.AsyncHTTPTransport, "handle_async_request", upstream),
        ):
            (result,) = await lc._check_urls_async(["https://example.test/"], 1)

        assert result.valid
        lookup.assert_awaited_once()
        assert [call.args[0].url.host for call in upstream.await_args_list] == [
            "93.184.216.34",
            "93.184.216.35",
        ]

    async def test_failed_lookup_does_not_connect(self):
        lookup = AsyncMock(side_effect=socket.gaierror(socket.EAI_NONAME, "missing"))
        with (
            patch.object(asyncio.get_running_loop(), "getaddrinfo", lookup),
            patch.object(lc, "_resolver_is_healthy", return_value=True),
            patch(_CONNECT_TCP) as connect,
        ):
            (result,) = await lc._check_urls_async(["https://missing.test/"], 1)

        assert result.error == "Hostname does not exist"
        assert not result.operational_failure
        connect.assert_not_awaited()

    async def test_middleware_fragment_fetch_uses_a_validated_address(self):
        url = "https://docs.langchain.com/guide#example-1"
        upstream = AsyncMock(return_value=httpx.Response(200, text='<h2 id="example">'))
        lookup = AsyncMock(return_value=[_dns_record("93.184.216.34", 443)])
        with (
            patch.object(anchor_tools, "_page_ids", {}),
            patch.object(asyncio.get_running_loop(), "getaddrinfo", lookup),
            patch.object(httpx.AsyncHTTPTransport, "handle_async_request", upstream),
        ):
            result = await _resolve_fragments([url], 1)

        assert result == {url: "https://docs.langchain.com/guide#example"}
        upstream.assert_awaited_once()
        request = upstream.await_args.args[0]
        assert request.url.host == "93.184.216.34"
        assert request.headers["Host"] == "docs.langchain.com"

    async def test_pins_tcp_but_keeps_host_and_verified_tls_on_redirect_and_get(self):
        address = "2001:4860:4860::8888"
        start = "https://example.test:8443/guide"
        target = "https://www.example.test:8443/guide"
        redirect = f"302 Found\r\nLocation: {target}\r\n"
        streams = []
        for status in [redirect, "405 Method Not Allowed\r\n", redirect, "200 OK\r\n"]:
            stream = MagicMock()
            stream.start_tls = AsyncMock(return_value=stream)
            stream.get_extra_info.return_value = None
            stream.write = AsyncMock()
            stream.read = AsyncMock(
                return_value=f"HTTP/1.1 {status}Content-Length: 0\r\n\r\n".encode()
            )
            stream.aclose = AsyncMock()
            streams.append(stream)
        lookup = AsyncMock(return_value=[_dns_record(address, 8443, socket.AF_INET6)])
        with (
            patch.object(asyncio.get_running_loop(), "getaddrinfo", lookup),
            patch(_CONNECT_TCP, side_effect=streams) as connect,
            patch.dict("os.environ", {"HTTPS_PROXY": "http://proxy.invalid:3128"}),
        ):
            (result,) = await lc._check_urls_async([start], 1)

        assert result.valid
        assert result.final_url == target
        hosts = ["example.test", "www.example.test"] * 2
        assert [call.args for call in lookup.await_args_list] == [
            (host, 8443) for host in hosts
        ]
        assert [
            (call.kwargs["host"], call.kwargs["port"])
            for call in connect.await_args_list
        ] == [(address, 8443)] * 4
        for stream, host, method in zip(streams, hosts, ["HEAD", "HEAD", "GET", "GET"]):
            stream.start_tls.assert_awaited_once()
            tls = stream.start_tls.await_args.kwargs
            assert tls["server_hostname"] == host
            assert tls["ssl_context"].check_hostname
            assert tls["ssl_context"].verify_mode == ssl.CERT_REQUIRED
            sent = b"".join(call.args[0] for call in stream.write.await_args_list)
            assert sent.startswith(f"{method} /guide HTTP/1.1\r\n".encode())
            assert f"Host: {host}:8443\r\n".encode() in sent
            stream.aclose.assert_awaited_once()
