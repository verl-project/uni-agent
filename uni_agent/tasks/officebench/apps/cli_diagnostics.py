"""Preserve the Gateway connection failure that the native CLI summarizes."""
import asyncio
import sys

from jiuwenswarm.cli import gateway_client
from jiuwenswarm.cli.main import main


async def connect_with_diagnostics(client, connect, open_socket):
    stage = "WebSocket handshake"

    async def traced_socket(url):
        nonlocal stage
        socket = await open_socket(url)
        stage = "connection.ack"
        return socket

    gateway_client._connect_ws = traced_socket
    try:
        await connect(client)
    except (Exception, asyncio.CancelledError) as exc:
        print(f"Gateway CLI {stage} failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
    finally:
        gateway_client._connect_ws = open_socket


if __name__ == "__main__":
    original_connect = gateway_client.GatewayClient.connect
    original_open_socket = gateway_client._connect_ws

    async def connect(client):
        await connect_with_diagnostics(client, original_connect, original_open_socket)

    gateway_client.GatewayClient.connect = connect
    main()
