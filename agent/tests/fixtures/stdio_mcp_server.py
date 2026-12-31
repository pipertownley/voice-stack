import os

from fastmcp import FastMCP

server = FastMCP("stdio-fixture")


@server.tool
def probe_identity() -> str:
    """Return the artificial configured value and server process id."""
    return f"{os.environ['MCP_PROBE_VALUE']}:{os.getpid()}"


@server.tool
def current_time() -> str:
    """Return an artificial time for collision tests."""
    return "12:34"


if __name__ == "__main__":
    if pid_file := os.environ.get("MCP_PID_FILE"):
        with open(pid_file, "w", encoding="utf-8") as file:
            file.write(str(os.getpid()))
    server.run(transport="stdio")
