"""Installation-independent launchers for Codex and Claude Code."""
from __future__ import annotations

import argparse
import os
import secrets
import shutil
import subprocess
import sys
import threading
from pathlib import Path

from filelock import FileLock, Timeout

from .backend import Gateway
from .http import Server
from .protocol import CONTEXT, MODEL

STATE = Path(os.environ.get("MUSE_GATEWAY_HOME", Path.home() / ".config" / "muse-gateway"))


def local_token():
    STATE.mkdir(mode=0o700, parents=True, exist_ok=True)
    with FileLock(str(STATE / "token.lock")):
        token_path = STATE / "token"
        if not token_path.exists():
            fd = os.open(token_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                stream.write(secrets.token_urlsafe(32))
        return token_path.read_text(encoding="utf-8").strip()


def gateway_profiles(profiles):
    from muse_sdk.auth import CONFIG_DIR, list_profiles
    if profiles:
        return list(dict.fromkeys(profiles))
    named = [name for name, kind in list_profiles() if kind == "native"]
    if (Path(CONFIG_DIR) / "native.auth.bin").is_file():
        named.append(None)
    if not named:
        raise RuntimeError("No Muse profiles. Run muse-gateway login first.")
    return named


def codex_args(port):
    root = "model_providers.muse_gateway"
    return [
        "-c", 'model_provider="muse_gateway"',
        "-c", f'model="{MODEL}"',
        "-c", f'{root}.name="Muse Gateway"',
        "-c", f'{root}.base_url="http://127.0.0.1:{port}/v1"',
        "-c", f'{root}.env_key="MUSE_GATEWAY_TOKEN"',
        "-c", f'{root}.wire_api="responses"',
        "-c", f'{root}.requires_openai_auth=false',
        "-c", f'{root}.supports_websockets=false',
        "-c", f'model_context_window={CONTEXT}',
        "-c", "model_auto_compact_token_limit=1000000",
        "-c", 'model_reasoning_effort="high"',
    ]


def claude_env(port, token):
    return {"ANTHROPIC_BASE_URL": f"http://127.0.0.1:{port}",
            "ANTHROPIC_AUTH_TOKEN": token, "ANTHROPIC_MODEL": MODEL + "[1m]",
            "CLAUDE_CODE_MAX_CONTEXT_TOKENS": "1000000",
            "ANTHROPIC_CUSTOM_MODEL_OPTION": MODEL + "[1m]",
            "ANTHROPIC_CUSTOM_MODEL_OPTION_NAME": "Muse Spark 1.3",
            "ANTHROPIC_CUSTOM_MODEL_OPTION_SUPPORTED_CAPABILITIES": "effort,xhigh_effort,max_effort",
            "ANTHROPIC_DEFAULT_SONNET_MODEL": MODEL,
            "ANTHROPIC_DEFAULT_SONNET_MODEL_SUPPORTED_CAPABILITIES": "effort,xhigh_effort,max_effort",
            "ANTHROPIC_DEFAULT_OPUS_MODEL": MODEL,
            "ANTHROPIC_DEFAULT_OPUS_MODEL_SUPPORTED_CAPABILITIES": "effort,xhigh_effort,max_effort",
            "ANTHROPIC_DEFAULT_HAIKU_MODEL": MODEL,
            "ANTHROPIC_DEFAULT_HAIKU_MODEL_SUPPORTED_CAPABILITIES": "effort,xhigh_effort,max_effort",
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1"}


def serve(args, client=None):
    profiles = gateway_profiles(args.profile)
    STATE.mkdir(mode=0o700, parents=True, exist_ok=True)
    # One local process owns every profile's effort cache and native turns.
    # The gateway is intended to be run once per user.
    try:
        with FileLock(str(STATE / "gateway.lock"), timeout=0):
            gateway = Gateway(profiles)
            try:
                with Server(("127.0.0.1", args.port), local_token(), gateway) as server:
                    gateway.start_maintenance()
                    port = server.server_address[1]
                    if client is None:
                        print(f"Muse Gateway listening on http://127.0.0.1:{port}", flush=True)
                        try:
                            server.serve_forever()
                        except KeyboardInterrupt:
                            pass
                        return 0
                    runner = threading.Thread(target=server.serve_forever, daemon=True)
                    runner.start()
                    try:
                        env = os.environ.copy()
                        no_proxy = env.get("NO_PROXY", env.get("no_proxy", ""))
                        env["NO_PROXY"] = ",".join(filter(None, (no_proxy, "127.0.0.1", "localhost", "::1")))
                        executable = shutil.which(client)
                        if not executable:
                            raise RuntimeError(f"Install {client} before launching it.")
                        if client == "codex":
                            env["MUSE_GATEWAY_TOKEN"] = server.token
                            command = [executable, *codex_args(port), *args.client_args]
                        else:
                            env.pop("ANTHROPIC_API_KEY", None)
                            env.update(claude_env(port, server.token))
                            command = [executable, *args.client_args]
                        return subprocess.call(command, env=env)
                    finally:
                        server.shutdown()
                        runner.join()
            finally:
                gateway.close()
    except Timeout:
        raise RuntimeError("A Muse Gateway already owns this user's profiles. Stop it or use its existing API.")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="muse-gateway")
    sub = parser.add_subparsers(dest="command", required=True)
    login = sub.add_parser("login", help="Sign in to a Muse SDK profile")
    login.add_argument("--profile")
    sub.add_parser("profiles", help="List Muse SDK profiles")
    sub.add_parser("token", help="Print the local gateway token for client configuration")
    server = sub.add_parser("serve", help="Run the local compatibility server")
    server.add_argument("--port", type=int, default=8765)
    server.add_argument("--profile", action="append")
    setup = sub.add_parser("setup", help="Show configuration for an already-running gateway")
    setup.add_argument("client", choices=["codex", "claude"])
    setup.add_argument("--port", type=int, default=8765)
    for name in ("codex", "claude"):
        p = sub.add_parser(name, help=f"Launch {name} with a private local gateway")
        p.add_argument("--port", type=int, default=0)
        p.add_argument("--profile", action="append")
        p.add_argument("client_args", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    try:
        if args.command in ("login", "profiles"):
            from muse_sdk.cli import main as sdk_main
            command = ["auth", "login" if args.command == "login" else "profiles"]
            if args.command == "login" and args.profile:
                command.extend(["--profile", args.profile])
            return sdk_main(command)
        if args.command == "token":
            print(local_token())
            return 0
        if args.command == "setup":
            if args.client == "codex":
                print("Set MUSE_GATEWAY_TOKEN to the output of muse-gateway token and launch Codex with:")
                print("codex " + " ".join(f"'{arg}'" if "=" in arg else arg for arg in codex_args(args.port)))
            else:
                print("Set these environment variables before launching claude:")
                for key, value in claude_env(args.port, "<output of muse-gateway token>").items():
                    print(f"{key}={value}")
            return 0
        if args.command in ("codex", "claude"):
            if args.client_args[:1] == ["--"]:
                args.client_args = args.client_args[1:]
            return serve(args, args.command)
        return serve(args)
    except RuntimeError as error:
        parser.exit(1, f"muse-gateway: {error}\n")


if __name__ == "__main__":
    sys.exit(main())
