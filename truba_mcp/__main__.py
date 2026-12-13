"""Command line entry point: MCP stdio server by default, plus terminal shortcuts."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Dict, List, Optional

from . import __version__
from .config import default_config_path, load_config
from .runner import RunnerError
from .server import Server, setup_logging
from .tools import Toolbox, ToolError

CONFIG_TEMPLATE = """\
// truba-mcp configuration. Only keep what you change; everything else uses the built-in defaults.
// Full reference: examples/config.example.jsonc in the repository, or `truba-mcp config`.
{
  // "user": "your_truba_username",          // only if it differs from the local user
  "clusters": {
    "arf":  { "exclude_nodes": [] },
    "cuda": { "exclude_nodes": [] }          // e.g. ["kolyoz31"]
  },
  "advisor": {
    "objective": "finish_soonest",           // finish_soonest | start_soonest | fastest_gpu
    "prefer_partitions": [],
    "avoid_partitions": []
  },
  "script": {
    "conda_env": null                        // default conda env for generated scripts
  },
  "permissions": {
    "allow_submit": false,                   // true enables the truba_submit tool
    "allow_cancel": false,                   // true enables the truba_cancel tool
    "allow_write": false                     // true lets truba_script save files
  }
}
"""

EPILOG = """\
commands:
  serve                 run the MCP server on stdio (default)
  doctor                check connectivity to every cluster
  tools                 list the MCP tools
  config [--init]       print the effective config / create a starter config file
  call TOOL [k=v ...]   call a tool from the terminal, e.g.
                        truba-mcp call truba_recommend gpus=1 time=4h count=8
  <tool> [k=v ...]      shortcut without the truba_ prefix: truba-mcp free kind=gpu

values are parsed as JSON when possible (true, 3, ["H100","H200"]); comma lists work for arrays.
"""


def _coerce(value: str, schema: Dict[str, Any]) -> Any:
    kind = schema.get("type")
    kinds = kind if isinstance(kind, list) else [kind]
    if "array" in kinds:
        try:
            parsed = json.loads(value)
            return parsed if isinstance(parsed, list) else [parsed]
        except ValueError:
            return [item for item in value.split(",") if item]
    if "string" in kinds and not ({"number", "integer", "boolean"} & set(kinds)):
        return value
    try:
        return json.loads(value)
    except ValueError:
        return value


def parse_kv(pairs: List[str], schema: Dict[str, Any]) -> Dict[str, Any]:
    props = schema.get("properties", {})
    args: Dict[str, Any] = {}
    for pair in pairs:
        if "=" not in pair:
            raise ToolError("arguments must be key=value (got %r)" % pair)
        key, value = pair.split("=", 1)
        key = key.lstrip("-").replace("-", "_")
        args[key] = _coerce(value, props.get(key, {}))
    return args


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="truba-mcp", description="MCP server that finds the best way to use TRUBA's SLURM clusters.",
        epilog=EPILOG, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", help="config file (default: $TRUBA_MCP_CONFIG or %s)" % default_config_path())
    parser.add_argument("--set", action="append", default=[], metavar="section.key=value",
                        help="override a config value (repeatable)")
    parser.add_argument("--json", action="store_true", help="print structured JSON instead of text")
    parser.add_argument("--version", action="version", version="truba-mcp %s" % __version__)
    parser.add_argument("command", nargs="?", default="serve")
    parser.add_argument("rest", nargs=argparse.REMAINDER)
    ns = parser.parse_args(argv)

    if "--json" in ns.rest:
        ns.rest.remove("--json")
        ns.json = True
    overrides: Dict[str, Any] = {}
    for item in ns.set:
        if "=" not in item:
            parser.error("--set expects section.key=value")
        key, value = item.split("=", 1)
        try:
            overrides[key] = json.loads(value)
        except ValueError:
            overrides[key] = value
    cfg = load_config(ns.config, overrides=overrides)
    setup_logging(cfg)

    if ns.command == "serve":
        for warning in cfg.warnings:
            sys.stderr.write("truba-mcp: config warning: %s\n" % warning)
        return Server(cfg).serve()

    if ns.command == "config" and "--init" in ns.rest:
        path = default_config_path() if not ns.config else __import__("pathlib").Path(ns.config).expanduser()
        if path.exists():
            print("%s already exists; not overwriting." % path)
            return 1
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(CONFIG_TEMPLATE, encoding="utf-8")
        print("Wrote %s" % path)
        return 0

    toolbox = Toolbox(cfg)
    try:
        if ns.command == "tools" and ns.json:
            print(json.dumps(toolbox.specs(), indent=2, ensure_ascii=False))
            return 0
        if ns.command == "tools":
            for spec in toolbox.specs():
                parts = spec["description"].split(". ")
                first = parts[0] if len(parts[0]) > 30 or len(parts) < 2 else ". ".join(parts[:2])
                print("%-16s %s." % (spec["name"], first.rstrip(".")))
            return 0
        if ns.command == "doctor":
            text, data = toolbox.doctor()
            print(json.dumps(data, indent=2, default=str) if ns.json else text)
            return 0 if data.get("ok") else 1
        rest = list(ns.rest)
        if ns.command == "call":
            if not rest:
                parser.error("call needs a tool name")
            name, rest = rest[0], rest[1:]
        else:
            name = ns.command if ns.command.startswith("truba_") else "truba_" + ns.command.replace("-", "_")
        spec = next((t for t in toolbox._tools if t["name"] == name), None)
        if spec is None:
            parser.error("unknown command or tool %r (see `truba-mcp tools`)" % ns.command)
        text, data = toolbox.call(name, parse_kv(rest, spec["inputSchema"]))
        print(json.dumps(data, indent=2, ensure_ascii=False, default=str) if ns.json else text)
        return 0
    except (ToolError, RunnerError) as exc:
        sys.stderr.write("error: %s\n" % exc)
        return 2
    except BrokenPipeError:
        return 0


if __name__ == "__main__":
    sys.exit(main())
