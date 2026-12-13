"""Dependency-free MCP server over stdio (newline-delimited JSON-RPC 2.0).

Speaks both protocol generations:
* 2024-11-05 ... 2025-11-25: ``initialize`` handshake;
* 2026-07-28: stateless requests carrying the protocol version in ``_meta``
  plus ``server/discover``.
"""

from __future__ import annotations

import json
import logging
import sys
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional

from . import __version__
from .config import Config
from .knowledge import SERVER_INSTRUCTIONS
from .runner import RunnerError
from .tools import Toolbox, ToolError

log = logging.getLogger("truba_mcp.server")

STATELESS_VERSIONS = ["2026-07-28"]
HANDSHAKE_VERSIONS = ["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"]
SUPPORTED_VERSIONS = STATELESS_VERSIONS + HANDSHAKE_VERSIONS
META_VERSION = "io.modelcontextprotocol/protocolVersion"
META_SERVER = "io.modelcontextprotocol/serverInfo"

SERVER_INFO = {"name": "truba-mcp", "title": "TRUBA HPC advisor", "version": __version__}
CAPABILITIES = {
    "tools": {"listChanged": False},
    "resources": {"subscribe": False, "listChanged": False},
    "prompts": {"listChanged": False},
}

RESOURCES = [
    {"uri": "truba://guide", "name": "guide", "title": "TRUBA usage guide and partition rules",
     "description": "How to use the clusters well: partition rules, limits and this server's workflow.",
     "mimeType": "text/markdown"},
    {"uri": "truba://status", "name": "status", "title": "Live cluster status",
     "description": "Same content as the truba_status tool.", "mimeType": "text/plain"},
    {"uri": "truba://config", "name": "config", "title": "Effective truba-mcp configuration",
     "description": "All settings after merging defaults, config file and environment.",
     "mimeType": "application/json"},
]

PROMPTS = [
    {"name": "plan_job", "title": "Plan a job on TRUBA",
     "description": "Find the best partition for a job and draft its sbatch script.",
     "arguments": [{"name": "job", "description": "What you want to run (GPUs, duration, command, how many runs).",
                    "required": True}]},
    {"name": "why_pending", "title": "Why are my jobs waiting?",
     "description": "Explain pending jobs and what would make them start sooner.", "arguments": []},
    {"name": "efficiency_review", "title": "Review my recent usage",
     "description": "Right-size walltime/memory and spot waste from past jobs.",
     "arguments": [{"name": "days", "description": "Look-back window in days (default 7).", "required": False}]},
]


class RpcError(Exception):
    def __init__(self, code: int, message: str, data: Any = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.data = data


class Server:
    def __init__(self, cfg: Config, toolbox: Optional[Toolbox] = None):
        self.cfg = cfg
        self.toolbox = toolbox or Toolbox(cfg)
        self._write_lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="truba-tool")
        self._out = sys.stdout

    # ------------------------------------------------------------------ transport
    def serve(self, stdin: Any = None, stdout: Any = None) -> int:
        stdin = stdin or sys.stdin
        self._out = stdout or sys.stdout
        log.info("truba-mcp %s serving on stdio", __version__)
        for raw in stdin:
            line = raw.strip()
            if not line:
                continue
            try:
                message = json.loads(line)
            except ValueError as exc:
                self._send({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error: %s" % exc}})
                continue
            if isinstance(message, list):
                for item in message:
                    self._dispatch(item)
            else:
                self._dispatch(message)
        self._pool.shutdown(wait=True)
        return 0

    def _send(self, payload: Dict[str, Any]) -> None:
        text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), default=str)
        with self._write_lock:
            self._out.write(text + "\n")
            self._out.flush()

    def _dispatch(self, message: Any) -> None:
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
            self._send({"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request"}})
            return
        if "method" not in message:
            return  # a response to something we never asked; ignore
        if "id" not in message:
            return  # notification (initialized, cancelled, ...): nothing to answer
        if message["method"] == "tools/call":
            self._pool.submit(self._answer, message)  # slow: keep the read loop free for pings
        else:
            self._answer(message)

    def _answer(self, message: Dict[str, Any]) -> None:
        req_id = message.get("id")
        try:
            result = self.handle(message.get("method"), message.get("params") or {})
            self._send({"jsonrpc": "2.0", "id": req_id, "result": result})
        except RpcError as exc:
            error: Dict[str, Any] = {"code": exc.code, "message": exc.message}
            if exc.data is not None:
                error["data"] = exc.data
            self._send({"jsonrpc": "2.0", "id": req_id, "error": error})
        except Exception as exc:  # never let a bug kill the session
            log.error("internal error in %s: %s\n%s", message.get("method"), exc, traceback.format_exc())
            self._send({"jsonrpc": "2.0", "id": req_id, "error": {"code": -32603, "message": "Internal error: %s" % exc}})

    # ------------------------------------------------------------------ protocol
    def handle(self, method: Any, params: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(params, dict):
            raise RpcError(-32602, "params must be an object")
        meta = params.get("_meta") if isinstance(params.get("_meta"), dict) else {}
        stateless = META_VERSION in meta
        if stateless and meta[META_VERSION] not in SUPPORTED_VERSIONS:
            raise RpcError(-32022, "Unsupported protocol version",
                           {"supported": SUPPORTED_VERSIONS, "requested": meta[META_VERSION]})
        if method == "initialize":
            requested = params.get("protocolVersion")
            version = requested if requested in HANDSHAKE_VERSIONS else HANDSHAKE_VERSIONS[0]
            return {"protocolVersion": version, "capabilities": CAPABILITIES, "serverInfo": SERVER_INFO,
                    "instructions": SERVER_INSTRUCTIONS}
        if method == "server/discover":
            return self._finish({"supportedVersions": SUPPORTED_VERSIONS, "capabilities": CAPABILITIES,
                                 "instructions": SERVER_INSTRUCTIONS, "ttlMs": 3600000, "cacheScope": "public"}, True)
        handlers = {
            "ping": lambda p: {},
            "tools/list": lambda p: self._cacheable({"tools": self.toolbox.specs()}, stateless),
            "tools/call": self._tools_call,
            "resources/list": lambda p: self._cacheable({"resources": RESOURCES}, stateless),
            "resources/templates/list": lambda p: self._cacheable({"resourceTemplates": []}, stateless),
            "resources/read": self._resources_read,
            "prompts/list": lambda p: self._cacheable({"prompts": PROMPTS}, stateless),
            "prompts/get": self._prompts_get,
            "logging/setLevel": lambda p: {},
        }
        if method not in handlers:
            raise RpcError(-32601, "Method not found: %s" % method)
        return self._finish(handlers[method](params), stateless)

    @staticmethod
    def _cacheable(result: Dict[str, Any], stateless: bool) -> Dict[str, Any]:
        if stateless:
            result.update({"ttlMs": 300000, "cacheScope": "private"})
        return result

    @staticmethod
    def _finish(result: Dict[str, Any], stateless: bool) -> Dict[str, Any]:
        if stateless:
            result.setdefault("resultType", "complete")
            result.setdefault("_meta", {})[META_SERVER] = SERVER_INFO
        return result

    def _tools_call(self, params: Dict[str, Any]) -> Dict[str, Any]:
        name = params.get("name")
        arguments = params.get("arguments") or {}
        if not isinstance(name, str) or name not in [t["name"] for t in self.toolbox._tools]:
            raise RpcError(-32602, "Unknown tool: %s" % name)
        if not isinstance(arguments, dict):
            raise RpcError(-32602, "arguments must be an object")
        try:
            text, data = self.toolbox.call(name, arguments)
        except (ToolError, RunnerError) as exc:
            return {"content": [{"type": "text", "text": str(exc)}], "isError": True}
        except Exception as exc:
            log.error("tool %s crashed: %s\n%s", name, exc, traceback.format_exc())
            return {"content": [{"type": "text", "text": "%s failed unexpectedly: %s: %s" % (
                name, type(exc).__name__, exc)}], "isError": True}
        return self.render(text, data)

    def render(self, text: str, data: Any) -> Dict[str, Any]:
        fmt = self.cfg.get("output.format", "text")
        if fmt == "json":
            body = json.dumps(data, ensure_ascii=False, indent=1, default=str)
        elif fmt == "both":
            body = "%s\n\n%s" % (text, json.dumps(data, ensure_ascii=False, default=str))
        else:
            body = text
        result: Dict[str, Any] = {"content": [{"type": "text", "text": body}], "isError": False}
        if self.cfg.get("output.structured_content", False) and isinstance(data, dict):
            result["structuredContent"] = json.loads(json.dumps(data, default=str))
        return result

    def _resources_read(self, params: Dict[str, Any]) -> Dict[str, Any]:
        uri = params.get("uri")
        if uri == "truba://guide":
            text, mime = self.guide(), "text/markdown"
        elif uri == "truba://status":
            try:
                text = self.toolbox.call("truba_status", {})[0]
            except (ToolError, RunnerError) as exc:
                text = "status unavailable: %s" % exc
            mime = "text/plain"
        elif uri == "truba://config":
            text, mime = json.dumps(self.cfg.to_dict(), indent=2, ensure_ascii=False), "application/json"
        else:
            raise RpcError(-32002, "Resource not found", {"uri": uri})
        return {"contents": [{"uri": uri, "mimeType": mime, "text": text}]}

    def guide(self) -> str:
        lines = ["# TRUBA guide (truba-mcp %s)" % __version__, "", SERVER_INSTRUCTIONS, "## Partition rules", ""]
        for part, rules in sorted((self.cfg.get("partition_rules") or {}).items()):
            bits = []
            if rules.get("gpu_required"):
                bits.append("GPU jobs only")
            if rules.get("cpus_per_gpu"):
                bits.append("exactly %d cores per GPU (`--gres=gpu:N --cpus-per-task=%d*N`)" % (
                    rules["cpus_per_gpu"], rules["cpus_per_gpu"]))
            if rules.get("cores_per_node"):
                bits.append("%s cores per node" % " or ".join(str(c) for c in rules["cores_per_node"]))
            lines.append("- `%s`: %s" % (part, "; ".join(bits)))
        lines += [
            "", "## Always", "",
            "- Give `--nodes`, `--time` (default is 2 minutes) and use `--gres=gpu:N` (not `--gpus`).",
            "- On arf, submit from a directory under `/arf/scratch/`.",
            "- Job-array indexes must be below MaxArraySize (100): map indexes to values in the script.",
            "- Dependencies do not work across clusters; both clusters share the `/arf` filesystem.",
            "- `debug` has no cores-per-GPU rule and a 4 h limit: good for short GPU jobs when akya-cuda is queued up.",
            "", "## GPU catalog (relative speed, memory)", "",
        ]
        for model, info in (self.cfg.get("gpu_catalog") or {}).items():
            if model != "unknown":
                lines.append("- %s: %s GB, speed x%s" % (model, info.get("mem_gb"), info.get("speed")))
        return "\n".join(lines) + "\n"

    def _prompts_get(self, params: Dict[str, Any]) -> Dict[str, Any]:
        name = params.get("name")
        args = params.get("arguments") or {}
        if name == "plan_job":
            if not args.get("job"):
                raise RpcError(-32602, "Missing required argument: job")
            text = ("I want to run this on TRUBA: %s\n\nCall truba_recommend with the matching resources (use count "
                    "for multiple runs), explain the top options and the trade-off in two or three sentences, then "
                    "draft the script with truba_script for the option you recommend. Do not submit anything; show "
                    "me the submit command." % args["job"])
        elif name == "why_pending":
            text = ("Call truba_queue and explain why each of my pending jobs is waiting and when it will likely "
                    "start. If a limit is the cause, call truba_limits and truba_recommend to suggest a concrete way "
                    "to get more work done in parallel. Do not cancel or submit anything.")
        elif name == "efficiency_review":
            text = ("Call truba_history with days=%s and summarise how efficiently I used the clusters: wasted "
                    "GPU-hours, jobs whose walltime or memory request is far too large, failure patterns and bad "
                    "nodes. Finish with at most five concrete changes to my sbatch scripts." % (args.get("days") or 7))
        else:
            raise RpcError(-32602, "Unknown prompt: %s" % name)
        prompt = next(p for p in PROMPTS if p["name"] == name)
        return {"description": prompt["description"],
                "messages": [{"role": "user", "content": {"type": "text", "text": text}}]}


def setup_logging(cfg: Config) -> None:
    level = getattr(logging, str(cfg.get("logging.level", "WARNING")).upper(), logging.WARNING)
    handlers: List[logging.Handler] = [logging.StreamHandler(sys.stderr)]  # stdout belongs to the protocol
    if cfg.get("logging.file"):
        try:
            import os
            handlers.append(logging.FileHandler(os.path.expanduser(str(cfg.get("logging.file")))))
        except OSError as exc:
            sys.stderr.write("truba-mcp: cannot open log file: %s\n" % exc)
    logging.basicConfig(level=level, handlers=handlers, format="%(asctime)s %(name)s %(levelname)s %(message)s")
