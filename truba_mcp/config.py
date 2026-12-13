"""Configuration: built-in TRUBA defaults <- JSON file <- environment <- CLI overrides.

Every knob lives in :data:`DEFAULTS`; ``truba-mcp config`` prints the effective
values and ``examples/config.example.jsonc`` documents each one.
"""

from __future__ import annotations

import copy
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

ENV_PREFIX = "TRUBA_MCP__"

DEFAULTS: Dict[str, Any] = {
    # Cluster-side user name. null = $USER locally, `id -un` over SSH.
    "user": None,
    "clusters": {
        "arf": {
            "enabled": True,
            "hosts": ["arf-ui1", "arf-ui2", "arf-ui3", "arf-ui4", "arf-ui5"],
            "transport": "auto",  # auto | local | ssh
            "user": None,
            # arf's job_submit plugin rejects jobs whose working dir is outside these.
            "workdir_prefixes": ["/arf/scratch/"],
            "default_workdir": "/arf/scratch/{user}",
            "exclude_nodes": [],
        },
        "cuda": {
            "enabled": True,
            "hosts": ["cuda-ui"],
            "transport": "auto",
            "user": None,
            "workdir_prefixes": [],
            "default_workdir": "/arf/scratch/{user}",
            "exclude_nodes": [],
        },
    },
    "ssh": {
        "binary": "ssh",
        "options": ["-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=accept-new"],
        "connect_timeout": 8,
        "control_master": True,  # reuse one connection per login node
        "control_persist": "10m",
        "control_path": "~/.ssh/truba-mcp-%C",
        "jump_host": None,
        "identity_file": None,
        "host_map": {},  # e.g. {"arf-ui1": "10.0.0.11"} when DNS is unavailable
    },
    "runner": {
        "max_parallel": 4,  # concurrent local commands
        "env": {"SLURM_TIME_FORMAT": "standard", "LC_ALL": "C"},
    },
    "timeouts": {"command": 30, "history": 120, "submit": 60},
    "cache": {
        "enabled": True,
        # seconds; 0 disables caching for that class of query
        "ttl": {"nodes": 20, "queue": 10, "limits": 120, "static": 900, "history": 180, "estimate": 30},
    },
    # First match wins. Keys: feature (node feature), node (regex on node name),
    # partition, gres_type.  The model must exist in gpu_catalog.
    "gpu_models": [
        {"feature": "H200", "model": "H200"},
        {"feature": "H100", "model": "H100"},
        {"feature": "A100", "model": "A100"},
        {"node": "^palamut\\d+$", "model": "A100"},
        {"node": "^akya\\d+$", "model": "V100"},
        {"node": "^barbun\\d+$", "model": "P100"},
    ],
    # speed = rough training throughput relative to the reference GPU (H100 = 1.0).
    "gpu_catalog": {
        "H200": {"mem_gb": 141, "speed": 1.0},
        "H100": {"mem_gb": 80, "speed": 1.0},
        "A100": {"mem_gb": 80, "speed": 0.6},
        "V100": {"mem_gb": 16, "speed": 0.33},
        "P100": {"mem_gb": 16, "speed": 0.07},
        "unknown": {"mem_gb": 0, "speed": 0.3},
    },
    # Rules enforced by TRUBA's job_submit plugin (verified with sbatch --test-only).
    "partition_rules": {
        "kolyoz-cuda": {"gpu_required": True, "cpus_per_gpu": 16},
        "akya-cuda": {"gpu_required": True, "cpus_per_gpu": 10},
        "barbun-cuda": {"gpu_required": True, "cpus_per_gpu": 20},
        "barbun": {"cores_per_node": [20, 40]},
        "orfoz": {"cores_per_node": [56, 112]},
        "hamsi": {"cores_per_node": [56]},
    },
    # Limits SLURM does not expose directly (running jobs counted across partitions).
    "limit_groups": [
        {"name": "arf-gpu", "cluster": "arf", "partitions": ["akya-cuda", "barbun-cuda"], "max_running_jobs": 8}
    ],
    "advisor": {
        "objective": "finish_soonest",  # finish_soonest | start_soonest | fastest_gpu
        "use_test_only": True,  # ask the scheduler itself (sbatch --test-only, submits nothing)
        "max_test_only_calls": 24,
        "time_sweep": True,  # also probe shorter walltimes to find backfill windows
        "time_sweep_minutes": [30, 60, 120, 240, 480, 720, 1440, 2880],
        "time_sweep_min_gain_minutes": 20,
        "unknown_wait_hours": 24,
        "default_cpus_per_gpu": 8,
        "reference_gpu": "H100",
        "prefer_partitions": [],
        "avoid_partitions": [],
        "exclude_partitions": [],
        "prefer_bonus_hours": 1.0,
        "avoid_penalty_hours": 6.0,
        "avoid_degraded_nodes": True,
        "min_speed": 0.0,
        "max_options": 6,
        "weights": {"wait": 1.0, "runtime": 1.0},
    },
    "bad_nodes": {
        "auto": True,  # learn broken nodes from your own job history
        "window_days": 7,
        "quick_fail_seconds": 180,
        "min_failures": 2,
        "min_fail_ratio": 0.6,
        "marker_file": "~/.cache/truba-mcp/bad_nodes.log",
    },
    "history": {"default_days": 7, "max_days": 90, "max_jobs": 3000},
    "efficiency": {
        "cpu_low": 0.5,
        "mem_low": 0.3,
        "time_low": 0.3,
        "gpu_low": 0.5,
        "mem_headroom": 1.25,
        "time_headroom": 1.3,
        "min_time_minutes": 10,
    },
    "script": {
        "shebang": "#!/bin/bash",
        "strict_mode": True,
        "conda_init": "/arf/sw/comp/python/miniconda3/etc/profile.d/conda.sh",
        "conda_env": None,
        "modules": [],
        "env": {"PYTHONUNBUFFERED": "1"},
        "omp_threads": "auto",  # auto | integer | null
        "gpu_sanity_check": "auto",  # auto | torch | nvidia-smi | false
        "gpu_monitor": False,
        "gpu_monitor_interval": 30,
        "gpu_monitor_dir": "~/.cache/truba-mcp/gpu",
        "output_pattern": "%x-%j.out",
        "array_output_pattern": "%x-%A_%a.out",
        "separate_stderr": False,
        "log_dir": "",
        "mail_user": None,
        "mail_type": "END,FAIL",
        "account": None,
        "qos": None,
        "requeue": False,
        "signal_seconds": 0,
        "hf_offline": False,
        "print_job_info": True,
        "preamble": [],
        "epilogue": [],
    },
    "permissions": {
        "allow_submit": False,
        "allow_cancel": False,
        "allow_write": False,
        "require_confirm": True,
        "write_prefixes": ["/arf/scratch/", "/arf/home/"],
        "read_prefixes": ["/arf/"],
    },
    "output": {
        "format": "text",  # text | json | both
        "structured_content": False,
        "max_rows": 40,
        "max_log_lines": 200,
        "max_chars": 60000,
    },
    "tools": {"disabled": []},
    "logging": {"level": "WARNING", "file": None},
}

_ENUMS = {
    "advisor.objective": ("finish_soonest", "start_soonest", "fastest_gpu"),
    "output.format": ("text", "json", "both"),
}


def default_config_path(env: Optional[Mapping[str, str]] = None) -> Path:
    env = os.environ if env is None else env
    if env.get("TRUBA_MCP_CONFIG"):
        return Path(env["TRUBA_MCP_CONFIG"]).expanduser()
    base = env.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / "truba-mcp" / "config.json"


def strip_json_comments(text: str) -> str:
    """Allow ``//`` and ``/* */`` comments plus trailing commas in the config file."""
    out: List[str] = []
    i, n = 0, len(text)
    in_string = False
    while i < n:
        ch = text[i]
        if in_string:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(text[i + 1])
                i += 1
            elif ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
            out.append(ch)
        elif text.startswith("//", i):
            while i < n and text[i] != "\n":
                i += 1
            continue
        elif text.startswith("/*", i):
            end = text.find("*/", i + 2)
            i = n if end < 0 else end + 2
            continue
        else:
            out.append(ch)
        i += 1
    return re.sub(r",(\s*[}\]])", r"\1", "".join(out))


def deep_merge(base: Dict[str, Any], extra: Mapping[str, Any]) -> Dict[str, Any]:
    """Recursively merge ``extra`` into ``base`` (dicts merge, everything else replaces)."""
    for key, value in extra.items():
        if isinstance(value, Mapping) and isinstance(base.get(key), dict):
            deep_merge(base[key], value)
        else:
            base[key] = copy.deepcopy(value)
    return base


def _coerce(text: str) -> Any:
    try:
        return json.loads(text)
    except ValueError:
        return text


class Config:
    """Effective configuration with dotted-path access (``cfg.get('advisor.objective')``)."""

    def __init__(self, data: Dict[str, Any], path: Optional[Path] = None, warnings: Optional[List[str]] = None):
        self.data = data
        self.path = path
        self.warnings: List[str] = warnings or []

    def get(self, dotted: str, default: Any = None) -> Any:
        node: Any = self.data
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def set(self, dotted: str, value: Any) -> None:
        node = self.data
        parts = dotted.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value

    def cluster_names(self) -> List[str]:
        return [name for name, c in self.data.get("clusters", {}).items() if c.get("enabled", True)]

    def cluster(self, name: str) -> Dict[str, Any]:
        return self.data["clusters"][name]

    def to_dict(self) -> Dict[str, Any]:
        return copy.deepcopy(self.data)


def _validate(data: Dict[str, Any], warnings: List[str]) -> None:
    for key in data:
        if key not in DEFAULTS:
            warnings.append("unknown config section %r (ignored)" % key)
    for section, defaults in DEFAULTS.items():
        if isinstance(defaults, dict) and section not in ("clusters", "partition_rules", "gpu_catalog"):
            current = data.get(section)
            if isinstance(current, dict):
                for key in current:
                    if key not in defaults:
                        warnings.append("unknown config key %s.%s (ignored)" % (section, key))
            elif current is not None:
                warnings.append("config section %r must be an object; using defaults" % section)
                data[section] = copy.deepcopy(defaults)
    cfg = Config(data)
    for dotted, allowed in _ENUMS.items():
        if cfg.get(dotted) not in allowed:
            warnings.append("%s=%r is invalid (allowed: %s); using default" % (dotted, cfg.get(dotted), ", ".join(allowed)))
            cfg.set(dotted, Config(DEFAULTS).get(dotted))
    for name, cluster in list(data.get("clusters", {}).items()):
        if not isinstance(cluster, dict) or not cluster.get("hosts"):
            warnings.append("cluster %r has no hosts; disabled" % name)
            data["clusters"][name] = dict(cluster or {}, enabled=False, hosts=[])
            continue
        template = DEFAULTS["clusters"]["cuda"]
        for key, value in template.items():
            cluster.setdefault(key, copy.deepcopy(value) if key != "hosts" else [])
        if cluster.get("transport") not in ("auto", "local", "ssh"):
            warnings.append("clusters.%s.transport invalid; using auto" % name)
            cluster["transport"] = "auto"
    for model in {rule.get("model") for rule in data.get("gpu_models", []) if isinstance(rule, dict)}:
        if model and model not in data.get("gpu_catalog", {}):
            warnings.append("gpu_models references %r which is missing from gpu_catalog" % model)


def load_config(
    path: Optional[str] = None,
    env: Optional[Mapping[str, str]] = None,
    overrides: Optional[Mapping[str, Any]] = None,
) -> Config:
    """Build the effective configuration.

    Precedence (lowest to highest): built-in defaults, JSON config file,
    ``TRUBA_MCP__section__key=value`` environment variables, ``overrides``.
    """
    env = os.environ if env is None else env
    warnings: List[str] = []
    data = copy.deepcopy(DEFAULTS)
    cfg_path = Path(path).expanduser() if path else default_config_path(env)
    loaded_path: Optional[Path] = None
    if cfg_path.exists():
        try:
            user_data = json.loads(strip_json_comments(cfg_path.read_text(encoding="utf-8")))
            if not isinstance(user_data, dict):
                raise ValueError("top level must be an object")
            deep_merge(data, user_data)
            loaded_path = cfg_path
        except (OSError, ValueError) as exc:
            warnings.append("could not read config %s: %s (using defaults)" % (cfg_path, exc))
    elif path:
        warnings.append("config file %s does not exist (using defaults)" % cfg_path)

    cfg = Config(data, loaded_path, warnings)
    for key, value in sorted(env.items()):
        if key.startswith(ENV_PREFIX) and len(key) > len(ENV_PREFIX):
            dotted = ".".join(part for part in key[len(ENV_PREFIX):].split("__") if part)
            cfg.set(_match_case(data, dotted), _coerce(value))
    aliases = {
        "TRUBA_MCP_USER": "user",
        "TRUBA_MCP_ALLOW_SUBMIT": "permissions.allow_submit",
        "TRUBA_MCP_ALLOW_CANCEL": "permissions.allow_cancel",
        "TRUBA_MCP_ALLOW_WRITE": "permissions.allow_write",
        "TRUBA_MCP_LOG_LEVEL": "logging.level",
        "TRUBA_MCP_LOG_FILE": "logging.file",
    }
    for env_key, dotted in aliases.items():
        if env.get(env_key) not in (None, ""):
            cfg.set(dotted, _coerce(env[env_key]))
    for dotted, value in (overrides or {}).items():
        cfg.set(dotted, value)
    _validate(data, warnings)
    return cfg


def _match_case(data: Dict[str, Any], dotted: str) -> str:
    """Env vars are often upper-case; map each path segment onto an existing key."""
    node: Any = data
    resolved: List[str] = []
    for part in dotted.split("."):
        choice = part
        if isinstance(node, dict):
            if part not in node:
                for key in node:
                    if key.lower() == part.lower():
                        choice = key
                        break
            node = node.get(choice)
        resolved.append(choice)
    return ".".join(resolved)
