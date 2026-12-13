"""SLURM data layer: text parsers (Slurm 23.02 has no JSON output on TRUBA) and
a facade that fetches a consistent view of each cluster in one round trip."""

from __future__ import annotations

import datetime as _dt
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .config import Config
from .runner import Cmd, CmdResult, Runner, RunnerError
from .util import (NULLISH, expand_hostlist, natural_key, parse_duration, parse_gres_gpus,
                   parse_mem_mb, parse_time, parse_tres, tres_int)

SEP = "\x1f"
_KEY_RE = re.compile(r"(?:^|\s)([A-Za-z][A-Za-z0-9_:/]*)=")

BAD_NODE_FLAGS = {
    "DOWN", "DRAIN", "DRAINING", "DRAINED", "NOT_RESPONDING", "FAIL", "FAILING", "MAINT", "RESERVED",
    "POWERED_DOWN", "POWERING_DOWN", "POWER_DOWN", "POWERING_UP", "REBOOT_REQUESTED", "REBOOT_ISSUED",
    "INVALID_REG", "FUTURE", "UNKNOWN", "INVAL", "BLOCKED", "PERFCTRS", "NPC",
}
RUNNABLE_BASE = {"IDLE", "MIXED", "ALLOCATED", "COMPLETING"}


# --------------------------------------------------------------------------- parsers
def parse_kv_line(line: str) -> Dict[str, str]:
    """Parse a ``scontrol show ... -o`` record; values may contain spaces."""
    result: Dict[str, str] = {}
    matches = list(_KEY_RE.finditer(line))
    for idx, match in enumerate(matches):
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(line)
        result.setdefault(match.group(1), line[match.end():end].strip())
    return result


def _int(text: Optional[str], default: int = 0) -> int:
    try:
        return int(float(text)) if text not in (None, "") else default
    except (TypeError, ValueError):
        return default


def _float(text: Optional[str], default: float = 0.0) -> float:
    try:
        return float(text) if text not in (None, "") else default
    except (TypeError, ValueError):
        return default


class Node:
    def __init__(self, kv: Dict[str, str], cluster: str = ""):
        self.cluster = cluster
        self.name = kv.get("NodeName", "?")
        raw_state = kv.get("State", "UNKNOWN")
        parts = [p for p in re.split(r"[+]", raw_state) if p]
        base = re.sub(r"[^A-Z_]", "", parts[0].upper()) if parts else "UNKNOWN"
        self.state = base
        self.flags = {re.sub(r"[^A-Z_]", "", p.upper()) for p in parts[1:]}
        if raw_state.endswith("*"):
            self.flags.add("NOT_RESPONDING")
        self.raw_state = raw_state
        self.cpus = _int(kv.get("CPUEfctv") or kv.get("CPUTot"))
        self.cpus_alloc = _int(kv.get("CPUAlloc"))
        self.cpu_load = _float(kv.get("CPULoad"), -1.0)
        self.mem_mb = _float(kv.get("RealMemory"))
        self.mem_alloc_mb = _float(kv.get("AllocMem"))
        self.mem_free_os_mb = _float(kv.get("FreeMem"), -1.0)
        self.gres = parse_gres_gpus(kv.get("Gres"))
        self.gpus = sum(self.gres.values())
        used = kv.get("GresUsed")
        if used is not None:
            self.gpus_used = sum(parse_gres_gpus(used).values())
        else:
            self.gpus_used = tres_int(parse_tres(kv.get("AllocTRES")), "gres/gpu")
        self.features = [f for f in (kv.get("ActiveFeatures") or kv.get("AvailableFeatures") or "").split(",")
                         if f and f not in NULLISH]
        self.partitions = [p for p in kv.get("Partitions", "").split(",") if p]
        self.reason = re.sub(r"\s*\[[^\]]*\]\s*$", "", kv.get("Reason", "")).strip()
        self.weight = _int(kv.get("Weight"), 1)
        self.gpu_model = ""
        self.degraded = False
        self.excluded = ""  # non-empty = reason this node is skipped by the advisor

    @property
    def in_service(self) -> bool:
        return self.state in RUNNABLE_BASE and not (self.flags & BAD_NODE_FLAGS)

    @property
    def usable(self) -> bool:
        return self.in_service and not self.excluded

    @property
    def free_cpus(self) -> int:
        return max(0, self.cpus - self.cpus_alloc) if self.in_service else 0

    @property
    def free_mem_mb(self) -> float:
        return max(0.0, self.mem_mb - self.mem_alloc_mb) if self.in_service else 0.0

    @property
    def free_gpus(self) -> int:
        return max(0, self.gpus - self.gpus_used) if self.in_service else 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name, "state": self.raw_state, "usable": self.usable, "gpu_model": self.gpu_model,
            "gpus": self.gpus, "gpus_free": self.free_gpus, "cpus": self.cpus, "cpus_free": self.free_cpus,
            "mem_gb": round(self.mem_mb / 1024.0, 1), "mem_free_gb": round(self.free_mem_mb / 1024.0, 1),
            "features": self.features, "partitions": self.partitions, "reason": self.reason,
            "degraded": self.degraded, "excluded": self.excluded,
        }


class Partition:
    def __init__(self, kv: Dict[str, str], cluster: str = ""):
        self.cluster = cluster
        self.name = kv.get("PartitionName", "?")
        self.default = kv.get("Default", "NO").upper() == "YES"
        self.up = kv.get("State", "UP").upper() == "UP"
        self.max_time_s = parse_duration(kv.get("MaxTime"))
        self.default_time_s = parse_duration(kv.get("DefaultTime"))
        self.node_names = expand_hostlist(kv.get("Nodes"))
        self.total_cpus = _int(kv.get("TotalCPUs"))
        self.total_nodes = _int(kv.get("TotalNodes"))
        self.def_mem_per_cpu = _float(kv.get("DefMemPerCPU")) if kv.get("DefMemPerCPU", "").isdigit() else None
        self.max_mem_per_cpu = _float(kv.get("MaxMemPerCPU")) if kv.get("MaxMemPerCPU", "").isdigit() else None
        self.qos = "" if kv.get("QoS", "N/A") in NULLISH else kv.get("QoS", "")
        self.allow_accounts = kv.get("AllowAccounts", "ALL")
        self.allow_groups = kv.get("AllowGroups", "ALL")
        self.allow_qos = kv.get("AllowQos", "ALL")
        self.priority_tier = _int(kv.get("PriorityTier"))
        self.max_nodes = None if kv.get("MaxNodes", "UNLIMITED") == "UNLIMITED" else _int(kv.get("MaxNodes"))
        self.oversubscribe = kv.get("OverSubscribe", "NO")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name, "cluster": self.cluster, "default": self.default, "up": self.up,
            "max_time_s": self.max_time_s, "nodes": len(self.node_names), "total_cpus": self.total_cpus,
            "def_mem_per_cpu_mb": self.def_mem_per_cpu, "max_mem_per_cpu_mb": self.max_mem_per_cpu,
            "qos": self.qos, "priority_tier": self.priority_tier,
        }


def parse_nodes(text: str, cluster: str = "") -> Dict[str, Node]:
    nodes: Dict[str, Node] = {}
    for line in text.splitlines():
        if line.startswith("NodeName="):
            node = Node(parse_kv_line(line), cluster)
            nodes[node.name] = node
    return nodes


def parse_partitions(text: str, cluster: str = "") -> Dict[str, Partition]:
    parts: Dict[str, Partition] = {}
    for line in text.splitlines():
        if line.startswith("PartitionName="):
            part = Partition(parse_kv_line(line), cluster)
            parts[part.name] = part
    return parts


def parse_config(text: str) -> Dict[str, str]:
    conf: Dict[str, str] = {}
    for line in text.splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            key = key.strip()
            if key and " " not in key:
                conf.setdefault(key, value.strip())
    return conf


def parse_reservations(text: str) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for line in text.splitlines():
        if not line.startswith("ReservationName="):
            continue
        kv = parse_kv_line(line)
        out.append({
            "name": kv.get("ReservationName", ""),
            "start": parse_time(kv.get("StartTime")),
            "end": parse_time(kv.get("EndTime")),
            "nodes": expand_hostlist(kv.get("Nodes")),
            "partition": "" if kv.get("PartitionName", "") in NULLISH else kv.get("PartitionName", ""),
            "flags": [f for f in kv.get("Flags", "").split(",") if f],
            "users": kv.get("Users", ""),
            "accounts": kv.get("Accounts", ""),
            "state": kv.get("State", ""),
        })
    return out


JOB_FIELDS = [
    "JobID", "ArrayJobID", "ArrayTaskID", "Partition", "State", "TimeLimit", "TimeUsed", "TimeLeft",
    "NumNodes", "NumCPUs", "tres-per-node", "MinMemory", "PriorityLong", "Reason", "StartTime",
    "SubmitTime", "EndTime", "QOS", "tres-alloc", "NodeList", "Feature", "Dependency", "Account",
    "WorkDir", "Name",
]


def squeue_format() -> str:
    return ",".join("%s:%s" % (name, SEP) for name in JOB_FIELDS)


class Job:
    def __init__(self, fields: Dict[str, str], cluster: str = ""):
        self.cluster = cluster
        self.job_id = fields.get("JobID", "").strip()
        self.array_job_id = fields.get("ArrayJobID", "").strip()
        task = fields.get("ArrayTaskID", "").strip()
        self.array_task = "" if task in NULLISH else task
        self.partition = fields.get("Partition", "").strip()
        self.state = fields.get("State", "").strip().upper()
        self.time_limit_s = parse_duration_safe(fields.get("TimeLimit"))
        self.time_used_s = parse_duration_safe(fields.get("TimeUsed")) or 0
        self.time_left_s = parse_duration_safe(fields.get("TimeLeft"))
        self.nodes = _int(fields.get("NumNodes", "").strip(), 1)
        self.cpus = _int(fields.get("NumCPUs", "").strip())
        self.tres_alloc = parse_tres(fields.get("tres-alloc", "").strip())
        self.tres_per_node = fields.get("tres-per-node", "").strip()
        self.gpus = tres_int(self.tres_alloc, "gres/gpu") or gpus_from_tres_per_node(self.tres_per_node) * max(1, self.nodes)
        self.min_memory = fields.get("MinMemory", "").strip()
        self.priority = _int(fields.get("PriorityLong", "").strip())
        self.reason = fields.get("Reason", "").strip()
        self.start = parse_time(fields.get("StartTime"))
        self.submit = parse_time(fields.get("SubmitTime"))
        self.end = parse_time(fields.get("EndTime"))
        self.qos = fields.get("QOS", "").strip()
        nodelist = fields.get("NodeList", "").strip()
        self.nodelist = "" if nodelist in NULLISH else nodelist
        feature = fields.get("Feature", "").strip()
        self.features = "" if feature in NULLISH else feature
        dep = fields.get("Dependency", "").strip()
        self.dependency = "" if dep in NULLISH else dep
        self.account = fields.get("Account", "").strip()
        self.workdir = fields.get("WorkDir", "").strip()
        self.name = fields.get("Name", "").strip()

    @property
    def display_id(self) -> str:
        if self.array_task and self.array_job_id:
            return "%s_%s" % (self.array_job_id, self.array_task if self.task_count == 1 else "[%s]" % self.array_task)
        return self.job_id

    @property
    def task_count(self) -> int:
        """Number of array tasks this row stands for (pending arrays are one row)."""
        return count_array_tasks(self.array_task) if self.array_task else 1

    @property
    def array_throttle(self) -> Optional[int]:
        match = re.search(r"%(\d+)", self.array_task or "")
        return int(match.group(1)) if match else None

    @property
    def running(self) -> bool:
        return self.state in ("RUNNING", "COMPLETING", "SUSPENDED", "STAGE_OUT", "CONFIGURING")

    @property
    def pending(self) -> bool:
        return self.state == "PENDING"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "job_id": self.display_id, "cluster": self.cluster, "name": self.name, "partition": self.partition,
            "state": self.state, "reason": self.reason, "cpus": self.cpus, "gpus": self.gpus,
            "nodes": self.nodelist, "time_limit_s": self.time_limit_s, "time_used_s": self.time_used_s,
            "time_left_s": self.time_left_s, "tasks": self.task_count,
            "start": self.start.isoformat() if self.start else None,
            "submit": self.submit.isoformat() if self.submit else None,
            "end": self.end.isoformat() if self.end else None,
            "priority": self.priority, "qos": self.qos, "workdir": self.workdir, "dependency": self.dependency,
        }


def parse_duration_safe(text: Optional[str]) -> Optional[int]:
    try:
        return parse_duration((text or "").strip())
    except ValueError:
        return None


def gpus_from_tres_per_node(text: str) -> int:
    total = 0
    for item in (text or "").split(","):
        item = item.strip()
        if re.match(r"^gres[:/]gpu", item):
            match = re.search(r"[:=](\d+)$", item)
            total += int(match.group(1)) if match else 1
    return total


def count_array_tasks(spec: str) -> int:
    """``0-4%2`` -> 5, ``1,3,7`` -> 3, ``0-9:2`` -> 5, ``5`` -> 1."""
    spec = spec.split("%", 1)[0].strip("[] ")
    total = 0
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        step = 1
        if ":" in part:
            part, step_text = part.split(":", 1)
            step = max(1, _int(step_text, 1))
        if "-" in part:
            lo, hi = part.split("-", 1)
            if lo.isdigit() and hi.isdigit():
                total += (int(hi) - int(lo)) // step + 1
                continue
        total += 1
    return max(1, total)


def parse_squeue(text: str, cluster: str = "") -> List[Job]:
    jobs: List[Job] = []
    for line in text.splitlines():
        if SEP not in line:
            continue
        values = line.split(SEP)
        fields = {name: (values[idx] if idx < len(values) else "") for idx, name in enumerate(JOB_FIELDS)}
        if fields.get("JobID", "").strip():
            jobs.append(Job(fields, cluster))
    return jobs


HIST_FIELDS = [
    "JobID", "JobIDRaw", "JobName", "Partition", "State", "ExitCode", "Submit", "Start", "End", "ElapsedRaw",
    "TimelimitRaw", "AllocCPUS", "ReqMem", "AllocTRES", "ReqTRES", "NodeList", "QOS", "TotalCPU", "MaxRSS",
    "TRESUsageInAve", "TRESUsageInMax", "WorkDir",
]


def parse_cpu_time(text: Optional[str]) -> float:
    """sacct TotalCPU (``[D-][HH:]MM:SS[.mmm]``) -> seconds."""
    if not text or text in NULLISH:
        return 0.0
    days = 0.0
    if "-" in text:
        day_text, text = text.split("-", 1)
        days = _float(day_text)
    parts = [_float(p) for p in text.split(":")]
    while len(parts) < 3:
        parts.insert(0, 0.0)
    hours, minutes, seconds = parts[-3:]
    return days * 86400 + hours * 3600 + minutes * 60 + seconds


class HistJob:
    def __init__(self, row: Dict[str, str], cluster: str = ""):
        self.cluster = cluster
        self.job_id = row.get("JobID", "")
        self.raw_id = row.get("JobIDRaw", "")
        self.name = row.get("JobName", "")
        self.partition = row.get("Partition", "")
        state = row.get("State", "")
        self.state = state.split(" ")[0].rstrip("+") if state else ""
        self.exit_code = row.get("ExitCode", "")
        self.submit = parse_time(row.get("Submit"))
        self.start = parse_time(row.get("Start"))
        self.end = parse_time(row.get("End"))
        self.elapsed_s = _int(row.get("ElapsedRaw"))
        limit_min = row.get("TimelimitRaw", "")
        self.timelimit_s = int(_float(limit_min) * 60) if re.fullmatch(r"\d+(\.\d+)?", limit_min or "") else None
        self.cpus = _int(row.get("AllocCPUS"))
        self.alloc_tres = parse_tres(row.get("AllocTRES"))
        self.req_tres = parse_tres(row.get("ReqTRES"))
        if not self.cpus:
            self.cpus = tres_int(self.req_tres, "cpu")
        self.node_count = tres_int(self.alloc_tres, "node") or tres_int(self.req_tres, "node") or 1
        self.gpus = tres_int(self.alloc_tres, "gres/gpu") or tres_int(self.req_tres, "gres/gpu")
        self.gpus_known = "gres/gpu" in self.alloc_tres or "gres/gpu" in self.req_tres
        self.req_mem_mb = self._req_mem(row.get("ReqMem", ""))
        nodelist = row.get("NodeList", "")
        self.nodes = [] if nodelist in NULLISH or nodelist == "None assigned" else expand_hostlist(nodelist)
        self.qos = row.get("QOS", "")
        self.total_cpu_s = parse_cpu_time(row.get("TotalCPU"))
        self.max_rss_mb: Optional[float] = None
        self.gpu_util: Optional[float] = None
        self.gpu_mem_mb: Optional[float] = None
        self.workdir = row.get("WorkDir", "")
        self.absorb_step(row)

    def _req_mem(self, text: str) -> Optional[float]:
        text = (text or "").strip()
        if not text or text in NULLISH:
            return None
        try:
            value = parse_mem_mb(text)
        except ValueError:
            return None
        if value is None:
            return None
        if text.endswith("c"):
            value *= max(1, self.cpus)
        elif text.endswith("n"):
            value *= max(1, self.node_count)
        return value

    def absorb_step(self, row: Dict[str, str]) -> None:
        """Fold a job step row (``.batch`` etc.) into the job-level record."""
        try:
            rss = parse_mem_mb(row.get("MaxRSS") or "", default_unit="K")
        except ValueError:
            rss = None
        if rss is not None:
            self.max_rss_mb = max(self.max_rss_mb or 0.0, rss)
        for column in ("TRESUsageInAve", "TRESUsageInMax"):
            usage = parse_tres(row.get(column))
            if "gres/gpuutil" in usage:
                self.gpu_util = max(self.gpu_util or 0.0, _float(usage["gres/gpuutil"]) / 100.0)
            if "gres/gpumem" in usage:
                try:
                    mem = parse_mem_mb(usage["gres/gpumem"], default_unit="K")
                except ValueError:
                    mem = None
                if mem is not None:
                    self.gpu_mem_mb = max(self.gpu_mem_mb or 0.0, mem)

    # efficiency metrics (None when not measurable)
    @property
    def cpu_eff(self) -> Optional[float]:
        if self.elapsed_s <= 0 or self.cpus <= 0 or self.total_cpu_s <= 0:
            return None
        return min(1.0, self.total_cpu_s / float(self.elapsed_s * self.cpus))

    @property
    def mem_eff(self) -> Optional[float]:
        if not self.req_mem_mb or self.max_rss_mb is None:
            return None
        return self.max_rss_mb / self.req_mem_mb

    @property
    def time_eff(self) -> Optional[float]:
        if not self.timelimit_s or self.elapsed_s <= 0:
            return None
        return self.elapsed_s / float(self.timelimit_s)

    @property
    def wait_s(self) -> Optional[int]:
        if self.submit and self.start:
            return max(0, int((self.start - self.submit).total_seconds()))
        return None

    @property
    def finished(self) -> bool:
        return self.state not in ("RUNNING", "PENDING", "REQUEUED", "RESIZING", "SUSPENDED")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "job_id": self.job_id, "cluster": self.cluster, "name": self.name, "partition": self.partition,
            "state": self.state, "exit_code": self.exit_code, "elapsed_s": self.elapsed_s,
            "timelimit_s": self.timelimit_s, "cpus": self.cpus, "gpus": self.gpus,
            "req_mem_gb": round(self.req_mem_mb / 1024.0, 1) if self.req_mem_mb else None,
            "max_rss_gb": round(self.max_rss_mb / 1024.0, 2) if self.max_rss_mb is not None else None,
            "cpu_eff": self.cpu_eff, "mem_eff": self.mem_eff, "time_eff": self.time_eff,
            "gpu_util": self.gpu_util, "wait_s": self.wait_s, "nodes": self.nodes,
            "start": self.start.isoformat() if self.start else None,
            "end": self.end.isoformat() if self.end else None,
        }


def parse_sacct(text: str, cluster: str = "") -> List[HistJob]:
    jobs: Dict[str, HistJob] = {}
    order: List[str] = []
    for line in text.splitlines():
        if SEP not in line:
            continue
        values = line.split(SEP)
        row = {name: (values[idx] if idx < len(values) else "") for idx, name in enumerate(HIST_FIELDS)}
        job_id = row["JobID"]
        if "." in job_id:
            parent = jobs.get(job_id.split(".", 1)[0])
            if parent is not None:
                parent.absorb_step(row)
            continue
        jobs[job_id] = HistJob(row, cluster)
        order.append(job_id)
    return [jobs[job_id] for job_id in order]


def _limit_pair(text: str) -> Tuple[Optional[float], Optional[float]]:
    """``32(16)`` -> (32, 16); ``N(4)`` -> (None, 4); ``8`` -> (8, None); `` -> (None, None)."""
    match = re.match(r"^([^()]*)(?:\(([^()]*)\))?$", text.strip())
    if not match:
        return None, None
    limit_text, used_text = match.group(1), match.group(2)
    limit = _float(limit_text) if re.fullmatch(r"\d+(\.\d+)?", limit_text or "") else None
    used = _float(used_text) if used_text is not None and re.fullmatch(r"\d+(\.\d+)?", used_text) else None
    return limit, used


def _tres_limits(text: str) -> Dict[str, Tuple[Optional[float], Optional[float]]]:
    out: Dict[str, Tuple[Optional[float], Optional[float]]] = {}
    for item in text.split(","):
        if "=" in item:
            key, value = item.split("=", 1)
            out[key] = _limit_pair(value)
    return out


class Assoc:
    """One association (account-level when ``user`` is empty) with live usage."""

    def __init__(self, cluster: str, account: str, user: str):
        self.cluster = cluster
        self.account = account
        self.user = user
        self.partition = ""
        self.parent = ""
        self.grp_tres: Dict[str, Tuple[Optional[float], Optional[float]]] = {}
        self.grp_jobs: Tuple[Optional[float], Optional[float]] = (None, None)
        self.grp_submit: Tuple[Optional[float], Optional[float]] = (None, None)
        self.max_jobs: Tuple[Optional[float], Optional[float]] = (None, None)
        self.max_submit: Tuple[Optional[float], Optional[float]] = (None, None)
        self.max_tres_pj: Dict[str, Tuple[Optional[float], Optional[float]]] = {}
        self.max_wall_pj: Optional[float] = None  # minutes

    def to_dict(self) -> Dict[str, Any]:
        def pairs(mapping: Dict[str, Tuple[Optional[float], Optional[float]]]) -> Dict[str, Any]:
            return {k: {"limit": v[0], "used": v[1]} for k, v in mapping.items() if v[0] is not None}
        return {
            "cluster": self.cluster, "account": self.account, "user": self.user or None,
            "grp_tres": pairs(self.grp_tres), "max_tres_per_job": pairs(self.max_tres_pj),
            "grp_jobs": {"limit": self.grp_jobs[0], "used": self.grp_jobs[1]},
            "grp_submit": {"limit": self.grp_submit[0], "used": self.grp_submit[1]},
            "max_jobs": {"limit": self.max_jobs[0], "used": self.max_jobs[1]},
            "max_submit": {"limit": self.max_submit[0], "used": self.max_submit[1]},
        }


def parse_assoc_mgr(text: str) -> List[Assoc]:
    records: List[Assoc] = []
    current: Optional[Assoc] = None
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("ClusterName="):
            kv = dict(re.findall(r"(\w+)=(\S*)", stripped))
            current = Assoc(kv.get("ClusterName", ""), kv.get("Account", ""),
                            re.sub(r"\(.*\)$", "", kv.get("UserName", "")))
            current.partition = kv.get("Partition", "")
            records.append(current)
            continue
        if current is None or not stripped:
            continue
        for key, value in re.findall(r"(\w+)=(\S*)", stripped):
            if key == "GrpTRES":
                current.grp_tres = _tres_limits(value)
            elif key == "MaxTRESPJ":
                current.max_tres_pj = _tres_limits(value)
            elif key == "GrpJobs":
                current.grp_jobs = _limit_pair(value)
            elif key == "GrpSubmitJobs":
                current.grp_submit = _limit_pair(value)
            elif key == "MaxJobs":
                current.max_jobs = _limit_pair(value)
            elif key == "MaxSubmitJobs":
                current.max_submit = _limit_pair(value)
            elif key == "MaxWallPJ":
                current.max_wall_pj = _limit_pair(value)[0]
            elif key == "ParentAccount":
                current.parent = re.sub(r"\(.*\)$", "", value)
    return records


ASSOC_FIELDS = ["Cluster", "Account", "User", "GrpTRES", "GrpJobs", "GrpSubmit", "MaxJobs", "MaxSubmit",
                "MaxTRES", "MaxWall"]


def merge_assoc_limits(assocs: List[Assoc], text: str, cluster: str, user: str) -> None:
    """Add limits from ``sacctmgr show assoc`` that assoc_mgr hides (PrivateData clusters)."""
    def num(value: str) -> Optional[float]:
        return _float(value) if re.fullmatch(r"\d+(\.\d+)?", value or "") else None

    for line in text.splitlines():
        values = line.split("|")
        if len(values) < len(ASSOC_FIELDS):
            continue
        row = dict(zip(ASSOC_FIELDS, values))
        if row["User"] not in ("", user):
            continue
        target = next((a for a in assocs if a.account == row["Account"] and a.user == row["User"]), None)
        if target is None:
            target = Assoc(row["Cluster"] or cluster, row["Account"], row["User"])
            assocs.append(target)
        for key, value in parse_tres(row["GrpTRES"]).items():
            limit = num(value)
            if limit is not None and target.grp_tres.get(key, (None, None))[0] is None:
                target.grp_tres[key] = (limit, target.grp_tres.get(key, (None, None))[1])
        for key, value in parse_tres(row["MaxTRES"]).items():
            limit = num(value)
            if limit is not None and target.max_tres_pj.get(key, (None, None))[0] is None:
                target.max_tres_pj[key] = (limit, None)
        for attr, column in (("grp_jobs", "GrpJobs"), ("grp_submit", "GrpSubmit"),
                             ("max_jobs", "MaxJobs"), ("max_submit", "MaxSubmit")):
            limit = num(row[column])
            current = getattr(target, attr)
            if limit is not None and current[0] is None:
                setattr(target, attr, (limit, current[1]))
        if target.max_wall_pj is None and row["MaxWall"]:
            wall = parse_duration_safe(row["MaxWall"])
            target.max_wall_pj = wall / 60.0 if wall else None


QOS_FIELDS = ["Name", "Priority", "MaxWall", "MaxTRESPU", "MaxJobsPU", "MaxSubmitPU", "MaxTRESPA", "MaxJobsPA",
              "GrpTRES", "GrpJobs", "MaxTRES", "Flags"]


def parse_qos(text: str) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for line in text.splitlines():
        values = line.split("|")
        if len(values) < len(QOS_FIELDS):
            continue
        row = dict(zip(QOS_FIELDS, values))
        out[row["Name"]] = {
            "name": row["Name"],
            "priority": _int(row["Priority"]),
            "max_wall_s": parse_duration_safe(row["MaxWall"]),
            "max_tres_pu": parse_tres(row["MaxTRESPU"]),
            "max_jobs_pu": _int(row["MaxJobsPU"], -1) if row["MaxJobsPU"] else None,
            "max_submit_pu": _int(row["MaxSubmitPU"], -1) if row["MaxSubmitPU"] else None,
            "max_tres_pa": parse_tres(row["MaxTRESPA"]),
            "grp_tres": parse_tres(row["GrpTRES"]),
            "grp_jobs": _int(row["GrpJobs"], -1) if row["GrpJobs"] else None,
            "max_tres": parse_tres(row["MaxTRES"]),
            "flags": [f for f in row["Flags"].split(",") if f],
        }
    return out


_TEST_ONLY_RE = re.compile(
    r"Job (\d+) to start at (\S+) using (\d+) processors on nodes? (\S+) in partition (\S+)")


class Estimate:
    def __init__(self, flags: Sequence[str], result: CmdResult, now: Optional[_dt.datetime]):
        self.flags = list(flags)
        text = (result.err or "") + "\n" + (result.out or "")
        match = _TEST_ONLY_RE.search(text)
        self.ok = bool(match)
        self.start: Optional[_dt.datetime] = None
        self.wait_s: Optional[int] = None
        self.nodes = ""
        self.cpus = 0
        self.partition = ""
        self.error = ""
        if match:
            self.start = parse_time(match.group(2))
            self.cpus = int(match.group(3))
            self.nodes = match.group(4)
            self.partition = match.group(5)
            if self.start and now:
                self.wait_s = max(0, int((self.start - now).total_seconds()))
        else:
            lines = []
            for line in text.splitlines():
                line = re.sub(r"^(sbatch|srun): (error: )?", "", line.strip())
                if line and line not in lines:
                    lines.append(line)
            self.error = "; ".join(lines)[:500] or "sbatch --test-only failed (rc=%d)" % result.rc

    def to_dict(self) -> Dict[str, Any]:
        return {"ok": self.ok, "start": self.start.isoformat() if self.start else None, "wait_s": self.wait_s,
                "nodes": self.nodes, "cpus": self.cpus, "partition": self.partition, "error": self.error,
                "flags": self.flags}


# --------------------------------------------------------------------------- facade
class Snapshot:
    def __init__(self, cluster: str):
        self.cluster = cluster
        self.ok = False
        self.error = ""
        self.via = ""
        self.now: Optional[_dt.datetime] = None
        self.nodes: Dict[str, Node] = {}
        self.partitions: Dict[str, Partition] = {}
        self.conf: Dict[str, str] = {}
        self.reservations: List[Dict[str, Any]] = []
        self.jobs: List[Job] = []
        self.jobs_error = ""
        self.qos: Dict[str, Dict[str, Any]] = {}
        self.assocs: List[Assoc] = []
        self.user = ""

    def partition_nodes(self, partition: str) -> List[Node]:
        part = self.partitions.get(partition)
        if not part:
            return []
        nodes = [self.nodes[n] for n in part.node_names if n in self.nodes]
        return sorted(nodes, key=lambda n: natural_key(n.name))

    @property
    def max_array_size(self) -> int:
        return _int(self.conf.get("MaxArraySize"), 1001)

    @property
    def tracks_gpu_tres(self) -> bool:
        return "gres/gpu" in self.conf.get("AccountingStorageTRES", "")


def classify_gpu(node: Node, rules: Sequence[Dict[str, Any]], catalog: Dict[str, Any]) -> str:
    if node.gpus <= 0:
        return ""
    lowered = {k.lower(): k for k in catalog}
    for gtype in node.gres:
        if gtype and gtype.lower() in lowered:
            return lowered[gtype.lower()]
    for rule in rules:
        if not isinstance(rule, dict) or not rule.get("model"):
            continue
        if "feature" in rule and rule["feature"] not in node.features:
            continue
        if "node" in rule and not re.search(rule["node"], node.name):
            continue
        if "partition" in rule and rule["partition"] not in node.partitions:
            continue
        if "gres_type" in rule and rule["gres_type"] not in node.gres:
            continue
        return str(rule["model"])
    for gtype in node.gres:
        if gtype:
            return gtype.upper()
    return "unknown"


class Slurm:
    def __init__(self, cfg: Config, runner: Runner):
        self.cfg = cfg
        self.runner = runner

    def _ttl(self, kind: str) -> float:
        return float(self.cfg.get("cache.ttl.%s" % kind, 0) or 0)

    def snapshot(self, cluster: str, refresh: bool = False, with_jobs: bool = True,
                 with_limits: bool = True) -> Snapshot:
        """Nodes, partitions, config, reservations, own jobs and limits for one cluster."""
        snap = Snapshot(cluster)
        try:
            user = self.runner.user(cluster)
            snap.user = user
            cmds = [
                Cmd(["date", "+%Y-%m-%dT%H:%M:%S"]),
                Cmd(["scontrol", "-d", "show", "node", "-o"], ttl=self._ttl("nodes")),
                Cmd(["scontrol", "show", "partition", "-o"], ttl=self._ttl("static")),
                Cmd(["scontrol", "show", "config"], ttl=self._ttl("static")),
                Cmd(["scontrol", "show", "reservation", "-o"], ttl=self._ttl("limits")),
            ]
            if with_jobs:
                cmds.append(Cmd(["squeue", "-h", "-u", user, "-O", squeue_format()], ttl=self._ttl("queue")))
            if with_limits:
                cmds.append(Cmd(["sacctmgr", "-n", "-P", "show", "qos", "format=" + ",".join(QOS_FIELDS)],
                                ttl=self._ttl("static")))
                cmds.append(Cmd(["sacctmgr", "-n", "-P", "show", "assoc", "where", "user=" + user,
                                 "format=Account"], ttl=self._ttl("static")))
            results = self.runner.run_many(cluster, cmds, refresh=refresh)
        except RunnerError as exc:
            snap.error = str(exc)
            return snap
        date_res, node_res, part_res, conf_res, resv_res = results[:5]
        snap.via = self.runner.describe(cluster)
        if not node_res.ok or not part_res.ok:
            snap.error = (node_res.err or part_res.err or "scontrol failed").strip()[:400]
            return snap
        snap.ok = True
        snap.now = parse_time(date_res.out.strip()) or _dt.datetime.now().replace(microsecond=0)
        snap.nodes = parse_nodes(node_res.out, cluster)
        snap.partitions = parse_partitions(part_res.out, cluster)
        snap.conf = parse_config(conf_res.out) if conf_res.ok else {}
        snap.reservations = parse_reservations(resv_res.out) if resv_res.ok else []
        idx = 5
        if with_jobs:
            job_res = results[idx]
            idx += 1
            if job_res.ok:
                snap.jobs = parse_squeue(job_res.out, cluster)
            else:
                snap.jobs_error = job_res.err.strip()[:300]
        if with_limits:
            qos_res, acct_res = results[idx], results[idx + 1]
            snap.qos = parse_qos(qos_res.out) if qos_res.ok else {}
            accounts = sorted({a.strip() for a in acct_res.out.splitlines() if a.strip()}) if acct_res.ok else []
            if accounts:
                acct_list = ",".join(accounts)
                mgr, lim = self.runner.run_many(cluster, [
                    Cmd(["scontrol", "show", "assoc_mgr", "accounts=" + acct_list, "flags=assoc"],
                        ttl=self._ttl("queue")),
                    Cmd(["sacctmgr", "-n", "-P", "show", "assoc", "where", "account=" + acct_list,
                         "format=" + ",".join(ASSOC_FIELDS)], ttl=self._ttl("static")),
                ], refresh=refresh)
                if mgr.ok:
                    snap.assocs = [a for a in parse_assoc_mgr(mgr.out)
                                   if a.account in accounts and a.user in ("", user)]
                if lim.ok:
                    merge_assoc_limits(snap.assocs, lim.out, cluster, user)
        self._classify(snap)
        return snap

    def _classify(self, snap: Snapshot) -> None:
        rules = self.cfg.get("gpu_models") or []
        catalog = self.cfg.get("gpu_catalog") or {}
        static_excl = set(self.cfg.cluster(snap.cluster).get("exclude_nodes") or [])
        for node in snap.nodes.values():
            node.gpu_model = classify_gpu(node, rules, catalog)
            if node.name in static_excl:
                node.excluded = "listed in clusters.%s.exclude_nodes" % snap.cluster
        # A GPU node reporting fewer GPUs than its peers usually has a dead card.
        groups: Dict[Tuple[str, str], List[Node]] = {}
        for node in snap.nodes.values():
            if node.gpus > 0:
                groups.setdefault((",".join(sorted(node.partitions)), node.gpu_model), []).append(node)
        for members in groups.values():
            if len(members) < 3:
                continue
            common = Counter(n.gpus for n in members).most_common(1)[0][0]
            for node in members:
                if node.gpus < common:
                    node.degraded = True
                    if self.cfg.get("advisor.avoid_degraded_nodes", True) and not node.excluded:
                        node.excluded = "degraded: %d of %d GPUs visible" % (node.gpus, common)

    def snapshots(self, clusters: Optional[Iterable[str]] = None, refresh: bool = False,
                  with_jobs: bool = True, with_limits: bool = True) -> Dict[str, Snapshot]:
        names = [c for c in (clusters or self.runner.clusters())]
        if not names:
            return {}
        with ThreadPoolExecutor(max_workers=len(names)) as pool:
            snaps = list(pool.map(lambda c: self.snapshot(c, refresh, with_jobs, with_limits), names))
        return dict(zip(names, snaps))

    def history(self, cluster: str, days: float, refresh: bool = False,
                job_ids: Optional[Sequence[str]] = None) -> Tuple[List[HistJob], str]:
        user = self.runner.user(cluster)
        argv = ["sacct", "-n", "-P", "--delimiter=" + SEP, "--format=" + ",".join(HIST_FIELDS)]
        if job_ids:
            argv += ["-j", ",".join(job_ids)]
        else:
            argv += ["-u", user, "-S", "now-%dhours" % max(1, int(round(days * 24)))]
        res = self.runner.run(cluster, argv, ttl=self._ttl("history"), refresh=refresh,
                              timeout=float(self.cfg.get("timeouts.history", 120)))
        if not res.ok:
            return [], (res.err or "sacct failed").strip()[:300]
        jobs = parse_sacct(res.out, cluster)
        limit = int(self.cfg.get("history.max_jobs", 3000))
        return jobs[-limit:], ""

    def test_only(self, cluster: str, flag_sets: Sequence[Sequence[str]], workdir: Optional[str] = None,
                  refresh: bool = False) -> List[Estimate]:
        """Ask the scheduler when each request would start. Nothing is submitted."""
        if not flag_sets:
            return []
        cmds = [Cmd(["date", "+%Y-%m-%dT%H:%M:%S"])]
        for flags in flag_sets:
            argv = ["sbatch", "--test-only"]
            if workdir and not any(f.startswith(("--chdir", "-D")) for f in flags):
                argv.append("--chdir=" + workdir)
            argv += list(flags) + ["--wrap=true"]
            cmds.append(Cmd(argv, ttl=self._ttl("estimate")))
        results = self.runner.run_many(cluster, cmds, refresh=refresh)
        now = parse_time(results[0].out.strip()) or _dt.datetime.now().replace(microsecond=0)
        return [Estimate(flags, res, now) for flags, res in zip(flag_sets, results[1:])]

    def default_workdir(self, cluster: str) -> str:
        template = self.cfg.cluster(cluster).get("default_workdir") or ""
        return template.replace("{user}", self.runner.user(cluster)) if template else ""
