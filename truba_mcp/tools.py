"""MCP tool definitions and handlers. Each handler returns ``(text, data)``."""

from __future__ import annotations

import datetime as _dt
import json
import re
import time
from collections import Counter
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from . import __version__
from .advisor import Advisor, Option, Request, node_sort, summarize_history
from .config import Config, default_config_path
from .knowledge import JOB_STATES, explain_reason
from .runner import Cmd, Runner, RunnerError
from .script import generate, headers_to_flags, lint
from .slurm import Slurm, Snapshot, parse_kv_line
from .util import (expand_hostlist, fmt_mem, fmt_slurm_time, fmt_time, human_duration, natural_key,
                   parse_duration, parse_mem_mb, pct, table, truncate)

JOB_ID_RE = re.compile(r"^\d+(_\d+)?$")
PATH_RE = re.compile(r"^/[A-Za-z0-9_@%+=:,./-]+$")
NAME_RE = re.compile(r"^[A-Za-z0-9_.+-]+$")
FLAG_RE = re.compile(r"^--?[A-Za-z][A-Za-z0-9-]*(=[A-Za-z0-9_@%+=:,./\[\]&|*-]*)?$")


class ToolError(Exception):
    """A problem the model can fix by changing its arguments."""


def _schema(properties: Dict[str, Any], required: Sequence[str] = ()) -> Dict[str, Any]:
    schema: Dict[str, Any] = {"type": "object", "properties": properties, "additionalProperties": False}
    if required:
        schema["required"] = list(required)
    return schema


P_CLUSTER = {"type": "string", "description": "Limit to one cluster (arf or cuda). Default: all clusters."}
P_REFRESH = {"type": "boolean", "description": "Bypass the short-lived cache and query SLURM again."}
P_TIME = {"type": ["string", "number"], "description":
          "Walltime: SLURM form (HH:MM:SS, D-HH:MM:SS, minutes) or 4h / 90m / 1d12h."}
RESOURCE_PROPS: Dict[str, Any] = {
    "gpus": {"type": "integer", "minimum": 0, "description": "GPUs per job (0 = CPU job). Default 0."},
    "cpus": {"type": "integer", "minimum": 1, "description":
             "CPU cores per job. Omit for GPU jobs: GPU partitions enforce a fixed cores-per-GPU count."},
    "mem_gb": {"type": "number", "description": "Memory per job in GB. Omit to take the partition default per core."},
    "time": dict(P_TIME, description=P_TIME["description"] + " For GPU jobs this is the time needed on the "
                 "reference GPU (H100); slower GPUs get proportionally more unless scale_time=false. Default 1h."),
    "nodes": {"type": "integer", "minimum": 1, "description": "Nodes per job (default 1)."},
    "min_gpu_mem_gb": {"type": "number", "description": "Minimum memory per GPU in GB (e.g. 40 rules out V100/P100)."},
    "gpu_models": {"type": "array", "items": {"type": "string"}, "description":
                   "Allowed GPU models, e.g. [\"H200\"] or [\"H100\",\"H200\"]."},
    "constraint": {"type": "string", "description": "Extra SLURM --constraint (node feature expression)."},
    "qos": {"type": "string", "description": "QoS to request (see truba_limits)."},
}


class Toolbox:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.runner = Runner(cfg)
        self.slurm = Slurm(cfg, self.runner)
        self.advisor = Advisor(cfg, self.slurm)
        self._tools = self._define()

    # ------------------------------------------------------------------ registry
    def _define(self) -> List[Dict[str, Any]]:
        ro = {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False}
        tools: List[Dict[str, Any]] = [
            {
                "name": "truba_status", "title": "TRUBA overview", "handler": self.t_status, "annotations": ro,
                "description": "One-screen overview of every cluster: free GPUs/CPUs per partition and GPU model "
                               "(counting only resources a job can really get under the partition rules), your "
                               "running/pending jobs, account limits with headroom, and warnings (bad nodes, "
                               "maintenance). Start here.",
                "inputSchema": _schema({"cluster": P_CLUSTER, "refresh": P_REFRESH}),
            },
            {
                "name": "truba_free", "title": "Free resources", "handler": self.t_free, "annotations": ro,
                "description": "What is free right now, in detail: per partition and GPU model, plus the individual "
                               "nodes with free GPUs/cores/memory. Flags 'stranded' GPUs that are idle but unusable "
                               "because the node has too few free cores for the partition's cores-per-GPU rule.",
                "inputSchema": _schema({
                    "cluster": P_CLUSTER,
                    "partition": {"type": "string", "description": "Only this partition."},
                    "gpu_model": {"type": "string", "description": "Only this GPU model (H200, H100, V100, P100...)."},
                    "min_gpus": {"type": "integer", "description": "Only nodes with at least this many free GPUs."},
                    "min_cpus": {"type": "integer", "description": "Only nodes with at least this many free cores."},
                    "min_mem_gb": {"type": "number", "description": "Only nodes with at least this much free memory."},
                    "kind": {"type": "string", "enum": ["all", "gpu", "cpu"], "description": "Node kind (default all)."},
                    "show_nodes": {"type": "boolean", "description": "List individual nodes (default true)."},
                    "limit": {"type": "integer", "description": "Max nodes listed (default output.max_rows)."},
                    "refresh": P_REFRESH,
                }),
            },
            {
                "name": "truba_recommend", "title": "Best way to run a job", "handler": self.t_recommend,
                "annotations": ro,
                "description": "The optimizer. Describe the job (GPUs, walltime, how many copies) and get the "
                               "partitions ranked by expected finish time across both clusters, with exact sbatch "
                               "flags that satisfy every partition rule. Uses the scheduler's own start estimate "
                               "(sbatch --test-only; nothing is submitted), GPU speed, your limits and known-bad "
                               "nodes; probes shorter walltimes for backfill windows; with count>1 returns a plan "
                               "that splits the jobs across clusters to finish soonest.",
                "inputSchema": _schema(dict(RESOURCE_PROPS, **{
                    "count": {"type": "integer", "minimum": 1, "description":
                              "Number of identical independent jobs (seeds, sweep points). Default 1."},
                    "cluster": P_CLUSTER,
                    "partitions": {"type": "array", "items": {"type": "string"}, "description": "Only consider these."},
                    "exclude_partitions": {"type": "array", "items": {"type": "string"}, "description": "Never use these."},
                    "workdir": {"type": "string", "description": "Directory the job will be submitted from."},
                    "objective": {"type": "string", "enum": ["finish_soonest", "start_soonest", "fastest_gpu"],
                                  "description": "Ranking goal (default from config: finish_soonest)."},
                    "scale_time": {"type": "boolean", "description":
                                   "Scale walltime by GPU speed relative to the reference GPU (default true)."},
                    "allow_chain": {"type": "boolean", "description":
                                    "Job can checkpoint/resume, so partitions whose time limit is shorter than the "
                                    "job are allowed as chained jobs (default false)."},
                    "show_infeasible": {"type": "boolean", "description": "Also list rejected options with reasons (default true)."},
                    "max_options": {"type": "integer", "description": "How many ranked options to show."},
                    "refresh": P_REFRESH,
                })),
            },
            {
                "name": "truba_estimate", "title": "When would this start?", "handler": self.t_estimate,
                "annotations": ro,
                "description": "What-if start estimate straight from the scheduler for an exact request "
                               "(sbatch --test-only; nothing is submitted). Give several walltimes in `times` to "
                               "see how the start time moves. Also reveals submit-filter rejections verbatim.",
                "inputSchema": _schema(dict(RESOURCE_PROPS, **{
                    "partition": {"type": "string", "description": "Partition to test (comma list allowed within one cluster)."},
                    "times": {"type": "array", "items": P_TIME, "description": "Alternative walltimes to compare."},
                    "exclude": {"type": "array", "items": {"type": "string"}, "description": "Nodes to exclude."},
                    "workdir": {"type": "string", "description": "Working directory for the test."},
                    "raw_flags": {"type": "array", "items": {"type": "string"}, "description":
                                  "Exact sbatch flags to test instead of the fields above, e.g. "
                                  "[\"--partition=debug\",\"--nodes=1\",\"--gres=gpu:1\",\"--time=60\"]."},
                    "cluster": P_CLUSTER,
                }), ["partition"]),
            },
            {
                "name": "truba_queue", "title": "My jobs", "handler": self.t_queue, "annotations": ro,
                "description": "Your running and pending jobs on all clusters with the pending reason explained in "
                               "plain language and what to do about it.",
                "inputSchema": _schema({
                    "cluster": P_CLUSTER,
                    "state": {"type": "string", "enum": ["all", "running", "pending"], "description": "Filter (default all)."},
                    "refresh": P_REFRESH,
                }),
            },
            {
                "name": "truba_job", "title": "Job details", "handler": self.t_job, "annotations": ro,
                "description": "Everything about one job: state, resources, node, times, live CPU/memory usage while "
                               "running, efficiency after it ends, log file paths, and an explanation if it is "
                               "pending or failed.",
                "inputSchema": _schema({
                    "job_id": {"type": "string", "description": "Job id, e.g. 1702791 or 1702791_3."},
                    "cluster": P_CLUSTER,
                    "logs": {"type": "boolean", "description": "Append the tail of the job's stdout/stderr."},
                }, ["job_id"]),
            },
            {
                "name": "truba_logs", "title": "Job logs", "handler": self.t_logs, "annotations": ro,
                "description": "Tail a job's stdout/stderr (located through SLURM), or a log file by path.",
                "inputSchema": _schema({
                    "job_id": {"type": "string", "description": "Job id (active or recently finished)."},
                    "path": {"type": "string", "description": "Absolute log path on the cluster filesystem instead of a job id."},
                    "cluster": P_CLUSTER,
                    "lines": {"type": "integer", "description": "Lines from the end (default 60)."},
                    "stream": {"type": "string", "enum": ["out", "err", "both"], "description": "Which stream (default both)."},
                }),
            },
            {
                "name": "truba_history", "title": "Past jobs & efficiency", "handler": self.t_history,
                "annotations": ro,
                "description": "Turns your recent jobs into advice: GPU/core hours used and wasted, CPU/memory/time "
                               "efficiency per job name, a right-sized --time/--mem, failure patterns, typical "
                               "queue waits per partition and nodes where your jobs keep failing.",
                "inputSchema": _schema({
                    "days": {"type": "number", "description": "Look-back window in days (default history.default_days)."},
                    "cluster": P_CLUSTER,
                    "name": {"type": "string", "description": "Only job names containing this text."},
                    "partition": {"type": "string", "description": "Only this partition."},
                    "state": {"type": "string", "description": "Only this state (COMPLETED, FAILED, TIMEOUT...)."},
                    "show_jobs": {"type": "integer", "description": "Also list the N most recent jobs (default 10)."},
                    "refresh": P_REFRESH,
                }),
            },
            {
                "name": "truba_limits", "title": "Limits & rules", "handler": self.t_limits, "annotations": ro,
                "description": "Your account/QoS limits with current usage and headroom, per-partition submit rules "
                               "(cores per GPU, cores per node, time limits, memory per core), array size limit and "
                               "how job priority is computed.",
                "inputSchema": _schema({"cluster": P_CLUSTER, "refresh": P_REFRESH}),
            },
            {
                "name": "truba_nodes", "title": "Nodes", "handler": self.t_nodes, "annotations": ro,
                "description": "Node-level view: problem nodes (down/drained with the admin's reason, degraded GPUs, "
                               "nodes where your jobs keep failing) or any set of nodes with their free resources.",
                "inputSchema": _schema({
                    "cluster": P_CLUSTER,
                    "view": {"type": "string", "enum": ["problems", "gpu", "all"], "description": "Default problems."},
                    "partition": {"type": "string", "description": "Only this partition."},
                    "nodes": {"type": "string", "description": "Hostlist, e.g. kolyoz[1-4],akya2."},
                    "limit": {"type": "integer", "description": "Max rows."},
                    "refresh": P_REFRESH,
                }),
            },
            {
                "name": "truba_script", "title": "Write an sbatch script", "handler": self.t_script,
                "annotations": ro,
                "description": "Generate a ready-to-submit sbatch script that follows every TRUBA rule. If no "
                               "partition is given, the best option from the optimizer is used. Adds a GPU sanity "
                               "check, known-bad node exclusion, thread settings, optional conda/modules, job "
                               "arrays (with index->value mapping), packing several runs on one GPU, GPU usage "
                               "logging and checkpoint signalling/requeue. The script is linted and test-submitted "
                               "to the scheduler (--test-only) before it is returned. Returns text; it only writes "
                               "a file when save_path is given and permissions.allow_write is on.",
                "inputSchema": _schema(dict(RESOURCE_PROPS, **{
                    "commands": {"type": "array", "items": {"type": "string"}, "minItems": 1, "description":
                                 "Shell command lines to run, e.g. [\"python train.py --seed $VALUE\"]."},
                    "job_name": {"type": "string", "description": "Job name (letters, digits, _ . + -)."},
                    "partition": {"type": "string", "description": "Force this partition (default: optimizer's best)."},
                    "cluster": P_CLUSTER,
                    "option": {"type": "integer", "minimum": 1, "description": "Use the Nth ranked option instead of the best."},
                    "workdir": {"type": "string", "description": "Directory to run in (added as --chdir)."},
                    "conda_env": {"type": "string", "description": "Conda env name or path to activate."},
                    "modules": {"type": "array", "items": {"type": "string"}, "description": "Environment modules to load."},
                    "env": {"type": "object", "additionalProperties": {"type": ["string", "number"]},
                            "description": "Extra environment variables."},
                    "array": {"type": "string", "description": "Array spec, e.g. 0-9 (indexes must be < MaxArraySize)."},
                    "array_values": {"type": "array", "items": {"type": ["string", "number"]}, "description":
                                     "Values (seeds, configs) mapped from the array index; exposed as $VALUE."},
                    "array_throttle": {"type": "integer", "description": "Max array tasks running at once (%N)."},
                    "pack": {"type": "integer", "minimum": 1, "description":
                             "Run up to N of the commands concurrently inside one job (share one GPU)."},
                    "gpu_monitor": {"type": "boolean", "description": "Log GPU utilisation/memory during the job."},
                    "gpu_sanity_check": {"type": ["string", "boolean"], "description": "auto | torch | nvidia-smi | false."},
                    "requeue": {"type": "boolean", "description": "Allow requeue; with signal_seconds the job requeues itself before the time limit."},
                    "signal_seconds": {"type": "integer", "description": "Send SIGUSR1 to the workload this many seconds before the time limit."},
                    "hf_offline": {"type": "boolean", "description": "Export HuggingFace offline variables."},
                    "log_dir": {"type": "string", "description": "Directory for SLURM logs (must exist before submit)."},
                    "mail_user": {"type": "string", "description": "E-mail for job notifications."},
                    "dependency": {"type": "string", "description": "SLURM --dependency expression (same cluster only)."},
                    "extra_sbatch": {"type": "array", "items": {"type": "string"}, "description": "Extra #SBATCH flags verbatim."},
                    "allow_chain": {"type": "boolean", "description": "See truba_recommend."},
                    "scale_time": {"type": "boolean", "description": "See truba_recommend."},
                    "save_path": {"type": "string", "description": "Write the script to this absolute path on the cluster filesystem."},
                }), ["commands"]),
            },
            {
                "name": "truba_validate", "title": "Check an sbatch script", "handler": self.t_validate,
                "annotations": ro,
                "description": "Lint an existing sbatch script before submitting: partition rules, time/memory/array "
                               "limits, account limits, working-directory rule, missing log directories, known-bad "
                               "nodes, missing GPU check; then asks the scheduler whether it would be accepted and "
                               "when it would start (--test-only; nothing is submitted).",
                "inputSchema": _schema({
                    "path": {"type": "string", "description": "Absolute path of the script on the cluster filesystem."},
                    "script": {"type": "string", "description": "Script text (alternative to path)."},
                    "workdir": {"type": "string", "description": "Directory it will be submitted from."},
                    "scheduler_check": {"type": "boolean", "description": "Run the --test-only check (default true)."},
                }),
            },
            {
                "name": "truba_storage", "title": "Storage quota", "handler": self.t_storage, "annotations": ro,
                "description": "Disk space and file-count quota usage on the shared /arf filesystem.",
                "inputSchema": _schema({"path": {"type": "string", "description": "Filesystem path (default /arf)."}}),
            },
            {
                "name": "truba_config", "title": "Server configuration", "handler": self.t_config, "annotations": ro,
                "description": "Show the effective truba-mcp configuration (or one section), where it is loaded "
                               "from, run a connectivity check (action=doctor) or clear the cache.",
                "inputSchema": _schema({
                    "action": {"type": "string", "enum": ["show", "doctor", "clear_cache"], "description": "Default show."},
                    "section": {"type": "string", "description": "Dotted path, e.g. advisor or clusters.arf."},
                }),
            },
            {
                "name": "truba_submit", "title": "Submit a job", "handler": self.t_submit, "gate": "allow_submit",
                "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False,
                                "openWorldHint": False},
                "description": "Submit an sbatch script (really runs sbatch; consumes allocation). Only call after "
                               "the user explicitly approved this exact submission. The script is linted first and "
                               "refused on errors. Requires confirm=true.",
                "inputSchema": _schema({
                    "path": {"type": "string", "description": "Absolute path of the script on the cluster filesystem."},
                    "workdir": {"type": "string", "description": "Directory to submit from (default: the script's directory)."},
                    "extra_flags": {"type": "array", "items": {"type": "string"}, "description": "Extra sbatch flags."},
                    "confirm": {"type": "boolean", "description": "Must be true; set it only after user approval."},
                    "force": {"type": "boolean", "description": "Submit even if the linter reports errors."},
                }, ["path", "confirm"]),
            },
            {
                "name": "truba_cancel", "title": "Cancel jobs", "handler": self.t_cancel, "gate": "allow_cancel",
                "annotations": {"readOnlyHint": False, "destructiveHint": True, "idempotentHint": True,
                                "openWorldHint": False},
                "description": "Cancel your own jobs (scancel). Only call after the user explicitly approved "
                               "cancelling these exact job ids. Requires confirm=true.",
                "inputSchema": _schema({
                    "job_ids": {"type": "array", "items": {"type": "string"}, "minItems": 1, "description": "Job ids."},
                    "cluster": dict(P_CLUSTER, description="Cluster the jobs run on (arf or cuda)."),
                    "confirm": {"type": "boolean", "description": "Must be true; set it only after user approval."},
                }, ["job_ids", "cluster", "confirm"]),
            },
        ]
        return tools

    def enabled(self, tool: Dict[str, Any]) -> bool:
        if tool["name"] in (self.cfg.get("tools.disabled") or []):
            return False
        gate = tool.get("gate")
        return not gate or bool(self.cfg.get("permissions.%s" % gate, False))

    def specs(self) -> List[Dict[str, Any]]:
        keys = ("name", "title", "description", "inputSchema", "annotations")
        return [{k: tool[k] for k in keys} for tool in self._tools if self.enabled(tool)]

    def names(self) -> List[str]:
        return [tool["name"] for tool in self._tools if self.enabled(tool)]

    def call(self, name: str, args: Optional[Dict[str, Any]]) -> Tuple[str, Any]:
        tool = next((t for t in self._tools if t["name"] == name), None)
        if tool is None:
            raise KeyError(name)
        if not self.enabled(tool):
            gate = tool.get("gate")
            raise ToolError("%s is disabled. %s" % (name, (
                "Set permissions.%s=true in the truba-mcp config to enable it." % gate) if gate else
                "It is listed in tools.disabled."))
        args = dict(args or {})
        unknown = [k for k in args if k not in tool["inputSchema"]["properties"]]
        if unknown:
            raise ToolError("unknown argument(s) for %s: %s (allowed: %s)" % (
                name, ", ".join(unknown), ", ".join(tool["inputSchema"]["properties"])))
        missing = [k for k in tool["inputSchema"].get("required", []) if args.get(k) in (None, "", [])]
        if missing:
            raise ToolError("missing required argument(s): %s" % ", ".join(missing))
        text, data = tool["handler"](args)
        return truncate(text, int(self.cfg.get("output.max_chars", 60000))), data

    # ------------------------------------------------------------------ helpers
    def _clusters(self, args: Dict[str, Any]) -> List[str]:
        names = self.runner.clusters()
        want = args.get("cluster")
        if want:
            if want not in names:
                raise ToolError("unknown cluster %r (configured: %s)" % (want, ", ".join(names)))
            return [want]
        return names

    def _snaps(self, args: Dict[str, Any], with_jobs: bool = True, with_limits: bool = True) -> Dict[str, Snapshot]:
        snaps = self.slurm.snapshots(self._clusters(args), bool(args.get("refresh")), with_jobs, with_limits)
        if not any(s.ok for s in snaps.values()):
            raise ToolError("no cluster is reachable: " + "; ".join("%s: %s" % (c, s.error) for c, s in snaps.items()))
        for snap in snaps.values():
            self.advisor.prepare(snap, bool(args.get("refresh")))
        return snaps

    def _max_rows(self, args: Dict[str, Any]) -> int:
        return max(1, int(args.get("limit") or self.cfg.get("output.max_rows", 40)))

    @staticmethod
    def _unreachable(snaps: Dict[str, Snapshot]) -> List[str]:
        return ["! %s unreachable: %s" % (c, s.error) for c, s in snaps.items() if not s.ok]

    def _inventory_rows(self, rows: List[Dict[str, Any]]) -> str:
        out = []
        for row in rows:
            nodes = "%d/%d" % (row["nodes_in_service"], row["nodes_total"])
            if row["kind"] == "gpu":
                free = "%d/%d GPU" % (row["gpus_free_usable"], row["gpus_total"])
                detail = ["%s GB, speed x%.2f" % (row["gpu_mem_gb"], row["relative_speed"])]
                if row["gpus_free_usable"]:
                    detail.append("largest block %d" % row["largest_free_block"])
                if row["gpus_stranded"]:
                    detail.append("%d stranded" % row["gpus_stranded"])
                if row["cpus_per_gpu_rule"]:
                    detail.append("%dc/GPU" % row["cpus_per_gpu_rule"])
            else:
                free = "%d/%d cores" % (row["cpus_free"], row["cpus_total"])
                if row["cores_per_node_rule"]:
                    detail = ["%d free slot(s) of %dc" % (row["free_slots"], row["slot_cores"]),
                              "allowed %s c/node" % "/".join(str(a) for a in row["cores_per_node_rule"])]
                else:
                    detail = ["largest block %dc" % row["largest_free_block"], "%d GB free" % row["mem_free_gb"]]
            if row["nodes_excluded"]:
                detail.append("avoiding %s" % ",".join(row["nodes_excluded"]))
            out.append([row["cluster"], row["partition"], row["gpu_model"] or "CPU %dc" % row["cpus_per_node"],
                        nodes, row["nodes_idle"], free, fmt_slurm_time(row["max_time_s"]), "; ".join(detail)])
        return table(["CLUSTER", "PARTITION", "CLASS", "NODES", "IDLE", "FREE NOW", "MAXTIME", "DETAIL"], out, right=(4,))

    def _limit_lines(self, snap: Snapshot) -> List[str]:
        lines = []
        limit, used = self.advisor.cpu_limit(snap)
        if limit is not None:
            state = "FULL" if used >= limit else "%d free" % (limit - used)
            lines.append("account cores %d/%d (%s)" % (used, limit, state))
        seen = set()
        for part in snap.partitions:
            for cap in self.advisor.job_caps(snap, part):
                if cap["source"] not in seen:
                    seen.add(cap["source"])
                    lines.append("%s: %d/%d running jobs" % (cap["source"], cap["used"], cap["limit"]))
        headroom = self.advisor.submit_headroom(snap)
        if headroom is not None:
            lines.append("can queue %d more job(s)" % headroom)
        return lines

    # ------------------------------------------------------------------ status / free
    def t_status(self, args: Dict[str, Any]) -> Tuple[str, Any]:
        snaps = self._snaps(args)
        lines: List[str] = []
        data: Dict[str, Any] = {"clusters": {}}
        rows_all: List[Dict[str, Any]] = []
        for cluster, snap in snaps.items():
            if not snap.ok:
                data["clusters"][cluster] = {"ok": False, "error": snap.error}
                continue
            rows = [row for part in snap.partitions for row in self.advisor.inventory(snap, part)]
            rows_all += rows
            usage = self.advisor.my_usage(snap)
            data["clusters"][cluster] = {
                "ok": True, "via": snap.via, "time": snap.now.isoformat() if snap.now else None,
                "user": snap.user, "inventory": rows, "my_usage": dict(usage, next_end=fmt_time(usage["next_end"])),
                "limits": self._limit_lines(snap),
            }
        first = next(s for s in snaps.values() if s.ok)
        lines.append("TRUBA status @ %s (cluster time) - user %s - truba-mcp %s" % (
            fmt_time(first.now), first.user, __version__))
        lines.append("")
        lines.append(self._inventory_rows(rows_all))
        lines.append("FREE NOW counts only what a new job can actually get (free GPU + enough free cores/memory "
                     "for the partition rule, on healthy nodes). Other users' queued jobs are not visible; "
                     "use truba_recommend for real start estimates.")
        for cluster, snap in snaps.items():
            if not snap.ok:
                continue
            usage = self.advisor.my_usage(snap)
            lines.append("")
            lines.append("[%s] via %s" % (cluster, snap.via))
            mine = "my jobs: %d running (%d cores, %d GPUs), %d pending task(s)" % (
                usage["running_jobs"], usage["running_cpus"], usage["running_gpus"], usage["pending_tasks"])
            if usage["pending_reasons"]:
                mine += " [%s]" % ", ".join("%s x%d" % kv for kv in usage["pending_reasons"].items())
            if usage["next_end"]:
                mine += "; next job ends by %s" % fmt_time(usage["next_end"])
            lines.append("  " + mine)
            limit_lines = self._limit_lines(snap)
            if limit_lines:
                lines.append("  limits: " + "; ".join(limit_lines))
            problems = [n for n in snap.nodes.values() if n.excluded]
            if problems:
                lines.append("  avoiding: " + ", ".join("%s (%s)" % (n.name, n.excluded) for n in sorted(
                    problems, key=lambda n: natural_key(n.name))))
            down = sum(1 for n in snap.nodes.values() if not n.in_service)
            if down:
                lines.append("  %d of %d nodes out of service (truba_nodes for reasons)" % (down, len(snap.nodes)))
            for resv in snap.reservations:
                lines.append("  reservation %s: %s -> %s flags=%s" % (
                    resv["name"], fmt_time(resv["start"]), fmt_time(resv["end"]), ",".join(resv["flags"])))
        lines += self._unreachable(snaps)
        return "\n".join(lines), data

    def t_free(self, args: Dict[str, Any]) -> Tuple[str, Any]:
        snaps = self._snaps(args, with_limits=False)
        kind = args.get("kind") or "all"
        model = (args.get("gpu_model") or "").upper()
        rows: List[Dict[str, Any]] = []
        node_rows: List[List[Any]] = []
        node_data: List[Dict[str, Any]] = []
        for cluster, snap in snaps.items():
            if not snap.ok:
                continue
            if args.get("partition") and args["partition"] not in snap.partitions:
                continue
            parts = [args["partition"]] if args.get("partition") else list(snap.partitions)
            seen = set()
            for part in parts:
                for row in self.advisor.inventory(snap, part):
                    if kind != "all" and row["kind"] != kind:
                        continue
                    if model and (row["gpu_model"] or "").upper() != model:
                        continue
                    rows.append(row)
                rules = self.advisor.rules(part)
                cpg = rules.get("cpus_per_gpu")
                for node in snap.partition_nodes(part):
                    if node.name in seen or not node.in_service:
                        continue
                    if kind == "gpu" and not node.gpus or kind == "cpu" and node.gpus:
                        continue
                    if model and node.gpu_model.upper() != model:
                        continue
                    if node.free_cpus <= 0 and node.free_gpus <= 0:
                        continue
                    if node.free_gpus < int(args.get("min_gpus") or 0) or node.free_cpus < int(args.get("min_cpus") or 0):
                        continue
                    if node.free_mem_mb < float(args.get("min_mem_gb") or 0) * 1024:
                        continue
                    seen.add(node.name)
                    note = node.excluded
                    if not note and node.free_gpus and cpg and node.free_cpus < cpg:
                        note = "stranded on %s: %d free cores < %d per GPU%s" % (
                            part, node.free_cpus, cpg, " (usable via debug)" if "debug" in node.partitions and part != "debug" else "")
                    node_rows.append([cluster, node.name, node.gpu_model or "-",
                                      "%d/%d" % (node.free_gpus, node.gpus) if node.gpus else "-",
                                      "%d/%d" % (node.free_cpus, node.cpus), fmt_mem(node.free_mem_mb),
                                      ",".join(node.partitions), ",".join(node.features), note])
                    node_data.append(node.to_dict())
        if not rows and not node_rows:
            raise ToolError("nothing matches these filters (check partition / gpu_model spelling with truba_status)")
        lines = [self._inventory_rows(rows)]
        if args.get("show_nodes", True) and node_rows:
            limit = self._max_rows(args)
            node_rows.sort(key=lambda r: (-int(str(r[3]).split("/")[0]) if r[3] != "-" else 0,
                                          -int(str(r[4]).split("/")[0]), natural_key(r[1])))
            lines.append("")
            lines.append("Nodes with free resources (%d%s):" % (
                len(node_rows), ", showing %d" % limit if len(node_rows) > limit else ""))
            lines.append(table(["CLUSTER", "NODE", "GPU", "GPU free", "CORES free", "MEM free", "PARTITIONS",
                                "FEATURES", "NOTE"], node_rows[:limit]))
        lines += self._unreachable(snaps)
        return "\n".join(lines), {"summary": rows, "nodes": node_data[: self._max_rows(args)]}

    # ------------------------------------------------------------------ recommend / estimate
    def _request(self, args: Dict[str, Any]) -> Request:
        try:
            time_s = parse_duration(args["time"]) if args.get("time") not in (None, "") else None
        except ValueError as exc:
            raise ToolError(str(exc))
        mem_mb = float(args["mem_gb"]) * 1024.0 if args.get("mem_gb") else None
        for part in list(args.get("partitions") or []) + ([args["partition"]] if args.get("partition") else []):
            if not NAME_RE.match(part):
                raise ToolError("invalid partition name %r" % part)
        if args.get("constraint") and not re.match(r"^[A-Za-z0-9_&|*\[\]().,-]+$", args["constraint"]):
            raise ToolError("invalid constraint expression")
        if args.get("workdir") and not PATH_RE.match(args["workdir"]):
            raise ToolError("workdir must be an absolute path without spaces or shell characters")
        partitions = list(args.get("partitions") or [])
        if args.get("partition"):
            partitions.append(args["partition"])
        return Request(
            gpus=int(args.get("gpus") or 0), cpus=args.get("cpus"), mem_mb=mem_mb, time_s=time_s,
            nodes=int(args.get("nodes") or 1), count=int(args.get("count") or 1),
            min_gpu_mem_gb=float(args.get("min_gpu_mem_gb") or 0), gpu_models=args.get("gpu_models"),
            clusters=[args["cluster"]] if args.get("cluster") else None, partitions=partitions or None,
            exclude_partitions=args.get("exclude_partitions"), constraint=args.get("constraint"),
            workdir=args.get("workdir"), objective=args.get("objective"),
            scale_time=args.get("scale_time", True) is not False, qos=args.get("qos"),
            allow_chain=bool(args.get("allow_chain")),
        )

    @staticmethod
    def _describe_request(req: Request) -> str:
        bits = []
        bits.append("%d GPU" % req.gpus if req.gpus else "CPU job")
        if req.cpus:
            bits.append("%d cores" % req.cpus)
        if req.mem_mb:
            bits.append(fmt_mem(req.mem_mb))
        bits.append("%s%s" % (fmt_slurm_time(req.time_s or 3600), "" if req.time_s else " (default)"))
        if req.nodes > 1:
            bits.append("%d nodes" % req.nodes)
        if req.count > 1:
            bits.append("x%d jobs" % req.count)
        if req.min_gpu_mem_gb:
            bits.append(">=%g GB/GPU" % req.min_gpu_mem_gb)
        if req.gpu_models:
            bits.append("models %s" % "/".join(req.gpu_models))
        return ", ".join(bits)

    def _option_lines(self, idx: int, opt: Option) -> List[str]:
        when = "starts now" if (opt.wait_s or 0) < 90 else "starts in ~%s" % human_duration(opt.wait_s)
        if opt.estimate and opt.estimate.start and (opt.wait_s or 0) >= 90:
            when += " (%s on %s)" % (fmt_time(opt.estimate.start), opt.estimate.nodes)
        source = {"scheduler": "scheduler estimate", "free-now": "free resources, not confirmed by scheduler",
                  "assumed": "unknown queue, assumed"}.get(opt.wait_source, opt.wait_source)
        total = (opt.wait_s or 0) * opt.segments + (opt.runtime_s or 0)
        head = "#%d %s - %s [%s]; runs %s; done in ~%s" % (
            idx, opt.label, when, source, human_duration(opt.runtime_s), human_duration(total))
        lines = [head, "   flags:  %s" % " ".join(opt.flags())]
        where = "ssh %s" % opt.submit_host if opt.submit_host else "this login node"
        lines.append("   where:  submit on the %s cluster (%s)%s" % (
            opt.cluster, where, ", from %s" % opt.workdir if opt.workdir else ""))
        facts = ["%d such job(s) fit in free resources now" % opt.fit_now]
        if opt.headroom is not None:
            facts.append("your limits allow %d more now" % opt.headroom)
        if opt.max_concurrent is not None:
            facts.append("max %d concurrent" % opt.max_concurrent)
        if opt.gpu_model:
            facts.append("%g GB/GPU" % opt.gpu_mem_gb)
        lines.append("   facts:  " + "; ".join(facts))
        for note in opt.notes:
            lines.append("   note:   " + note)
        return lines

    def t_recommend(self, args: Dict[str, Any]) -> Tuple[str, Any]:
        req = self._request(args)
        snaps = self._snaps(args)
        result = self.advisor.recommend(req, snaps, bool(args.get("refresh")))
        ranked: List[Option] = result["options"]
        feasible = [o for o in ranked if o.feasible]
        rejected = [o for o in ranked if not o.feasible]
        max_options = int(args.get("max_options") or self.cfg.get("advisor.max_options", 6))
        lines = ["Request: %s - objective %s" % (self._describe_request(req), result["objective"]), ""]
        if not feasible:
            lines.append("No partition can run this request as asked.")
        for idx, opt in enumerate(feasible[:max_options], 1):
            lines += self._option_lines(idx, opt)
            lines.append("")
        if len(feasible) > max_options:
            lines.append("(+%d more feasible option(s); raise max_options to see them)" % (len(feasible) - max_options))
        plan = result["plan"]
        plan_data = None
        if plan:
            lines.append("Plan for %d jobs (minimise the finish time of the last job):" % req.count)
            plan_data = {"makespan_s": plan["makespan_s"], "notes": plan["notes"], "assignments": []}
            for item in plan["assignments"]:
                opt = item["option"]
                lines.append("  - %d job(s) on %s, %d at a time, last one done in ~%s: %s" % (
                    item["jobs"], opt.label, item["concurrent"], human_duration(item["finish_s"]),
                    " + ".join(item["array_flags"])))
                plan_data["assignments"].append({
                    "cluster": opt.cluster, "partition": opt.partition, "gpu_model": opt.gpu_model, "jobs": item["jobs"],
                    "concurrent": item["concurrent"], "finish_s": int(item["finish_s"]),
                    "array_flags": item["array_flags"], "sbatch_flags": opt.flags()})
            if plan["makespan_s"] is not None:
                lines.append("  everything done in ~%s" % human_duration(plan["makespan_s"]))
            lines += ["  note: " + n for n in plan["notes"]]
            lines.append("")
        if result["insights"]:
            lines.append("Insights:")
            lines += ["  - " + tip for tip in result["insights"]]
            lines.append("")
        if rejected and args.get("show_infeasible", True):
            lines.append("Not possible:")
            for opt in rejected:
                lines.append("  - %s: %s" % (opt.label, "; ".join(opt.blockers)))
        lines += self._unreachable(snaps)
        lines.append("Start times are the scheduler's current plan (upper bounds; they shrink when jobs end early).")
        data = {
            "request": self._describe_request(req), "objective": result["objective"],
            "options": [o.to_dict() for o in feasible[:max_options]],
            "rejected": [{"option": o.label, "blockers": o.blockers} for o in rejected],
            "plan": plan_data, "insights": result["insights"],
        }
        return "\n".join(lines).rstrip() + "\n", data

    def _locate_partition(self, partition: str, snaps: Dict[str, Snapshot]) -> str:
        homes = {c for c, s in snaps.items() if s.ok for p in partition.split(",") if p in s.partitions}
        if not homes:
            raise ToolError("partition %r not found (known: %s)" % (partition, ", ".join(
                "%s/%s" % (c, p) for c, s in snaps.items() if s.ok for p in s.partitions)))
        if len(homes) > 1:
            raise ToolError("partitions %r span several clusters; pass one cluster's partitions" % partition)
        return homes.pop()

    def t_estimate(self, args: Dict[str, Any]) -> Tuple[str, Any]:
        partition = args["partition"]
        if not re.match(r"^[A-Za-z0-9_.+,-]+$", partition):
            raise ToolError("invalid partition")
        snaps = self._snaps(args)
        cluster = self._locate_partition(partition, snaps)
        try:
            times = [parse_duration(t) for t in (args.get("times") or [])]
            base_time = parse_duration(args["time"]) if args.get("time") not in (None, "") else None
        except ValueError as exc:
            raise ToolError(str(exc))
        flag_sets: List[List[str]] = []
        if args.get("raw_flags"):
            raw = [str(f) for f in args["raw_flags"]]
            bad = [f for f in raw if not FLAG_RE.match(f) or f.startswith(("--wrap", "--test-only"))]
            if bad:
                raise ToolError("unsupported flag(s): %s (use --name=value form)" % ", ".join(bad))
            if not any(f.startswith(("--partition", "-p")) for f in raw):
                raw.insert(0, "--partition=%s" % partition)
            base = [f for f in raw if not f.startswith(("--time", "-t"))]
            if times:
                flag_sets = [base + ["--time=%s" % fmt_slurm_time(t)] for t in times if t]
            else:
                flag_sets = [raw]
        else:
            gpus = int(args.get("gpus") or 0)
            nodes = int(args.get("nodes") or 1)
            base = ["--partition=%s" % partition, "--nodes=%d" % nodes,
                    "--ntasks-per-node=1" if nodes > 1 else "--ntasks=1"]
            if args.get("cpus"):
                base.append("--cpus-per-task=%d" % int(args["cpus"]))
            elif gpus and self.advisor.rules(partition).get("cpus_per_gpu"):
                base.append("--cpus-per-task=%d" % (self.advisor.rules(partition)["cpus_per_gpu"] * gpus))
            if gpus:
                base.append("--gres=gpu:%d" % gpus)
            if args.get("mem_gb"):
                base.append("--mem=%dM" % int(float(args["mem_gb"]) * 1024))
            if args.get("constraint"):
                if not re.match(r"^[A-Za-z0-9_&|*\[\]().,-]+$", args["constraint"]):
                    raise ToolError("invalid constraint expression")
                base.append("--constraint=%s" % args["constraint"])
            if args.get("exclude"):
                names = [n for n in args["exclude"] if NAME_RE.match(str(n))]
                base.append("--exclude=%s" % ",".join(names))
            if args.get("qos"):
                base.append("--qos=%s" % args["qos"])
            all_times = [t for t in ([base_time] + times) if t] or [3600]
            flag_sets = [base + ["--time=%s" % fmt_slurm_time(t)] for t in sorted(set(all_times))]
        workdir = args.get("workdir") or self.slurm.default_workdir(cluster)
        if workdir and not PATH_RE.match(workdir):
            raise ToolError("workdir must be an absolute path without spaces or shell characters")
        estimates = self.slurm.test_only(cluster, flag_sets, workdir, refresh=True)
        rows = []
        for est in estimates:
            time_flag = next((f.split("=", 1)[1] for f in est.flags if f.startswith("--time=")), "?")
            if est.ok:
                rows.append([time_flag, fmt_time(est.start), human_duration(est.wait_s), est.nodes, est.cpus, "ok"])
            else:
                rows.append([time_flag, "-", "-", "-", "-", "REJECTED: " + est.error])
        lines = ["Scheduler dry run on %s (nothing submitted): sbatch --test-only %s" % (
            cluster, " ".join(f for f in flag_sets[0] if not f.startswith("--time="))), "",
            table(["--time", "START", "WAIT", "NODE", "CORES", "RESULT"], rows),
            "", "Estimates include jobs already queued (also your own) and are upper bounds."]
        limit, _used = self.advisor.cpu_limit(snaps[cluster])
        cores = max([e.cpus for e in estimates if e.ok] or [0])
        if limit is not None and cores > limit:
            lines.append("WARNING: the scheduler dry run ignores account limits. This request needs %d cores but "
                         "your account limit on %s is %d, so the real job would pend forever (AssocGrpCpuLimit)." % (
                             cores, cluster, limit))
        return "\n".join(lines), {"cluster": cluster, "estimates": [e.to_dict() for e in estimates]}

    # ------------------------------------------------------------------ queue / job / logs
    def t_queue(self, args: Dict[str, Any]) -> Tuple[str, Any]:
        snaps = self._snaps(args)
        want = args.get("state") or "all"
        rows: List[List[Any]] = []
        jobs_data = []
        reasons: Counter = Counter()
        lines: List[str] = []
        for cluster, snap in snaps.items():
            if not snap.ok:
                continue
            if snap.jobs_error:
                lines.append("! %s: squeue failed: %s" % (cluster, snap.jobs_error))
            for job in sorted(snap.jobs, key=lambda j: (not j.running, -j.priority, j.job_id)):
                if want == "running" and not job.running or want == "pending" and not job.pending:
                    continue
                if job.pending:
                    reasons[job.reason] += job.task_count
                    when = "est. start %s" % fmt_time(job.start) if job.start else ""
                    used = "limit %s" % human_duration(job.time_limit_s)
                else:
                    when = "ends by %s" % fmt_time(job.end) if job.end else ""
                    used = "%s of %s" % (human_duration(job.time_used_s), human_duration(job.time_limit_s))
                rows.append([cluster, job.display_id, job.name[:28], job.partition, job.state,
                             job.reason if job.pending else job.nodelist, job.gpus or "-", job.cpus, used, when])
                jobs_data.append(job.to_dict())
        if not rows:
            lines.insert(0, "No %sjobs in the queue." % ("" if want == "all" else want + " "))
        else:
            lines.insert(0, table(["CLUSTER", "JOB", "NAME", "PARTITION", "STATE", "REASON/NODE", "GPU", "CORES",
                                   "TIME", "WHEN"], rows[: self._max_rows(args)], right=(6, 7)))
            if len(rows) > self._max_rows(args):
                lines.append("(%d more rows)" % (len(rows) - self._max_rows(args)))
        if reasons:
            lines.append("")
            lines.append("Why jobs are pending:")
            for reason, count in reasons.most_common():
                meaning, advice = explain_reason(reason)
                lines.append("  - %s (%d task(s)): %s %s" % (reason, count, meaning, advice))
        for cluster, snap in snaps.items():
            if snap.ok and snap.jobs:
                limits = self._limit_lines(snap)
                if limits:
                    lines.append("[%s] %s" % (cluster, "; ".join(limits)))
        lines += self._unreachable(snaps)
        return "\n".join(lines), {"jobs": jobs_data, "pending_reasons": dict(reasons)}

    def _find_job(self, job_id: str, clusters: List[str]) -> Tuple[Optional[str], List[Dict[str, str]]]:
        for cluster in clusters:
            try:
                res = self.runner.run(cluster, ["scontrol", "show", "job", "-o", job_id])
            except RunnerError:
                continue
            records = [parse_kv_line(line) for line in res.out.splitlines() if line.startswith("JobId=")]
            if res.ok and records:
                return cluster, records
        return None, []

    def t_job(self, args: Dict[str, Any]) -> Tuple[str, Any]:
        job_id = str(args["job_id"]).strip()
        if not JOB_ID_RE.match(job_id):
            raise ToolError("job_id must look like 1702791 or 1702791_3")
        clusters = self._clusters(args)
        cluster, records = self._find_job(job_id, clusters)
        hist = []
        hist_cluster = cluster
        for name in ([cluster] if cluster else clusters):
            found, _err = self.slurm.history(name, 1, refresh=True, job_ids=[job_id])
            if found:
                hist, hist_cluster = found, name
                break
        if not records and not hist:
            raise ToolError("job %s not found on %s (sacct keeps finished jobs; check the id and cluster)" % (
                job_id, ", ".join(clusters)))
        cluster = cluster or hist_cluster or clusters[0]
        lines: List[str] = []
        data: Dict[str, Any] = {"cluster": cluster, "job_id": job_id}
        rec = records[0] if records else {}
        if rec:
            state = rec.get("JobState", "?")
            lines.append("Job %s (%s) on %s: %s" % (job_id, rec.get("JobName", "?"), cluster, state))
            if len(records) > 1:
                lines.append("  array with %d visible record(s): %s" % (
                    len(records), dict(Counter(r.get("JobState", "?") for r in records))))
            lines.append("  partition %s, QoS %s, account %s, priority %s" % (
                rec.get("Partition"), rec.get("QOS"), rec.get("Account"), rec.get("Priority")))
            lines.append("  resources: %s" % (rec.get("AllocTRES") if rec.get("AllocTRES", "(null)") != "(null)"
                                              else rec.get("ReqTRES", "?")))
            lines.append("  time: ran %s of %s; submitted %s, start %s, end %s" % (
                rec.get("RunTime"), rec.get("TimeLimit"), rec.get("SubmitTime"), rec.get("StartTime"), rec.get("EndTime")))
            if rec.get("NodeList") and rec.get("NodeList") != "(null)":
                lines.append("  node(s): %s" % rec["NodeList"])
            if rec.get("ExcNodeList", "(null)") != "(null)":
                lines.append("  excluded nodes: %s" % rec["ExcNodeList"])
            if rec.get("Dependency", "(null)") != "(null)":
                lines.append("  dependency: %s" % rec["Dependency"])
            lines.append("  script: %s" % rec.get("Command"))
            lines.append("  workdir: %s" % rec.get("WorkDir"))
            lines.append("  stdout: %s" % rec.get("StdOut"))
            if rec.get("StdErr") != rec.get("StdOut"):
                lines.append("  stderr: %s" % rec.get("StdErr"))
            if state == "PENDING":
                meaning, advice = explain_reason(rec.get("Reason", ""))
                lines.append("  pending because %s: %s %s" % (rec.get("Reason"), meaning, advice))
            data["scontrol"] = {k: rec.get(k) for k in (
                "JobState", "Reason", "Partition", "NodeList", "RunTime", "TimeLimit", "StartTime", "EndTime",
                "ReqTRES", "AllocTRES", "Command", "WorkDir", "StdOut", "StdErr", "QOS", "Account", "Restarts")}
            if state == "RUNNING":
                raw_id = rec.get("JobId", job_id)
                stat = self.runner.run(cluster, ["sstat", "-a", "-n", "-P", "-j", raw_id,
                                                 "--format=JobID,AveCPU,MaxRSS,TRESUsageInMax"])
                if stat.ok and stat.out.strip():
                    lines.append("  live usage (per step):")
                    for row in stat.out.strip().splitlines():
                        cols = row.split("|")
                        if len(cols) >= 3 and not cols[0].endswith(".extern"):
                            try:
                                rss = fmt_mem(parse_mem_mb(cols[2] or "0", default_unit="K"))
                            except ValueError:
                                rss = cols[2]
                            lines.append("    %s: cpu time %s, peak memory %s" % (cols[0], cols[1], rss))
        if hist:
            job = hist[-1] if len(hist) == 1 else next((h for h in hist if h.job_id == job_id), hist[-1])
            if not rec:
                lines.append("Job %s (%s) on %s: %s (exit %s)" % (job.job_id, job.name, hist_cluster, job.state, job.exit_code))
                lines.append("  partition %s, %d cores, %d GPU, node(s) %s" % (
                    job.partition, job.cpus, job.gpus, ",".join(job.nodes) or "-"))
                lines.append("  ran %s of %s; waited %s in queue; workdir %s" % (
                    human_duration(job.elapsed_s), human_duration(job.timelimit_s), human_duration(job.wait_s), job.workdir))
            if job.finished or job.cpu_eff is not None:
                lines.append("  efficiency: cpu %s, memory %s (peak %s of %s), time %s of limit%s" % (
                    pct(job.cpu_eff), pct(job.mem_eff), fmt_mem(job.max_rss_mb), fmt_mem(job.req_mem_mb),
                    pct(job.time_eff), ", gpu util %s" % pct(job.gpu_util) if job.gpu_util is not None else ""))
            if job.state in JOB_STATES and job.state != "COMPLETED":
                lines.append("  %s: %s" % (job.state, JOB_STATES[job.state]))
            data["accounting"] = job.to_dict()
        raw_id = rec.get("JobId") or (hist[-1].raw_id if hist else "") or job_id
        gpu_log = self._gpu_log_summary(cluster, raw_id)
        if gpu_log:
            lines.append("  " + gpu_log["text"])
            data["gpu_log"] = gpu_log
        if args.get("logs"):
            text, _ = self.t_logs({"job_id": job_id, "cluster": cluster})
            lines += ["", text]
        return "\n".join(lines), data

    def _gpu_log_summary(self, cluster: str, raw_job_id: str) -> Optional[Dict[str, Any]]:
        """Summarise the nvidia-smi CSV written by scripts generated with gpu_monitor=true."""
        directory = self.runner.expand(cluster, str(self.cfg.get("script.gpu_monitor_dir") or ""))
        if not directory or not JOB_ID_RE.match(str(raw_job_id)):
            return None
        res = self.runner.tail_file(cluster, "%s/%s-%s.csv" % (directory.rstrip("/"), cluster, raw_job_id), 2000)
        if not res.ok or not res.out.strip():
            return None
        util: List[float] = []
        mem: List[float] = []
        total = 0.0
        for line in res.out.splitlines():
            cols = [c.strip() for c in line.split(",")]
            if len(cols) >= 5:
                try:
                    util.append(float(cols[2]))
                    mem.append(float(cols[3]))
                    total = max(total, float(cols[4]))
                except ValueError:
                    continue
        if not util:
            return None
        summary = {"samples": len(util), "util_mean": sum(util) / len(util), "util_max": max(util),
                   "mem_peak_mb": max(mem), "mem_total_mb": total}
        summary["text"] = "GPU log: mean util %d%%, peak memory %s of %s (%d samples)" % (
            round(summary["util_mean"]), fmt_mem(summary["mem_peak_mb"]), fmt_mem(total), len(util))
        if total and max(mem) / total < 0.4:
            summary["text"] += " -> under 40% of GPU memory used: larger batches or pack more runs per GPU"
        return summary

    def _check_read_path(self, path: str) -> None:
        if not PATH_RE.match(path) or ".." in path.split("/"):
            raise ToolError("path must be absolute, without spaces, shell characters or '..'")
        prefixes = self.cfg.get("permissions.read_prefixes") or []
        if prefixes and not any((path.rstrip("/") + "/").startswith(p) for p in prefixes):
            raise ToolError("path is outside permissions.read_prefixes (%s)" % ", ".join(prefixes))

    def t_logs(self, args: Dict[str, Any]) -> Tuple[str, Any]:
        lines_n = min(int(args.get("lines") or 60), int(self.cfg.get("output.max_log_lines", 200)))
        stream = args.get("stream") or "both"
        clusters = self._clusters(args)
        paths: List[Tuple[str, str]] = []
        cluster = clusters[0]
        if args.get("path"):
            self._check_read_path(args["path"])
            paths.append(("file", args["path"]))
        elif args.get("job_id"):
            job_id = str(args["job_id"]).strip()
            if not JOB_ID_RE.match(job_id):
                raise ToolError("job_id must look like 1702791 or 1702791_3")
            found, records = self._find_job(job_id, clusters)
            if found:
                cluster = found
                rec = records[0]
                out, err = rec.get("StdOut", ""), rec.get("StdErr", "")
                if stream in ("out", "both") and out:
                    paths.append(("stdout", out))
                if stream in ("err", "both") and err and err != out:
                    paths.append(("stderr", err))
            else:
                for name in clusters:
                    hist, _err = self.slurm.history(name, 1, refresh=True, job_ids=[job_id])
                    if hist and hist[0].workdir:
                        cluster = name
                        paths.append(("stdout (guessed default name)", "%s/slurm-%s.out" % (
                            hist[0].workdir.rstrip("/"), hist[0].raw_id or job_id)))
                        break
                if not paths:
                    raise ToolError("job %s is no longer known to the scheduler; pass the log file with `path`" % job_id)
        else:
            raise ToolError("give job_id or path")
        out_lines: List[str] = []
        data = []
        for label, path in paths:
            self._check_read_path(path)
            res = self.runner.tail_file(cluster, path, lines_n)
            out_lines.append("== %s: %s (last %d lines) ==" % (label, path, lines_n))
            if res.ok:
                out_lines.append(res.out.rstrip() or "(empty)")
            else:
                out_lines.append("cannot read: %s" % (res.err.strip() or "rc=%d" % res.rc))
                if "guessed" in label:
                    out_lines.append("the job used a custom --output; pass the real file with `path`")
            data.append({"stream": label, "path": path, "ok": res.ok, "text": res.out if res.ok else res.err})
        return "\n".join(out_lines), {"cluster": cluster, "logs": data}

    # ------------------------------------------------------------------ history / limits / nodes
    def t_history(self, args: Dict[str, Any]) -> Tuple[str, Any]:
        days = float(args.get("days") or self.cfg.get("history.default_days", 7))
        days = min(days, float(self.cfg.get("history.max_days", 90)))
        jobs = []
        errors = []
        for cluster in self._clusters(args):
            try:
                found, err = self.slurm.history(cluster, days, bool(args.get("refresh")))
            except RunnerError as exc:
                found, err = [], str(exc)
            if err:
                errors.append("! %s: %s" % (cluster, err))
            jobs += found
        if args.get("name"):
            jobs = [j for j in jobs if args["name"].lower() in j.name.lower()]
        if args.get("partition"):
            jobs = [j for j in jobs if j.partition == args["partition"]]
        if args.get("state"):
            jobs = [j for j in jobs if j.state == str(args["state"]).upper()]
        if not jobs:
            return "\n".join(["No jobs in the last %g day(s) match." % days] + errors), {"jobs": 0}
        summary = summarize_history(jobs, self.cfg.get("efficiency") or {}, self.advisor.rules)
        lines = ["Last %g day(s): %d job(s) - %s" % (days, summary["jobs"], ", ".join(
            "%s %d" % kv for kv in sorted(summary["states"].items(), key=lambda kv: -kv[1])))]
        lines.append("Used %.1f GPU-hours and %.1f core-hours; %.1f GPU-hours / %.1f core-hours went into runs "
                     "that failed, timed out or ran out of memory." % (
                         summary["gpu_hours"], summary["core_hours"], summary["wasted_gpu_hours"],
                         summary["wasted_core_hours"]))
        if summary["median_wait_s"]:
            lines.append("Typical queue wait: " + ", ".join(
                "%s %s" % (p, human_duration(w)) for p, w in sorted(summary["median_wait_s"].items())))
        lines.append("")
        rows = []
        shown = summary["groups"][: min(20, self._max_rows(args))]
        for group in shown:
            rows.append([group["name"][:30], group["partition"], group["jobs"],
                         "%d/%d/%d" % (group["completed"], group["failed"], group["timeouts"] + group["oom"]),
                         pct(group["cpu_eff"]), pct(group["mem_eff"]), pct(group["time_eff"]),
                         pct(group["gpu_util"]) if group["gpu_util"] is not None else "-"])
        lines.append(table(["JOB NAME", "PARTITION", "RUNS", "OK/FAIL/LIMIT", "CPU eff", "MEM peak", "TIME peak",
                            "GPU util"], rows, right=(2,)))
        lines.append("(MEM/TIME peak = highest fraction of the request used by a completed run%s)" % (
            "; %d smaller group(s) not shown" % (len(summary["groups"]) - len(shown))
            if len(summary["groups"]) > len(shown) else ""))
        tips = [(g["name"], g["partition"], tip) for g in summary["groups"] for tip in g["tips"]]
        if tips or summary["general"]:
            lines.append("")
            lines.append("Right-sizing advice:")
            lines += ["  - " + tip for tip in summary["general"]]
            lines += ["  - %s @ %s: %s" % tip for tip in tips[:25]]
            if len(tips) > 25:
                lines.append("  (+%d more; filter with name=...)" % (len(tips) - 25))
        bad: Dict[str, str] = {}
        for cluster in self._clusters(args):
            try:
                bad.update({"%s/%s" % (cluster, n): why for n, why in self.advisor.bad_nodes(cluster).items()})
            except RunnerError:
                pass
        if bad:
            lines.append("")
            lines.append("Nodes where your jobs keep failing (auto-excluded by truba_recommend/truba_script):")
            lines += ["  - %s: %s" % kv for kv in sorted(bad.items())]
        fail_nodes = Counter(n for j in jobs if j.state in ("FAILED", "NODE_FAIL", "BOOT_FAIL") for n in j.nodes)
        if fail_nodes:
            lines.append("Failures by node: " + ", ".join("%s x%d" % kv for kv in fail_nodes.most_common(8)))
        show = int(args.get("show_jobs") if args.get("show_jobs") is not None else 10)
        if show > 0:
            lines.append("")
            lines.append("Most recent jobs:")
            recent = [[j.cluster, j.job_id, j.name[:26], j.partition, j.state, human_duration(j.elapsed_s),
                       human_duration(j.timelimit_s), ",".join(j.nodes)[:20] or "-", fmt_time(j.start)]
                      for j in sorted(jobs, key=lambda j: j.submit or j.start or _dt.datetime.min, reverse=True)[:show]]
            lines.append(table(["CLUSTER", "JOB", "NAME", "PARTITION", "STATE", "RAN", "LIMIT", "NODE", "START"], recent))
        lines += errors
        summary["bad_nodes"] = bad
        return "\n".join(lines), summary

    def t_limits(self, args: Dict[str, Any]) -> Tuple[str, Any]:
        snaps = self._snaps(args)
        lines: List[str] = []
        data: Dict[str, Any] = {}
        for cluster, snap in snaps.items():
            if not snap.ok:
                continue
            lines.append("[%s] user %s - Slurm %s" % (cluster, snap.user, snap.conf.get("SLURM_VERSION", "?")))
            for item in self._limit_lines(snap) or ["no account limits visible"]:
                lines.append("  " + item)
            for assoc in snap.assocs:
                for key, (limit, used) in assoc.grp_tres.items():
                    if limit is not None and key != "cpu":
                        lines.append("  account %s %s limit %g (used %s)" % (assoc.account, key, limit, used))
            rows = []
            for part in snap.partitions.values():
                rules = self.advisor.rules(part.name)
                rule = []
                if rules.get("gpu_required"):
                    rule.append("GPU jobs only")
                if rules.get("cpus_per_gpu"):
                    rule.append("exactly %d cores per GPU" % rules["cpus_per_gpu"])
                if rules.get("cores_per_node"):
                    rule.append("%s cores per node" % "/".join(str(c) for c in rules["cores_per_node"]))
                rows.append([part.name + ("*" if part.default else ""), fmt_slurm_time(part.max_time_s),
                             fmt_slurm_time(part.default_time_s), fmt_mem(part.def_mem_per_cpu),
                             fmt_mem(part.max_mem_per_cpu), part.priority_tier, "; ".join(rule) or "-"])
            lines.append(table(["  PARTITION", "MAXTIME", "DEFAULT TIME", "MEM/core", "MAX MEM/core", "TIER", "SUBMIT RULES"],
                               [["  " + str(r[0])] + r[1:] for r in rows]))
            prefixes = self.cfg.cluster(cluster).get("workdir_prefixes") or []
            if prefixes:
                lines.append("  jobs must be submitted from a directory under %s" % ", ".join(prefixes))
            lines.append("  job arrays: indexes 0-%d (MaxArraySize=%d)" % (snap.max_array_size - 1, snap.max_array_size))
            weights = {k[len("PriorityWeight"):]: v for k, v in snap.conf.items()
                       if k.startswith("PriorityWeight") and v not in ("0", "(null)")}
            if weights:
                lines.append("  priority = " + " + ".join("%s x%s" % kv for kv in sorted(weights.items())) + (
                    " (fair-share has no weight: past usage does not lower your priority)"
                    if "FairShare" not in weights else ""))
            sched = snap.conf.get("SchedulerParameters", "")
            window = re.search(r"bf_window=(\d+)", sched)
            if window:
                lines.append("  backfill looks %s ahead: jobs with a short --time slip into gaps" % human_duration(
                    int(window.group(1)) * 60))
            qos_rows = [[q["name"], q["priority"], fmt_slurm_time(q["max_wall_s"]) if q["max_wall_s"] else "-",
                         q["max_jobs_pu"] or "-", q["max_submit_pu"] or "-",
                         ",".join("%s=%s" % kv for kv in q["grp_tres"].items()) or "-"]
                        for q in snap.qos.values()
                        if q["name"] in snap.partitions or q["name"] in ("normal", "short", "debug")
                        or q["max_jobs_pu"] or q["max_wall_s"]]
            if qos_rows:
                lines.append(table(["  QOS", "PRIORITY", "MAX WALL", "MAX RUNNING/USER", "MAX QUEUED/USER", "GROUP TRES"],
                                   [["  " + str(r[0])] + r[1:] for r in qos_rows]))
            lines.append("")
            data[cluster] = {"assocs": [a.to_dict() for a in snap.assocs], "qos": snap.qos,
                             "partitions": [p.to_dict() for p in snap.partitions.values()],
                             "rules": {p: self.advisor.rules(p) for p in snap.partitions},
                             "max_array_size": snap.max_array_size, "headroom": self._limit_lines(snap)}
        lines += self._unreachable(snaps)
        return "\n".join(lines).rstrip(), data

    def t_nodes(self, args: Dict[str, Any]) -> Tuple[str, Any]:
        snaps = self._snaps(args, with_jobs=False, with_limits=False)
        view = args.get("view") or ("all" if args.get("nodes") else "problems")
        wanted = set(expand_hostlist(args.get("nodes"))) if args.get("nodes") else None
        rows: List[List[Any]] = []
        data = []
        for cluster, snap in snaps.items():
            if not snap.ok:
                continue
            nodes = snap.partition_nodes(args["partition"]) if args.get("partition") else sorted(
                snap.nodes.values(), key=lambda n: natural_key(n.name))
            for node in nodes:
                if wanted is not None and node.name not in wanted:
                    continue
                if wanted is None:
                    if view == "problems" and node.in_service and not node.excluded and not node.degraded:
                        continue
                    if view == "gpu" and not node.gpus:
                        continue
                note = node.excluded or node.reason or ("degraded" if node.degraded else "")
                rows.append([cluster, node.name, node.raw_state, node.gpu_model or "-",
                             "%d/%d" % (node.free_gpus, node.gpus) if node.gpus else "-",
                             "%d/%d" % (node.free_cpus, node.cpus), fmt_mem(node.free_mem_mb),
                             ",".join(node.partitions), note])
                data.append(node.to_dict())
        if not rows:
            return ("No problem nodes: everything is in service." if view == "problems" else "No nodes match."), {"nodes": []}
        limit = self._max_rows(args)
        lines = [table(["CLUSTER", "NODE", "STATE", "GPU", "GPU free", "CORES free", "MEM free", "PARTITIONS", "NOTE"],
                       rows[:limit])]
        if len(rows) > limit:
            lines.append("(%d more; raise limit or filter by partition)" % (len(rows) - limit))
        if view == "problems":
            states = Counter(r[2] for r in rows)
            lines.append("%d problem node(s): %s" % (len(rows), ", ".join("%s x%d" % kv for kv in states.most_common())))
        lines += self._unreachable(snaps)
        return "\n".join(lines), {"nodes": data[:limit]}

    # ------------------------------------------------------------------ script / validate
    def _scheduler_check(self, cluster: str, flags: List[str], workdir: Optional[str]) -> Dict[str, Any]:
        est = self.slurm.test_only(cluster, [flags], workdir or self.slurm.default_workdir(cluster), refresh=True)[0]
        if est.ok:
            text = "scheduler accepts it; estimated start %s (in %s) on %s" % (
                fmt_time(est.start), human_duration(est.wait_s), est.nodes)
        else:
            text = "scheduler REJECTS it: %s" % est.error
        return {"ok": est.ok, "text": text, "estimate": est.to_dict()}

    def t_script(self, args: Dict[str, Any]) -> Tuple[str, Any]:
        req = self._request(args)
        snaps = self._snaps(args)
        result = self.advisor.recommend(req, snaps)
        feasible = [o for o in result["options"] if o.feasible]
        if not feasible:
            reasons = "; ".join("%s: %s" % (o.label, ", ".join(o.blockers)) for o in result["options"][:6])
            raise ToolError("no partition can run this request: %s" % (reasons or "no candidates"))
        index = int(args.get("option") or 1)
        if index > len(feasible):
            raise ToolError("option %d does not exist (only %d feasible options)" % (index, len(feasible)))
        opt = feasible[index - 1]
        scfg = dict(self.cfg.get("script") or {})
        scfg["bad_node_marker"] = self.cfg.get("bad_nodes.marker_file") or ""
        spec = dict(args)
        spec["gpus"], spec["cpus"] = opt.gpus, opt.cpus
        if args.get("array"):
            numbers = [int(n) for n in re.findall(r"\d+", str(args["array"]).split("%", 1)[0])]
            limit = snaps[opt.cluster].max_array_size
            if numbers and max(numbers) >= limit:
                raise ToolError("array index %d is not allowed: MaxArraySize=%d (indexes 0-%d). Use array_values "
                                "to map small indexes to your values." % (max(numbers), limit, limit - 1))
        if args.get("array_values") and len(args["array_values"]) > snaps[opt.cluster].max_array_size:
            raise ToolError("array_values has %d entries but MaxArraySize is %d; split it into several scripts" % (
                len(args["array_values"]), snaps[opt.cluster].max_array_size))
        flags = opt.flags(with_chdir=bool(args.get("workdir")))
        save_path = args.get("save_path")
        script_name = save_path or "%s.sh" % (args.get("job_name") or "job")
        try:
            text = generate(spec, scfg, flags, opt.cluster, self._submit_line(opt, script_name), opt.notes)
        except ValueError as exc:
            raise ToolError(str(exc))
        report = lint(text, snaps, self.advisor, opt.workdir)
        check = None
        if self.cfg.get("advisor.use_test_only", True):
            check = self._scheduler_check(opt.cluster, headers_to_flags(report["options"]), opt.workdir)
        lines = ["Script for %s (%s):" % (opt.label, "option %d of %d" % (index, len(feasible))), "",
                 "```bash", text.rstrip(), "```", ""]
        if check:
            lines.append("Check: " + check["text"])
        findings = [f for f in report["findings"] if f.level != "tip"]
        for finding in findings:
            lines.append("%s: %s%s" % (finding.level.upper(), finding.message, " -> " + finding.fix if finding.fix else ""))
        saved = None
        if save_path:
            self._check_write_path(save_path)
            self.runner.write_file(opt.cluster, save_path, text, 0o755)
            saved = save_path
            lines.append("Saved to %s" % save_path)
        lines.append("Submit: %s" % self._submit_line(opt, script_name))
        if (self.cfg.get("script.log_dir") or args.get("log_dir")):
            lines.append("Create the log directory first (mkdir -p); SLURM will not.")
        if len(feasible) > 1:
            lines.append("Alternatives: " + "; ".join("option %d = %s (%s)" % (
                i + 1, o.label, "now" if (o.wait_s or 0) < 90 else "in ~" + human_duration(o.wait_s))
                for i, o in enumerate(feasible[:5]) if i != index - 1))
        return "\n".join(lines), {
            "script": text, "option": opt.to_dict(), "saved": saved, "scheduler_check": check,
            "findings": [f.to_dict() for f in report["findings"]],
        }

    def _submit_line(self, opt: Option, script: str) -> str:
        cmd = "sbatch %s" % script
        if opt.workdir:
            cmd = "cd %s && %s" % (opt.workdir, cmd)
        if opt.submit_host:
            return "ssh %s 'bash -lc \"%s\"'" % (opt.submit_host, cmd)
        return cmd

    def _check_write_path(self, path: str) -> None:
        if not self.cfg.get("permissions.allow_write", False):
            raise ToolError("writing files is disabled; set permissions.allow_write=true or save the text yourself")
        if not PATH_RE.match(path) or ".." in path.split("/"):
            raise ToolError("save_path must be absolute, without spaces, shell characters or '..'")
        prefixes = self.cfg.get("permissions.write_prefixes") or []
        if not any(path.startswith(p) for p in prefixes):
            raise ToolError("save_path must be under one of: %s" % ", ".join(prefixes))

    def _read_script(self, path: str, clusters: List[str]) -> Tuple[str, str]:
        self._check_read_path(path)
        last = "no cluster reachable"
        for cluster in clusters:
            res = self.runner.tail_file(cluster, path, 5000)
            if res.ok:
                return res.out, cluster
            last = res.err.strip() or "rc=%d" % res.rc
        raise ToolError("cannot read %s: %s" % (path, last))

    def t_validate(self, args: Dict[str, Any]) -> Tuple[str, Any]:
        if args.get("script"):
            text = str(args["script"])
        elif args.get("path"):
            text, _ = self._read_script(args["path"], self.runner.clusters())
        else:
            raise ToolError("give path or script")
        snaps = self._snaps(args)
        workdir = args.get("workdir")
        if not workdir and args.get("path"):
            workdir = args["path"].rsplit("/", 1)[0]
        report = lint(text, snaps, self.advisor, workdir)
        lines = []
        order = {"error": 0, "warning": 1, "tip": 2}
        for finding in sorted(report["findings"], key=lambda f: order[f.level]):
            lines.append("%s: %s%s" % (finding.level.upper(), finding.message, "\n    fix: " + finding.fix if finding.fix else ""))
        check = None
        if report["cluster"] and args.get("scheduler_check", True) and self.cfg.get("advisor.use_test_only", True):
            flags = headers_to_flags(report["options"])
            chdir = report["options"].get("chdir") or workdir
            prefixes = self.cfg.cluster(report["cluster"]).get("workdir_prefixes") or []
            if chdir and prefixes and not any(chdir.startswith(p) for p in prefixes):
                chdir = None
            check = self._scheduler_check(report["cluster"], flags, chdir if chdir and PATH_RE.match(chdir) else None)
            lines.append("SCHEDULER: " + check["text"])
        head = "Script targets %s/%s: %d error(s), %d warning(s)." % (
            report["cluster"] or "?", ",".join(report["partitions"]) or "?", report["errors"], report["warnings"])
        if not report["errors"] and (check is None or check["ok"]):
            head += " Ready to submit."
        return "\n".join([head] + lines), {
            "cluster": report["cluster"], "errors": report["errors"], "warnings": report["warnings"],
            "findings": [f.to_dict() for f in report["findings"]], "scheduler_check": check,
            "parsed_options": report["options"],
        }

    # ------------------------------------------------------------------ storage / config
    def t_storage(self, args: Dict[str, Any]) -> Tuple[str, Any]:
        path = args.get("path") or "/arf"
        self._check_read_path(path)
        cluster = next((c for c in self.runner.clusters() if self.runner.is_local(c)), self.runner.clusters()[0])
        user = self.runner.user(cluster)
        group_res = self.runner.run(cluster, ["id", "-gn"])
        group = group_res.out.strip() if group_res.ok else user
        results = self.runner.run_many(cluster, [
            Cmd(["lfs", "quota", "-u", user, path], ttl=60),
            Cmd(["lfs", "quota", "-g", group, path], ttl=60),
        ])
        rows = []
        data = []
        for scope, res in zip(("user " + user, "group " + group), results):
            parsed = parse_lfs_quota(res.out) if res.ok else None
            if not parsed:
                continue
            space = "%s of %s" % (fmt_mem(parsed["kb"] / 1024.0), fmt_mem(parsed["kb_limit"] / 1024.0) if parsed["kb_limit"] else "no limit")
            files = "%d of %s" % (parsed["files"], parsed["files_limit"] or "no limit")
            rows.append([scope, space, pct(parsed["kb"] / parsed["kb_limit"]) if parsed["kb_limit"] else "-",
                         files, pct(parsed["files"] / parsed["files_limit"]) if parsed["files_limit"] else "-"])
            data.append(dict(parsed, scope=scope))
        if not rows:
            raise ToolError("could not read quota for %s (%s)" % (path, (results[0].err or "lfs quota failed").strip()[:200]))
        lines = ["Quota on %s:" % path, table(["SCOPE", "SPACE", "USED", "FILES", "USED"], rows)]
        for item in data:
            if item["files_limit"] and item["files"] / item["files_limit"] > 0.8:
                lines.append("! file count is above 80% of the limit: remove caches/checkpoints or tar small files")
            if item["kb_limit"] and item["kb"] / item["kb_limit"] > 0.8:
                lines.append("! disk space is above 80% of the limit")
        return "\n".join(lines), {"path": path, "quotas": data}

    def t_config(self, args: Dict[str, Any]) -> Tuple[str, Any]:
        action = args.get("action") or "show"
        if action == "clear_cache":
            count = self.runner.clear_cache()
            return "Cleared %d cached result(s)." % count, {"cleared": count}
        if action == "doctor":
            return self.doctor()
        data = self.cfg.to_dict()
        section = args.get("section")
        if section:
            data = self.cfg.get(section)
            if data is None:
                raise ToolError("no config section %r (top level: %s)" % (section, ", ".join(self.cfg.data)))
        lines = ["Config file: %s" % (self.cfg.path or "%s (not present; built-in defaults)" % default_config_path()),
                 "Overrides: env TRUBA_MCP__section__key=value, e.g. TRUBA_MCP__advisor__objective=start_soonest"]
        lines += ["warning: " + w for w in self.cfg.warnings]
        lines.append(json.dumps(data, indent=2, ensure_ascii=False, default=str))
        return "\n".join(lines), {"path": str(self.cfg.path) if self.cfg.path else None, "config": data,
                                  "warnings": self.cfg.warnings}

    def doctor(self) -> Tuple[str, Any]:
        lines = ["truba-mcp %s" % __version__,
                 "config: %s" % (self.cfg.path or "built-in defaults (%s not found)" % default_config_path())]
        lines += ["config warning: " + w for w in self.cfg.warnings]
        report: Dict[str, Any] = {"version": __version__, "clusters": {}}
        ok_all = True
        for cluster in self.runner.clusters():
            start = time.time()
            snap = self.slurm.snapshot(cluster, refresh=True)
            took = time.time() - start
            if snap.ok:
                gpus = sum(n.gpus for n in snap.nodes.values())
                lines.append("OK   %-5s via %s as %s: Slurm %s, %d partitions, %d nodes, %d GPUs, %d own job(s) "
                             "[%.1fs]" % (cluster, snap.via, snap.user, snap.conf.get("SLURM_VERSION", "?"),
                                          len(snap.partitions), len(snap.nodes), gpus, len(snap.jobs), took))
                if snap.jobs_error:
                    lines.append("     squeue problem: %s" % snap.jobs_error)
                if not snap.assocs:
                    lines.append("     note: no association limits visible for this user")
            else:
                ok_all = False
                lines.append("FAIL %-5s %s" % (cluster, snap.error))
                if not self.runner.is_local(cluster):
                    lines.append("     check: ssh %s true   (VPN up? key-based login? hosts in clusters.%s.hosts?)" % (
                        self.cfg.cluster(cluster)["hosts"][0], cluster))
            report["clusters"][cluster] = {"ok": snap.ok, "error": snap.error, "seconds": round(took, 2)}
        perms = self.cfg.get("permissions") or {}
        lines.append("permissions: submit=%s cancel=%s write=%s" % (
            perms.get("allow_submit"), perms.get("allow_cancel"), perms.get("allow_write")))
        lines.append("scheduler estimates (sbatch --test-only): %s" % (
            "on" if self.cfg.get("advisor.use_test_only") else "off"))
        lines.append("tools: %s" % ", ".join(self.names()))
        report["ok"] = ok_all
        return "\n".join(lines), report

    # ------------------------------------------------------------------ gated actions
    def _require_confirm(self, args: Dict[str, Any], what: str) -> None:
        if self.cfg.get("permissions.require_confirm", True) and args.get("confirm") is not True:
            raise ToolError("%s needs confirm=true, and only after the user explicitly approved it" % what)

    def t_submit(self, args: Dict[str, Any]) -> Tuple[str, Any]:
        self._require_confirm(args, "submitting a job")
        path = args["path"]
        text, _ = self._read_script(path, self.runner.clusters())
        snaps = self._snaps({})
        workdir = args.get("workdir") or path.rsplit("/", 1)[0]
        if not PATH_RE.match(workdir):
            raise ToolError("workdir must be an absolute path without spaces or shell characters")
        report = lint(text, snaps, self.advisor, workdir)
        if not report["cluster"]:
            raise ToolError("cannot tell which cluster this script targets (no valid --partition)")
        errors = [f for f in report["findings"] if f.level == "error"]
        if errors and not args.get("force"):
            raise ToolError("not submitted; the script has errors:\n" + "\n".join(
                "- %s%s" % (f.message, " (fix: %s)" % f.fix if f.fix else "") for f in errors))
        extra = [str(f) for f in (args.get("extra_flags") or [])]
        bad = [f for f in extra if not FLAG_RE.match(f) or f.startswith("--wrap")]
        if bad:
            raise ToolError("unsupported extra flag(s): %s" % ", ".join(bad))
        cluster = report["cluster"]
        res = self.runner.run(cluster, ["sbatch", "--parsable"] + extra + [path], cwd=workdir, mutating=True,
                              timeout=float(self.cfg.get("timeouts.submit", 60)))
        if not res.ok:
            raise ToolError("sbatch failed on %s: %s" % (cluster, (res.err or res.out).strip()[:500]))
        job_id = res.out.strip().split(";")[0]
        self.runner.clear_cache(cluster)
        return ("Submitted job %s on %s (%s) from %s. Track it with truba_queue / truba_job." % (
            job_id, cluster, ",".join(report["partitions"]), workdir),
            {"job_id": job_id, "cluster": cluster, "workdir": workdir})

    def t_cancel(self, args: Dict[str, Any]) -> Tuple[str, Any]:
        self._require_confirm(args, "cancelling jobs")
        cluster = self._clusters(args)[0]
        ids = [str(j).strip() for j in args["job_ids"]]
        bad = [j for j in ids if not JOB_ID_RE.match(j)]
        if bad:
            raise ToolError("invalid job id(s): %s" % ", ".join(bad))
        snap = self.slurm.snapshot(cluster, refresh=True, with_limits=False)
        if not snap.ok:
            raise ToolError("%s unreachable: %s" % (cluster, snap.error))
        mine = {j.job_id for j in snap.jobs} | {j.array_job_id for j in snap.jobs} | {j.display_id for j in snap.jobs}
        unknown = [j for j in ids if j not in mine and j.split("_")[0] not in mine]
        if unknown:
            raise ToolError("not your active job(s) on %s: %s (see truba_queue)" % (cluster, ", ".join(unknown)))
        res = self.runner.run(cluster, ["scancel", "-u", snap.user] + ids, mutating=True)
        if not res.ok:
            raise ToolError("scancel failed: %s" % (res.err or res.out).strip()[:300])
        self.runner.clear_cache(cluster)
        return "Cancelled %s on %s." % (", ".join(ids), cluster), {"cancelled": ids, "cluster": cluster}


def parse_lfs_quota(text: str) -> Optional[Dict[str, Any]]:
    """Parse ``lfs quota`` (kilobyte units) -> used/limit for space and files."""
    lines = [line for line in text.splitlines() if line.strip()]
    for idx, line in enumerate(lines):
        if "Filesystem" in line and "files" in line:
            fields = " ".join(lines[idx + 1: idx + 3]).split()
            nums = [re.sub(r"[*]", "", f) for f in fields[1:]]
            try:
                return {"kb": float(nums[0]), "kb_soft": float(nums[1]), "kb_limit": float(nums[2]),
                        "files": int(nums[4]), "files_soft": int(nums[5]), "files_limit": int(nums[6])}
            except (IndexError, ValueError):
                return None
    return None
