"""The optimizer: inventory of free resources, limit headroom, request shaping
per partition rules, scheduler start estimates and ranked recommendations."""

from __future__ import annotations

import datetime as _dt
import math
import statistics
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .config import Config
from .slurm import Assoc, Estimate, HistJob, Job, Node, Partition, Slurm, Snapshot
from .util import fmt_mem, fmt_slurm_time, fmt_time, human_duration, natural_key, parse_time

FAIL_STATES = {"FAILED", "NODE_FAIL", "BOOT_FAIL", "LAUNCH_FAILED"}


# --------------------------------------------------------------------------- requests
class Request:
    """What the user wants to run (per job)."""

    def __init__(self, gpus: int = 0, cpus: Optional[int] = None, mem_mb: Optional[float] = None,
                 time_s: Optional[int] = None, nodes: int = 1, count: int = 1,
                 min_gpu_mem_gb: float = 0.0, gpu_models: Optional[Sequence[str]] = None,
                 clusters: Optional[Sequence[str]] = None, partitions: Optional[Sequence[str]] = None,
                 exclude_partitions: Optional[Sequence[str]] = None, constraint: Optional[str] = None,
                 workdir: Optional[str] = None, objective: Optional[str] = None, scale_time: bool = True,
                 qos: Optional[str] = None, allow_chain: bool = False):
        self.gpus = max(0, int(gpus))
        self.cpus = int(cpus) if cpus else None
        self.mem_mb = mem_mb
        self.time_s = time_s
        self.nodes = max(1, int(nodes))
        self.count = max(1, int(count))
        self.min_gpu_mem_gb = float(min_gpu_mem_gb or 0)
        self.gpu_models = [m.upper() for m in gpu_models] if gpu_models else None
        self.clusters = list(clusters) if clusters else None
        self.partitions = list(partitions) if partitions else None
        self.exclude_partitions = list(exclude_partitions or [])
        self.constraint = constraint or None
        self.workdir = workdir or None
        self.objective = objective
        self.scale_time = scale_time
        self.qos = qos or None
        self.allow_chain = allow_chain


class Option:
    """One concrete way to run the request: partition + GPU class + exact flags."""

    def __init__(self, cluster: str, partition: str):
        self.cluster = cluster
        self.partition = partition
        self.gpu_model = ""
        self.gpu_mem_gb = 0.0
        self.speed = 1.0
        self.constraint: Optional[str] = None
        self.gpus = 0
        self.cpus = 1
        self.nodes = 1
        self.mem_mb: Optional[float] = None
        self.mem_explicit = False
        self.time_s: Optional[int] = None
        self.runtime_s: Optional[float] = None
        self.segments = 1
        self.exclude: List[str] = []
        self.workdir = ""
        self.qos: Optional[str] = None
        self.feasible = True
        self.blockers: List[str] = []
        self.notes: List[str] = []
        self.fit_now = 0
        self.headroom: Optional[int] = None
        self.max_concurrent: Optional[int] = None
        self.capacity = 0
        self.estimate: Optional[Estimate] = None
        self.wait_s: Optional[float] = None
        self.wait_source = ""
        self.sweep: List[Tuple[int, Optional[int]]] = []
        self.score = float("inf")
        self.submit_host: Optional[str] = None

    @property
    def label(self) -> str:
        gpu = (" " + self.gpu_model) if self.gpu_model else ""
        return "%s/%s%s" % (self.cluster, self.partition, gpu)

    def flags(self, time_s: Optional[int] = None, with_chdir: bool = False) -> List[str]:
        flags = ["--partition=%s" % self.partition, "--nodes=%d" % self.nodes]
        if self.nodes > 1:
            flags.append("--ntasks-per-node=1")
        else:
            flags.append("--ntasks=1")
        flags.append("--cpus-per-task=%d" % self.cpus)
        if self.gpus:
            flags.append("--gres=gpu:%d" % self.gpus)
        if self.mem_explicit and self.mem_mb:
            flags.append("--mem=%dM" % int(math.ceil(self.mem_mb)))
        use_time = time_s if time_s is not None else self.time_s
        if use_time:
            flags.append("--time=%s" % fmt_slurm_time(use_time))
        if self.constraint:
            flags.append("--constraint=%s" % self.constraint)
        if self.exclude:
            flags.append("--exclude=%s" % ",".join(self.exclude))
        if self.qos:
            flags.append("--qos=%s" % self.qos)
        if with_chdir and self.workdir:
            flags.append("--chdir=%s" % self.workdir)
        return flags

    def submit_command(self, script: str = "job.sh") -> str:
        cmd = "sbatch %s %s" % (" ".join(self.flags()), script)
        if self.workdir:
            cmd = "cd %s && %s" % (self.workdir, cmd)
        if self.submit_host:
            return "ssh %s 'bash -lc \"%s\"'" % (self.submit_host, cmd)
        return cmd

    def to_dict(self) -> Dict[str, Any]:
        return {
            "cluster": self.cluster, "partition": self.partition, "gpu_model": self.gpu_model or None,
            "gpu_mem_gb": self.gpu_mem_gb or None, "relative_speed": round(self.speed, 3),
            "feasible": self.feasible, "blockers": self.blockers, "notes": self.notes,
            "gpus": self.gpus, "cpus": self.cpus, "nodes": self.nodes,
            "mem_gb": round(self.mem_mb / 1024.0, 1) if self.mem_mb else None,
            "time": fmt_slurm_time(self.time_s) if self.time_s else None,
            "expected_runtime_s": int(self.runtime_s) if self.runtime_s else None,
            "segments": self.segments, "fit_now": self.fit_now, "limit_headroom": self.headroom,
            "max_concurrent": self.max_concurrent,
            "wait_s": int(self.wait_s) if self.wait_s is not None else None, "wait_source": self.wait_source,
            "start": self.estimate.start.isoformat() if self.estimate and self.estimate.start else None,
            "start_node": self.estimate.nodes if self.estimate else None,
            "score_hours": round(self.score, 2) if self.score != float("inf") else None,
            "sbatch_flags": self.flags(), "submit_host": self.submit_host, "workdir": self.workdir or None,
            "submit_command": self.submit_command(),
            "time_sweep": [{"time": fmt_slurm_time(t), "wait_s": w} for t, w in self.sweep],
        }


# --------------------------------------------------------------------------- advisor
class Advisor:
    def __init__(self, cfg: Config, slurm: Slurm):
        self.cfg = cfg
        self.slurm = slurm

    # ---- catalog helpers
    def rules(self, partition: str) -> Dict[str, Any]:
        return (self.cfg.get("partition_rules") or {}).get(partition, {}) or {}

    def gpu_info(self, model: str) -> Dict[str, Any]:
        catalog = self.cfg.get("gpu_catalog") or {}
        return catalog.get(model) or catalog.get("unknown") or {"mem_gb": 0, "speed": 0.3}

    def rel_speed(self, model: str) -> float:
        ref = float(self.gpu_info(self.cfg.get("advisor.reference_gpu", "H100")).get("speed", 1.0)) or 1.0
        return max(1e-6, float(self.gpu_info(model).get("speed", 0.3)) / ref)

    # ---- bad nodes
    def bad_nodes(self, cluster: str, refresh: bool = False) -> Dict[str, str]:
        """Nodes where *your* jobs die quickly while they run fine elsewhere."""
        bcfg = self.cfg.get("bad_nodes") or {}
        if not bcfg.get("auto", True):
            return {}
        window = float(bcfg.get("window_days", 7))
        jobs, _err = self.slurm.history(cluster, window, refresh)
        found = detect_bad_nodes(jobs, bcfg)
        marker = bcfg.get("marker_file")
        if marker:
            # written by the GPU sanity check of scripts generated by truba_script
            runner = self.slurm.runner
            res = runner.tail_file(cluster, runner.expand(cluster, marker), 300, ttl=float(self.cfg.get("cache.ttl.history", 180)))
            if res.ok:
                found.update(parse_bad_node_markers(res.out, cluster, window))
        return found

    def prepare(self, snap: Snapshot, refresh: bool = False) -> None:
        """Mark automatically detected bad nodes as excluded on a snapshot."""
        if not snap.ok or getattr(snap, "_prepared", False):
            return
        for name, why in self.bad_nodes(snap.cluster, refresh).items():
            node = snap.nodes.get(name)
            if node is not None and not node.excluded:
                node.excluded = why
        snap._prepared = True  # type: ignore[attr-defined]

    def exclude_list(self, snap: Snapshot, partition: str) -> List[str]:
        """In-service nodes of a partition that should be passed to --exclude."""
        return [n.name for n in snap.partition_nodes(partition) if n.excluded and n.in_service]

    # ---- inventory
    def inventory(self, snap: Snapshot, partition: str) -> List[Dict[str, Any]]:
        """Free capacity of one partition, one row per node class (GPU model or CPU shape)."""
        part = snap.partitions[partition]
        rules = self.rules(partition)
        groups: Dict[Tuple[str, int, int], List[Node]] = defaultdict(list)
        for node in snap.partition_nodes(partition):
            key = (node.gpu_model, 0, 0) if node.gpus else ("", node.cpus, int(node.mem_mb))
            groups[key].append(node)
        rows: List[Dict[str, Any]] = []
        for (model, cpus, _mem), nodes in sorted(groups.items(), key=lambda kv: (kv[0][0] == "", kv[0])):
            in_service = [n for n in nodes if n.in_service]
            usable = [n for n in nodes if n.usable]
            row: Dict[str, Any] = {
                "cluster": snap.cluster, "partition": partition, "gpu_model": model or None,
                "kind": "gpu" if model else "cpu", "nodes_total": len(nodes), "nodes_in_service": len(in_service),
                "nodes_idle": sum(1 for n in usable if n.state == "IDLE"),
                "nodes_excluded": [n.name for n in in_service if n.excluded],
                "cpus_free": sum(n.free_cpus for n in usable), "cpus_total": sum(n.cpus for n in in_service),
                "mem_free_gb": round(sum(n.free_mem_mb for n in usable) / 1024.0),
                "max_time_s": part.max_time_s,
                "features": sorted({f for n in nodes for f in n.features}),
            }
            if model:
                cpg = rules.get("cpus_per_gpu")
                mem_per_gpu = (part.def_mem_per_cpu or 0) * cpg if cpg else 0
                raw_free = sum(n.free_gpus for n in usable)
                effective = 0
                biggest = 0
                for node in usable:
                    fit = node.free_gpus
                    if cpg:
                        fit = min(fit, node.free_cpus // cpg)
                        if mem_per_gpu:
                            fit = min(fit, int(node.free_mem_mb // mem_per_gpu))
                    effective += fit
                    biggest = max(biggest, fit)
                info = self.gpu_info(model)
                row.update({
                    "gpus_total": sum(n.gpus for n in in_service), "gpus_free": raw_free,
                    "gpus_free_usable": effective, "gpus_stranded": raw_free - effective,
                    "largest_free_block": biggest, "gpu_mem_gb": info.get("mem_gb"),
                    "relative_speed": round(self.rel_speed(model), 2), "cpus_per_gpu_rule": cpg,
                    "gpus_per_node": Counter(n.gpus for n in nodes).most_common(1)[0][0],
                })
            else:
                allowed = rules.get("cores_per_node")
                unit = min(allowed) if allowed else 1
                row.update({
                    "cpus_per_node": cpus, "cores_per_node_rule": allowed,
                    "free_slots": sum(n.free_cpus // unit for n in usable) if allowed else None,
                    "slot_cores": unit if allowed else None,
                    "largest_free_block": max([n.free_cpus for n in usable] or [0]),
                })
            rows.append(row)
        return rows

    def my_usage(self, snap: Snapshot) -> Dict[str, Any]:
        running = [j for j in snap.jobs if j.running]
        pending = [j for j in snap.jobs if j.pending]
        backlog_gpu_h = sum(j.task_count * max(1, j.gpus) * (j.time_limit_s or 0) for j in pending if j.gpus) / 3600.0
        return {
            "running_jobs": len(running), "pending_tasks": sum(j.task_count for j in pending),
            "running_cpus": sum(j.cpus for j in running), "running_gpus": sum(j.gpus for j in running),
            "pending_gpu_hours_max": round(backlog_gpu_h, 1),
            "pending_reasons": dict(sum((Counter({j.reason: j.task_count}) for j in pending), Counter())),
            "next_end": min([j.end for j in running if j.end], default=None),
        }

    def cpu_limit(self, snap: Snapshot) -> Tuple[Optional[float], float]:
        """(tightest account/user CPU limit, CPUs in use against it)."""
        own_running = float(sum(j.cpus for j in snap.jobs if j.running))
        best: Tuple[Optional[float], float] = (None, own_running)
        for assoc in snap.assocs:
            limit, used = assoc.grp_tres.get("cpu", (None, None))
            if limit is None:
                continue
            used = own_running if used is None else used
            if best[0] is None or limit - used < best[0] - best[1]:
                best = (limit, used)
        return best

    def job_caps(self, snap: Snapshot, partition: str) -> List[Dict[str, Any]]:
        """Running-job caps that apply to a partition, with current usage."""
        caps: List[Dict[str, Any]] = []
        part = snap.partitions.get(partition)
        for qos_name in {partition, part.qos if part else ""} - {""}:
            qos = snap.qos.get(qos_name)
            if qos and qos.get("max_jobs_pu"):
                running = sum(1 for j in snap.jobs if j.running and j.partition == partition)
                caps.append({"source": "qos %s MaxJobsPU" % qos_name, "limit": qos["max_jobs_pu"], "used": running,
                             "partitions": [partition]})
        for group in self.cfg.get("limit_groups") or []:
            if group.get("cluster") in (None, snap.cluster) and partition in (group.get("partitions") or []):
                if group.get("max_running_jobs"):
                    running = sum(1 for j in snap.jobs if j.running and j.partition in group["partitions"])
                    caps.append({"source": "limit group %s" % group.get("name", "?"),
                                 "limit": int(group["max_running_jobs"]), "used": running,
                                 "partitions": list(group["partitions"])})
        for assoc in snap.assocs:
            for label, pair in (("GrpJobs", assoc.grp_jobs), ("MaxJobs", assoc.max_jobs)):
                if pair[0] is not None:
                    used = pair[1] if pair[1] is not None else sum(1 for j in snap.jobs if j.running)
                    caps.append({"source": "account %s %s" % (assoc.account, label), "limit": int(pair[0]),
                                 "used": int(used), "partitions": list(snap.partitions)})
        return caps

    def submit_headroom(self, snap: Snapshot) -> Optional[int]:
        """How many more jobs/array tasks may be queued right now (None = no limit known)."""
        queued = sum(j.task_count for j in snap.jobs)
        limits: List[float] = []
        for assoc in snap.assocs:
            for pair in (assoc.grp_submit, assoc.max_submit):
                if pair[0] is not None:
                    limits.append(pair[0] - (pair[1] if pair[1] is not None else queued))
        qos = snap.qos.get("normal")
        if qos and qos.get("max_submit_pu"):
            limits.append(qos["max_submit_pu"] - queued)
        return int(max(0, min(limits))) if limits else None

    # ---- candidate construction
    def _variants(self, snap: Snapshot, part: Partition, req: Request) -> List[Tuple[str, List[Node], Optional[str]]]:
        """(gpu_model_label, nodes, constraint) variants of a partition for this request."""
        nodes = [n for n in snap.partition_nodes(part.name) if n.usable]
        if not nodes:
            return []
        if req.gpus <= 0:
            cpu_nodes = [n for n in nodes if n.gpus == 0]
            return [("", cpu_nodes or nodes, None)]
        by_model: Dict[str, List[Node]] = defaultdict(list)
        for node in nodes:
            if node.gpus > 0:
                by_model[node.gpu_model].append(node)
        variants: List[Tuple[str, List[Node], Optional[str]]] = []
        allowed: List[str] = []
        for model, members in sorted(by_model.items()):
            info = self.gpu_info(model)
            if req.gpu_models and model.upper() not in req.gpu_models:
                continue
            if req.min_gpu_mem_gb and float(info.get("mem_gb") or 0) < req.min_gpu_mem_gb:
                continue
            if self.rel_speed(model) < float(self.cfg.get("advisor.min_speed", 0) or 0):
                continue
            allowed.append(model)
            others = [n for n in nodes if n not in members]
            constraint = None
            if others:
                common = set(members[0].features)
                for node in members[1:]:
                    common &= set(node.features)
                unique = sorted(f for f in common if not any(f in o.features for o in others))
                constraint = unique[0] if unique else None
            variants.append((model, members, constraint))
        gpu_node_count = sum(len(m) for m in by_model.values())
        if len(allowed) > 1 and len(allowed) == len(by_model) and gpu_node_count == len(nodes):
            # every GPU class qualifies: also offer "whichever frees up first"
            variants.append(("|".join(allowed), [n for n in nodes if n.gpus > 0], None))
        return variants

    def _shape(self, opt: Option, req: Request, snap: Snapshot, part: Partition, nodes: List[Node]) -> None:
        rules = self.rules(part.name)
        if req.gpus > 0:
            cpg = rules.get("cpus_per_gpu")
            if cpg:
                opt.cpus = int(cpg) * req.gpus
                if req.cpus and req.cpus != opt.cpus:
                    opt.notes.append("%s enforces exactly %d cores per GPU: --cpus-per-task=%d (asked %d)" % (
                        part.name, cpg, opt.cpus, req.cpus))
            else:
                per_gpu = max(1, max(n.cpus // max(1, n.gpus) for n in nodes))
                default = min(int(self.cfg.get("advisor.default_cpus_per_gpu", 8)), per_gpu) * req.gpus
                opt.cpus = req.cpus or default
        else:
            if rules.get("gpu_required"):
                opt.blockers.append("%s only accepts GPU jobs" % part.name)
            want = req.cpus or 1
            allowed = sorted(rules.get("cores_per_node") or [])
            if allowed:
                fitting = [a for a in allowed if a >= want]
                if fitting:
                    opt.cpus = fitting[0]
                    if opt.cpus != want:
                        opt.notes.append("%s only accepts %s cores per node: rounded %d -> %d (billed in full)" % (
                            part.name, "/".join(str(a) for a in allowed), want, opt.cpus))
                else:
                    opt.cpus = allowed[-1]
                    opt.blockers.append("%d cores exceed one %s node (%d); use nodes>1" % (want, part.name, allowed[-1]))
            else:
                opt.cpus = want
            if req.mem_mb and part.max_mem_per_cpu and req.mem_mb > part.max_mem_per_cpu * opt.cpus:
                need = int(math.ceil(req.mem_mb / part.max_mem_per_cpu))
                bigger = [a for a in allowed if a >= need] if allowed else [need]
                if bigger and bigger[0] <= max(n.cpus for n in nodes):
                    opt.notes.append("%s caps memory at %s per core: %s needs %d cores (asked %d)" % (
                        part.name, fmt_mem(part.max_mem_per_cpu), fmt_mem(req.mem_mb), bigger[0], want))
                    opt.cpus = bigger[0]
        opt.gpus = req.gpus
        opt.nodes = req.nodes
        # memory
        if req.mem_mb:
            opt.mem_mb, opt.mem_explicit = req.mem_mb, True
            if part.max_mem_per_cpu and req.mem_mb > part.max_mem_per_cpu * opt.cpus + 1:
                need = int(math.ceil(req.mem_mb / part.max_mem_per_cpu))
                opt.blockers.append(
                    "--mem=%s needs %d cores here (max %s per core) but the shape has %d; SLURM would silently "
                    "bill more cores%s" % (fmt_mem(req.mem_mb), need, fmt_mem(part.max_mem_per_cpu), opt.cpus,
                                           " and break the cores-per-GPU rule" if rules.get("cpus_per_gpu") else ""))
        elif part.def_mem_per_cpu:
            opt.mem_mb = part.def_mem_per_cpu * opt.cpus
        # physical capacity
        def holds(node: Node) -> bool:
            return node.gpus >= opt.gpus and node.cpus >= opt.cpus and (not opt.mem_mb or node.mem_mb >= opt.mem_mb)
        capable = [n for n in nodes if holds(n)]
        if not capable:
            opt.blockers.append("no node in this class can hold %d GPU / %d cores / %s" % (
                opt.gpus, opt.cpus, fmt_mem(opt.mem_mb)))
        opt.capacity = sum(self._fits(n, opt, total=True) for n in capable) // opt.nodes
        opt.fit_now = sum(self._fits(n, opt) for n in capable)
        if opt.nodes > 1:
            opt.fit_now = sum(1 for n in capable if self._fits(n, opt) >= 1) // opt.nodes
        if len(capable) < opt.nodes:
            opt.blockers.append("needs %d nodes but only %d suitable nodes exist" % (opt.nodes, len(capable)))

    @staticmethod
    def _fits(node: Node, opt: Option, total: bool = False) -> int:
        cpus = node.cpus if total else node.free_cpus
        mem = node.mem_mb if total else node.free_mem_mb
        gpus = node.gpus if total else node.free_gpus
        count = cpus // max(1, opt.cpus)
        if opt.mem_mb:
            count = min(count, int(mem // opt.mem_mb))
        if opt.gpus:
            count = min(count, gpus // opt.gpus)
        return max(0, int(count))

    def _time(self, opt: Option, req: Request, part: Partition, snap: Snapshot) -> None:
        base = req.time_s or 3600
        runtime = float(base)
        if req.gpus > 0 and req.scale_time and opt.speed > 0:
            runtime = base / opt.speed
            if abs(opt.speed - 1.0) > 0.02:
                opt.notes.append("walltime scaled x%.1f for %s (relative speed %.2f)" % (
                    1.0 / opt.speed, opt.gpu_model, opt.speed))
        opt.runtime_s = runtime
        limit = part.max_time_s
        qos = snap.qos.get(opt.qos or "")
        if qos and qos.get("max_wall_s"):
            limit = min(limit, qos["max_wall_s"]) if limit else qos["max_wall_s"]
        if limit and runtime > limit:
            segments = int(math.ceil(runtime / float(limit)))
            if req.allow_chain:
                opt.segments = segments
                opt.time_s = limit
                opt.notes.append("needs %d chained jobs of %s with checkpoint/resume (limit %s)" % (
                    segments, fmt_slurm_time(limit), fmt_slurm_time(limit)))
            else:
                opt.time_s = limit
                opt.blockers.append("needs %s but %s allows %s (set allow_chain=true if the job can "
                                    "checkpoint and resume: %d chained jobs)" % (
                                        human_duration(runtime), part.name, fmt_slurm_time(limit), segments))
        else:
            opt.time_s = int(math.ceil(runtime / 300.0)) * 300

    def _limits(self, opt: Option, snap: Snapshot) -> None:
        cpu_limit, cpu_used = self.cpu_limit(snap)
        per_job = opt.cpus * opt.nodes
        headrooms: List[int] = []
        concurrents: List[int] = []
        if cpu_limit is not None:
            if per_job > cpu_limit:
                opt.blockers.append("needs %d cores but your account limit on %s is %d: it would pend forever "
                                    "(AssocGrpCpuLimit)" % (per_job, snap.cluster, cpu_limit))
            concurrents.append(int(cpu_limit // per_job))
            headrooms.append(int(max(0.0, cpu_limit - cpu_used) // per_job))
        for cap in self.job_caps(snap, opt.partition):
            concurrents.append(int(cap["limit"]))
            headrooms.append(max(0, int(cap["limit"]) - int(cap["used"])))
        if opt.capacity:
            concurrents.append(opt.capacity)
        opt.max_concurrent = min(concurrents) if concurrents else None
        opt.headroom = min(headrooms) if headrooms else None

    def build_options(self, req: Request, snaps: Dict[str, Snapshot]) -> List[Option]:
        excluded = set(self.cfg.get("advisor.exclude_partitions") or []) | set(req.exclude_partitions)
        options: List[Option] = []
        for cluster, snap in snaps.items():
            if not snap.ok or (req.clusters and cluster not in req.clusters):
                continue
            self.prepare(snap)
            ccfg = self.cfg.cluster(cluster)
            for part in snap.partitions.values():
                if part.name in excluded or (req.partitions and part.name not in req.partitions):
                    continue
                if not part.up:
                    continue
                for model, nodes, constraint in self._variants(snap, part, req):
                    opt = Option(cluster, part.name)
                    opt.gpu_model = model
                    opt.submit_host = self.slurm.runner.submit_host(cluster)
                    opt.qos = req.qos
                    if model:
                        models = model.split("|")
                        opt.speed = min(self.rel_speed(m) for m in models)
                        opt.gpu_mem_gb = min(float(self.gpu_info(m).get("mem_gb") or 0) for m in models)
                    constraints = [c for c in (constraint, req.constraint) if c]
                    opt.constraint = "&".join(constraints) if constraints else None
                    if model and "|" not in model and constraint is None and len(
                            {n.gpu_model for n in snap.partition_nodes(part.name) if n.usable and n.gpus}) > 1:
                        opt.notes.append("no node feature pins %s here; the job may land on another GPU class" % model)
                    self._shape(opt, req, snap, part, nodes)
                    self._time(opt, req, part, snap)
                    self._limits(opt, snap)
                    opt.exclude = self.exclude_list(snap, part.name)
                    prefixes = ccfg.get("workdir_prefixes") or []
                    workdir = req.workdir or ""
                    if prefixes and not any(workdir.startswith(p) for p in prefixes):
                        fallback = self.slurm.default_workdir(cluster)
                        if workdir:
                            opt.notes.append("%s rejects jobs whose working dir is outside %s; using %s" % (
                                cluster, ", ".join(prefixes), fallback))
                        else:
                            opt.notes.append("submit from a directory under %s (required on %s)" % (
                                ", ".join(prefixes), cluster))
                        workdir = fallback
                    opt.workdir = workdir
                    opt.feasible = not opt.blockers
                    options.append(opt)
        return options

    # ---- estimates & ranking
    def estimate(self, options: List[Option], refresh: bool = False) -> None:
        """Fill wait estimates from the scheduler (sbatch --test-only) with sane fallbacks."""
        feasible = [o for o in options if o.feasible]
        if self.cfg.get("advisor.use_test_only", True) and feasible:
            budget = int(self.cfg.get("advisor.max_test_only_calls", 24))
            feasible.sort(key=lambda o: (-(o.fit_now > 0), -o.speed, o.partition))
            chosen = feasible[:budget]
            by_cluster: Dict[str, List[Option]] = defaultdict(list)
            for opt in chosen:
                by_cluster[opt.cluster].append(opt)

            def run(item: Tuple[str, List[Option]]) -> None:
                cluster, opts = item
                workdir = self.slurm.default_workdir(cluster)
                try:
                    ests = self.slurm.test_only(cluster, [o.flags(with_chdir=True) for o in opts], workdir, refresh)
                except Exception as exc:  # scheduler unreachable: keep heuristics
                    for opt in opts:
                        opt.notes.append("scheduler estimate unavailable: %s" % exc)
                    return
                for opt, est in zip(opts, ests):
                    opt.estimate = est
                    if est.ok:
                        opt.wait_s = est.wait_s
                        opt.wait_source = "scheduler"
                    else:
                        opt.feasible = False
                        opt.blockers.append("scheduler rejects this request: %s" % est.error)

            with ThreadPoolExecutor(max_workers=max(1, len(by_cluster))) as pool:
                list(pool.map(run, by_cluster.items()))
        for opt in options:
            if opt.feasible and opt.wait_s is None:
                if opt.fit_now > 0 and (opt.headroom is None or opt.headroom > 0):
                    opt.wait_s, opt.wait_source = 0.0, "free-now"
                else:
                    opt.wait_s = float(self.cfg.get("advisor.unknown_wait_hours", 24)) * 3600.0
                    opt.wait_source = "assumed"

    def sweep(self, options: List[Option], top: int = 3, refresh: bool = False) -> None:
        """Probe shorter walltimes on the best options to reveal backfill windows."""
        if not (self.cfg.get("advisor.time_sweep", True) and self.cfg.get("advisor.use_test_only", True)):
            return
        targets = [o for o in options if o.feasible and o.wait_source == "scheduler" and (o.wait_s or 0) > 600][:top]
        by_cluster: Dict[str, List[Tuple[Option, int]]] = defaultdict(list)
        for opt in targets:
            times = sorted({int(m) * 60 for m in self.cfg.get("advisor.time_sweep_minutes") or []
                            if int(m) * 60 < (opt.time_s or 0)}, reverse=True)[:4]
            for time_s in times:
                by_cluster[opt.cluster].append((opt, time_s))
        for cluster, items in by_cluster.items():
            try:
                ests = self.slurm.test_only(cluster, [o.flags(time_s=t, with_chdir=True) for o, t in items],
                                            self.slurm.default_workdir(cluster), refresh)
            except Exception:
                continue
            for (opt, time_s), est in zip(items, ests):
                opt.sweep.append((time_s, est.wait_s if est.ok else None))
        gain = int(self.cfg.get("advisor.time_sweep_min_gain_minutes", 20)) * 60
        for opt in targets:
            opt.sweep.sort()
            better = [(t, w) for t, w in opt.sweep if w is not None and (opt.wait_s or 0) - w >= gain]
            if better:
                time_s, wait = max(better, key=lambda tw: tw[0])
                opt.notes.append("backfill window: with --time<=%s it would start in %s instead of %s" % (
                    fmt_slurm_time(time_s), human_duration(wait), human_duration(opt.wait_s)))

    def rank(self, options: List[Option], objective: Optional[str] = None) -> List[Option]:
        objective = objective or self.cfg.get("advisor.objective", "finish_soonest")
        weights = self.cfg.get("advisor.weights") or {}
        w_wait, w_run = float(weights.get("wait", 1.0)), float(weights.get("runtime", 1.0))
        prefer = set(self.cfg.get("advisor.prefer_partitions") or [])
        avoid = set(self.cfg.get("advisor.avoid_partitions") or [])
        for opt in options:
            if not opt.feasible:
                opt.score = float("inf")
                continue
            wait_h = (opt.wait_s or 0.0) / 3600.0
            run_h = (opt.runtime_s or 0.0) / 3600.0
            if objective == "start_soonest":
                score = wait_h + run_h * 1e-3
            elif objective == "fastest_gpu":
                score = run_h + wait_h * 1e-3
            else:
                # later segments of a chain queue again, roughly as long as the first
                score = w_wait * wait_h * opt.segments + w_run * run_h
            if opt.partition in prefer:
                score -= float(self.cfg.get("advisor.prefer_bonus_hours", 1.0))
            if opt.partition in avoid:
                score += float(self.cfg.get("advisor.avoid_penalty_hours", 6.0))
            opt.score = score
        ranked = sorted(options, key=lambda o: (o.score, -o.speed, -o.fit_now, o.partition))
        return self._collapse(ranked)

    @staticmethod
    def _collapse(ranked: List[Option]) -> List[Option]:
        """Fold pinned GPU-class variants into the "any class" option when pinning changes nothing."""
        keep: List[Option] = []
        merged = {(o.cluster, o.partition): o for o in ranked if o.feasible and "|" in o.gpu_model}
        for opt in ranked:
            parent = merged.get((opt.cluster, opt.partition))
            if (parent is not None and opt is not parent and opt.feasible and opt.constraint
                    and abs((opt.wait_s or 0) - (parent.wait_s or 0)) <= 300
                    and abs((opt.runtime_s or 0) - (parent.runtime_s or 0)) <= 60):
                parent.notes.append("add --constraint=%s to pin %s (%g GB/GPU, %d fit now): same start time" % (
                    opt.constraint, opt.gpu_model, opt.gpu_mem_gb, opt.fit_now))
                continue
            keep.append(opt)
        return keep

    def recommend(self, req: Request, snaps: Dict[str, Snapshot], refresh: bool = False) -> Dict[str, Any]:
        options = self.build_options(req, snaps)
        self.estimate(options, refresh)
        ranked = self.rank(options, req.objective)
        self.sweep(ranked, refresh=refresh)
        plan = self.plan(req, ranked, snaps) if req.count > 1 else None
        return {
            "options": ranked,
            "plan": plan,
            "insights": self.insights(req, ranked, snaps),
            "objective": req.objective or self.cfg.get("advisor.objective"),
        }

    # ---- multi-job planning
    def plan(self, req: Request, ranked: List[Option], snaps: Dict[str, Snapshot]) -> Dict[str, Any]:
        """Spread ``count`` identical jobs over clusters to minimise the finish time of the last one."""
        best: Dict[Tuple[str, str], Option] = {}
        for opt in ranked:
            if opt.feasible and opt.segments == 1:
                best.setdefault((opt.cluster, opt.partition), opt)
        pools = list(best.values())
        if not pools:
            return {"assignments": [], "makespan_s": None, "notes": ["no feasible partition for this request"]}
        cpu_budget: Dict[str, Optional[float]] = {}
        caps: Dict[str, Dict[str, Any]] = {}
        for opt in pools:
            snap = snaps[opt.cluster]
            cpu_budget.setdefault(opt.cluster, self.cpu_limit(snap)[0])
            for cap in self.job_caps(snap, opt.partition):
                caps.setdefault("%s:%s" % (opt.cluster, cap["source"]), cap)
        lanes: List[Dict[str, Any]] = []
        jobs_on: Dict[int, int] = defaultdict(int)

        def can_open(opt: Option) -> bool:
            mine = [lane for lane in lanes if lane["opt"] is opt]
            if opt.capacity and len(mine) >= opt.capacity:
                return False
            budget = cpu_budget.get(opt.cluster)
            if budget is not None:
                used = sum(lane["opt"].cpus * lane["opt"].nodes for lane in lanes if lane["opt"].cluster == opt.cluster)
                if used + opt.cpus * opt.nodes > budget:
                    return False
            for key, cap in caps.items():
                if key.startswith(opt.cluster + ":") and opt.partition in cap["partitions"]:
                    count = sum(1 for lane in lanes if lane["opt"].cluster == opt.cluster
                                and lane["opt"].partition in cap["partitions"])
                    if count + 1 > cap["limit"]:
                        return False
            return True

        for _ in range(req.count):
            choice: Optional[Tuple[float, Any, Option]] = None
            for lane in lanes:
                finish = lane["free_at"] + (lane["opt"].runtime_s or 0)
                if choice is None or finish < choice[0]:
                    choice = (finish, lane, lane["opt"])
            for opt in pools:
                if can_open(opt):
                    finish = (opt.wait_s or 0) + (opt.runtime_s or 0)
                    if choice is None or finish < choice[0]:
                        choice = (finish, None, opt)
            if choice is None:
                break
            finish, lane, opt = choice
            if lane is None:
                lane = {"opt": opt, "free_at": 0.0}
                lanes.append(lane)
            lane["free_at"] = finish
            jobs_on[id(opt)] += 1
        assignments = []
        notes: List[str] = []
        for opt in pools:
            jobs = jobs_on.get(id(opt), 0)
            if not jobs:
                continue
            my_lanes = [lane for lane in lanes if lane["opt"] is opt]
            snap = snaps[opt.cluster]
            max_index = snap.max_array_size - 1
            arrays = []
            remaining, offset = jobs, 0
            while remaining > 0:
                size = min(remaining, max_index + 1)
                arrays.append("--array=0-%d%%%d" % (size - 1, min(len(my_lanes), size)))
                remaining -= size
                offset += size
            if len(arrays) > 1:
                notes.append("%s: MaxArraySize=%d, so %d tasks need %d arrays (add an index offset per array)" % (
                    opt.label, snap.max_array_size, jobs, len(arrays)))
            headroom = self.submit_headroom(snap)
            if headroom is not None and jobs > headroom:
                notes.append("%s: only %d more jobs can be queued right now (submit limit); submit the rest later" % (
                    opt.cluster, headroom))
            if len(my_lanes) > max(1, opt.fit_now):
                notes.append("%s: %d free slot(s) exist now, so of the %d parallel lanes only the first start is "
                             "scheduler-confirmed; the rest begin as resources free up" % (
                                 opt.label, opt.fit_now, len(my_lanes)))
            assignments.append({
                "option": opt, "jobs": jobs, "concurrent": len(my_lanes),
                "finish_s": max(lane["free_at"] for lane in my_lanes), "array_flags": arrays,
            })
        placed = sum(a["jobs"] for a in assignments)
        if placed < req.count:
            notes.append("only %d of %d jobs could be placed under current limits" % (placed, req.count))
        notes.append("makespan assumes every lane starts at the scheduler's first estimate and jobs run their "
                     "full expected time; real queues usually move faster")
        return {
            "assignments": assignments,
            "makespan_s": max([a["finish_s"] for a in assignments] or [0]),
            "notes": notes,
        }

    def typical_time_use(self, cluster: str) -> Optional[float]:
        """Median fraction of the requested walltime your completed jobs actually used."""
        try:
            jobs, _err = self.slurm.history(cluster, float(self.cfg.get("bad_nodes.window_days", 7)))
        except Exception:
            return None
        done = [j for j in jobs if j.state == "COMPLETED" and j.timelimit_s and j.elapsed_s > 0]
        if len(done) < 3:
            return None
        return sum(j.elapsed_s for j in done) / float(sum(j.timelimit_s or 0 for j in done))

    # ---- insights
    def insights(self, req: Request, ranked: List[Option], snaps: Dict[str, Snapshot]) -> List[str]:
        tips: List[str] = []
        for cluster, snap in snaps.items():
            if not snap.ok:
                tips.append("%s is unreachable (%s): recommendations ignore it" % (cluster, snap.error[:120]))
                continue
            usage = self.my_usage(snap)
            limit, used = self.cpu_limit(snap)
            if limit is not None and used >= limit and usage["pending_tasks"]:
                tip = ("%s: you already use %d/%d account cores and have %d pending task(s) (up to %.0f GPU-hours); "
                       "new jobs queue behind your own work there" % (
                           cluster, used, limit, usage["pending_tasks"], usage["pending_gpu_hours_max"]))
                ratio = self.typical_time_use(cluster)
                mine = [o for o in ranked if o.feasible and o.cluster == cluster and o.wait_source == "scheduler"]
                if ratio is not None and ratio < 0.7 and mine and (mine[0].wait_s or 0) > 1800:
                    tip += (". Your completed jobs there used ~%d%% of their requested --time overall, so the real wait is probably "
                            "nearer %s than %s" % (round(ratio * 100), human_duration((mine[0].wait_s or 0) * ratio),
                                                   human_duration(mine[0].wait_s)))
                tips.append(tip)
            for resv in snap.reservations:
                if "MAINT" in resv["flags"] and resv["start"] and snap.now and resv["start"] > snap.now:
                    gap = (resv["start"] - snap.now).total_seconds()
                    tips.append("%s: maintenance '%s' starts %s (in %s): jobs whose --time crosses it will not "
                                "start before it ends" % (cluster, resv["name"], fmt_time(resv["start"]),
                                                          human_duration(gap)))
        feasible = [o for o in ranked if o.feasible]
        if feasible:
            best = feasible[0]
            gpu_limited = [o for o in feasible if o.gpus and o.max_concurrent is not None and o.max_concurrent <= 4]
            if req.gpus == 1 and req.count > 1 and gpu_limited and best.gpu_mem_gb >= 40:
                tips.append(
                    "limits allow only %d concurrent GPU job(s) on %s: if one run uses a fraction of the %d GB "
                    "card, pack several runs per GPU (truba_script pack=N) to multiply throughput" % (
                        gpu_limited[0].max_concurrent, gpu_limited[0].label, int(best.gpu_mem_gb)))
            slow = [o for o in feasible[1:] if o.speed < best.speed * 0.5 and (o.wait_s or 0) < (best.wait_s or 0)]
            if slow and best.speed >= 0.9:
                tips.append("%s starts sooner but its GPUs are ~%.0fx slower; ranking already accounts for that" % (
                    slow[0].label, best.speed / slow[0].speed))
        elif ranked:
            tips.append("no partition can run this request as asked; see blockers below and relax the request")
        return tips


# --------------------------------------------------------------------------- history analytics
def parse_bad_node_markers(text: str, cluster: str, window_days: float,
                           now: Optional[_dt.datetime] = None) -> Dict[str, str]:
    """Lines ``<cluster> <node> <jobid> <timestamp> <message>`` -> {node: reason} within the window."""
    now = now or _dt.datetime.now()
    result: Dict[str, str] = {}
    for line in text.splitlines():
        fields = line.split(None, 4)
        if len(fields) < 4 or fields[0] != cluster:
            continue
        when = parse_time(fields[3])
        if when is None or (now - when).total_seconds() > window_days * 86400:
            continue
        result[fields[1]] = "GPU check failed in job %s on %s%s" % (
            fields[2], when.strftime("%Y-%m-%d"), (": " + fields[4]) if len(fields) > 4 else "")
    return result



def detect_bad_nodes(jobs: Sequence[HistJob], bcfg: Dict[str, Any]) -> Dict[str, str]:
    """Nodes where jobs fail fast although the same user's jobs run fine elsewhere."""
    quick = float(bcfg.get("quick_fail_seconds", 180))
    fails: Counter = Counter()
    oks: Counter = Counter()
    for job in jobs:
        if len(job.nodes) != 1 or not job.finished:
            continue
        node = job.nodes[0]
        if job.state in FAIL_STATES and job.elapsed_s <= quick:
            fails[node] += 1
        elif job.state in ("COMPLETED", "TIMEOUT") or job.elapsed_s > quick:
            oks[node] += 1
    total_fail, total_ok = sum(fails.values()), sum(oks.values())
    result: Dict[str, str] = {}
    for node, count in fails.items():
        ratio = count / float(count + oks[node])
        other_fail, other_ok = total_fail - count, total_ok - oks[node]
        elsewhere = other_fail / float(other_fail + other_ok) if (other_fail + other_ok) else 0.0
        if (count >= int(bcfg.get("min_failures", 2)) and ratio >= float(bcfg.get("min_fail_ratio", 0.6))
                and elsewhere < 0.5 and ratio >= 2 * elsewhere and (other_fail + other_ok) > 0):
            result[node] = "auto: %d quick failure(s), %d ok in your recent jobs" % (count, oks[node])
    return result


def summarize_history(jobs: Sequence[HistJob], ecfg: Dict[str, Any], rules_for: Any = None) -> Dict[str, Any]:
    """Aggregate efficiency numbers and produce right-sizing advice per job name."""
    finished = [j for j in jobs if j.finished and j.elapsed_s > 0]
    states = Counter(j.state for j in jobs)
    gpu_hours = sum(j.gpus * j.elapsed_s for j in finished) / 3600.0
    core_hours = sum(j.cpus * j.elapsed_s for j in finished) / 3600.0
    wasted = [j for j in finished if j.state in FAIL_STATES or j.state in ("TIMEOUT", "OUT_OF_MEMORY")]
    waits: Dict[str, List[int]] = defaultdict(list)
    for job in jobs:
        if job.wait_s is not None and job.partition:
            waits[job.partition].append(job.wait_s)
    groups: Dict[Tuple[str, str], List[HistJob]] = defaultdict(list)
    for job in finished:
        groups[(job.name, job.partition)].append(job)
    advice: List[Dict[str, Any]] = []
    time_head = float(ecfg.get("time_headroom", 1.3))
    mem_head = float(ecfg.get("mem_headroom", 1.25))
    min_time = int(ecfg.get("min_time_minutes", 10)) * 60
    for (name, partition), members in sorted(groups.items(), key=lambda kv: -sum(j.elapsed_s * max(1, j.cpus) for j in kv[1])):
        done = [j for j in members if j.state == "COMPLETED"]
        entry: Dict[str, Any] = {
            "name": name, "partition": partition, "jobs": len(members), "completed": len(done),
            "failed": sum(1 for j in members if j.state in FAIL_STATES),
            "timeouts": sum(1 for j in members if j.state == "TIMEOUT"),
            "oom": sum(1 for j in members if j.state == "OUT_OF_MEMORY"), "tips": [],
        }
        effs = [j.cpu_eff for j in done if j.cpu_eff is not None]
        mems = [j.mem_eff for j in done if j.mem_eff is not None]
        times = [j.time_eff for j in done if j.time_eff is not None]
        gutil = [j.gpu_util for j in done if j.gpu_util is not None]
        entry["cpu_eff"] = statistics.mean(effs) if effs else None
        entry["mem_eff"] = max(mems) if mems else None
        entry["time_eff"] = max(times) if times else None
        entry["gpu_util"] = statistics.mean(gutil) if gutil else None
        if done:
            longest = max(j.elapsed_s for j in done)
            limit = max((j.timelimit_s or 0) for j in done)
            entry["max_elapsed_s"] = longest
            entry["timelimit_s"] = limit or None
            if limit and longest / float(limit) < float(ecfg.get("time_low", 0.3)) and len(done) >= 2:
                suggestion = max(min_time, int(math.ceil(longest * time_head / 300.0)) * 300)
                if suggestion < limit:
                    entry["suggest_time"] = fmt_slurm_time(suggestion)
                    entry["tips"].append("longest run took %s of a %s limit: --time=%s is enough and gets "
                                         "backfilled earlier" % (human_duration(longest), human_duration(limit),
                                                                 entry["suggest_time"]))
            rss = [j.max_rss_mb for j in done if j.max_rss_mb]
            req_mem = max((j.req_mem_mb or 0) for j in done)
            if rss and req_mem and max(rss) / req_mem < float(ecfg.get("mem_low", 0.3)):
                rule = rules_for(partition) if rules_for else {}
                if not (rule.get("cpus_per_gpu") or rule.get("cores_per_node")):
                    entry["suggest_mem"] = "%dG" % max(1, int(math.ceil(max(rss) * mem_head / 1024.0)))
                    entry["tips"].append("peak memory %s of %s requested: --mem=%s is enough" % (
                        fmt_mem(max(rss)), fmt_mem(req_mem), entry["suggest_mem"]))
            if effs and entry["cpu_eff"] < float(ecfg.get("cpu_low", 0.5)):
                cores = max(j.cpus for j in done)
                busy = max(1, int(round(entry["cpu_eff"] * cores)))
                rule = rules_for(partition) if rules_for else {}
                if rule.get("cpus_per_gpu") or rule.get("cores_per_node"):
                    entry["idle_fixed_cores"] = (busy, cores)
                else:
                    entry["tips"].append("only ~%d of %d cores busy: request fewer cores" % (busy, cores))
            if gutil and entry["gpu_util"] < float(ecfg.get("gpu_low", 0.5)):
                entry["tips"].append("average GPU utilisation %d%%: the GPU is starved (I/O, CPU preprocessing or "
                                     "tiny batches)" % round(entry["gpu_util"] * 100))
        if entry["timeouts"]:
            entry["tips"].append("%d run(s) hit the time limit: raise --time or checkpoint" % entry["timeouts"])
        if entry["oom"]:
            entry["tips"].append("%d run(s) ran out of memory: raise --mem" % entry["oom"])
        advice.append(entry)
    general: List[str] = []
    idle: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
    for entry in advice:
        if entry.get("idle_fixed_cores"):
            idle[entry["partition"]].append(entry.pop("idle_fixed_cores"))
    for partition, pairs in sorted(idle.items()):
        general.append("%s: %d job group(s) keep only ~%d of %d cores busy. The core count is fixed by the partition "
                       "rule, so either use them (DataLoader workers, tokenizer threads) or pack several runs into "
                       "one job (truba_script pack=N)" % (
                           partition, len(pairs), round(statistics.mean(p[0] for p in pairs)), pairs[0][1]))
    gpu_jobs = [j for j in finished if j.gpus]
    if gpu_jobs and not any(j.gpu_util is not None for j in gpu_jobs):
        general.append("SLURM does not record GPU utilisation here: generate scripts with truba_script "
                       "gpu_monitor=true to see GPU load and memory, then decide whether runs can share a GPU")
    return {
        "general": general,
        "jobs": len(jobs), "states": dict(states), "gpu_hours": round(gpu_hours, 1),
        "core_hours": round(core_hours, 1),
        "wasted_gpu_hours": round(sum(j.gpus * j.elapsed_s for j in wasted) / 3600.0, 1),
        "wasted_core_hours": round(sum(j.cpus * j.elapsed_s for j in wasted) / 3600.0, 1),
        "median_wait_s": {p: int(statistics.median(w)) for p, w in waits.items() if w},
        "groups": advice,
    }


def node_sort(names: Sequence[str]) -> List[str]:
    return sorted(names, key=natural_key)
