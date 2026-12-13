"""sbatch script generation and linting against TRUBA's partition rules."""

from __future__ import annotations

import re
import shlex
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import __version__
from .slurm import Snapshot, count_array_tasks
from .util import expand_hostlist, fmt_mem, fmt_slurm_time, parse_duration, parse_mem_mb

_SHORT = {
    "p": "partition", "N": "nodes", "n": "ntasks", "c": "cpus-per-task", "t": "time", "J": "job-name",
    "o": "output", "e": "error", "D": "chdir", "a": "array", "x": "exclude", "C": "constraint",
    "A": "account", "q": "qos", "w": "nodelist", "G": "gpus", "d": "dependency",
}
_NAME_RE = re.compile(r"^[A-Za-z0-9_.+-]{1,64}$")


def parse_sbatch_headers(text: str) -> Tuple[Dict[str, str], List[str]]:
    """Return ({long-option: value}, body lines) from a batch script."""
    options: Dict[str, str] = {}
    body: List[str] = []
    in_header = True
    for line in text.splitlines():
        stripped = line.strip()
        if in_header and stripped.startswith("#SBATCH"):
            try:
                tokens = shlex.split(stripped[len("#SBATCH"):], comments=True)
            except ValueError:
                tokens = stripped[len("#SBATCH"):].split()
            idx = 0
            while idx < len(tokens):
                tok = tokens[idx]
                if tok.startswith("--"):
                    if "=" in tok:
                        key, value = tok[2:].split("=", 1)
                    elif idx + 1 < len(tokens) and not tokens[idx + 1].startswith("-"):
                        key, value = tok[2:], tokens[idx + 1]
                        idx += 1
                    else:
                        key, value = tok[2:], ""
                    options[key] = value
                elif tok.startswith("-") and len(tok) >= 2:
                    key = _SHORT.get(tok[1], tok[1])
                    if len(tok) > 2:
                        value = tok[2:].lstrip("=")
                    elif idx + 1 < len(tokens) and not tokens[idx + 1].startswith("-"):
                        value = tokens[idx + 1]
                        idx += 1
                    else:
                        value = ""
                    options[key] = value
                idx += 1
            continue
        if stripped and not stripped.startswith("#"):
            in_header = False
        body.append(line)
    return options, body


def _gres_gpus(options: Dict[str, str]) -> int:
    total = 0
    for item in options.get("gres", "").split(","):
        item = item.strip()
        if item.startswith("gpu"):
            match = re.search(r":(\d+)$", item)
            total += int(match.group(1)) if match else 1
    return total


def headers_to_flags(options: Dict[str, str]) -> List[str]:
    """Resource-relevant headers as flags for ``sbatch --test-only``."""
    keep = ("partition", "nodes", "ntasks", "ntasks-per-node", "cpus-per-task", "gres", "gpus", "mem",
            "mem-per-cpu", "time", "constraint", "exclude", "qos", "account", "nodelist")
    return ["--%s=%s" % (key, options[key]) for key in keep if options.get(key)]


class Finding:
    def __init__(self, level: str, message: str, fix: str = ""):
        self.level = level  # error | warning | tip
        self.message = message
        self.fix = fix

    def to_dict(self) -> Dict[str, str]:
        return {"level": self.level, "message": self.message, "fix": self.fix}


def lint(text: str, snaps: Dict[str, Snapshot], advisor: Any, workdir: Optional[str] = None) -> Dict[str, Any]:
    """Check a batch script against partition rules, limits and common TRUBA pitfalls."""
    options, body = parse_sbatch_headers(text)
    findings: List[Finding] = []
    body_text = "\n".join(body)

    def add(level: str, message: str, fix: str = "") -> None:
        findings.append(Finding(level, message, fix))

    partitions = [p for p in options.get("partition", "").split(",") if p]
    cluster: Optional[str] = None
    if not partitions:
        add("error", "no --partition: the default partition is the CPU-only orfoz",
            "add #SBATCH --partition=<name> (see truba_recommend)")
    located: Dict[str, str] = {}
    for part in partitions:
        homes = [c for c, s in snaps.items() if s.ok and part in s.partitions]
        if not homes:
            add("error", "partition %r does not exist on any reachable cluster" % part,
                "valid: " + ", ".join("%s/%s" % (c, p) for c, s in snaps.items() if s.ok for p in s.partitions))
        else:
            located[part] = homes[0]
    if len(set(located.values())) > 1:
        add("error", "partitions %s live on different clusters; one job cannot span clusters" % ", ".join(partitions),
            "submit separate jobs from each cluster's login node")
    if located:
        cluster = list(located.values())[0]
    snap = snaps.get(cluster) if cluster else None

    gpus = _gres_gpus(options)
    if options.get("gpus") and not gpus:
        add("error", "--gpus is rejected by TRUBA's submit filter ('sadece GPU talebi olan isler')",
            "use #SBATCH --gres=gpu:%s" % options["gpus"])
        match = re.search(r"(\d+)$", options["gpus"])
        gpus = int(match.group(1)) if match else 1  # keep checking the remaining rules
    nodes = int(options["nodes"]) if options.get("nodes", "").isdigit() else None
    ntasks = int(options["ntasks"]) if options.get("ntasks", "").isdigit() else None
    tasks_per_node = int(options["ntasks-per-node"]) if options.get("ntasks-per-node", "").isdigit() else None
    cpus_per_task = int(options["cpus-per-task"]) if options.get("cpus-per-task", "").isdigit() else 1
    if tasks_per_node is not None:
        cores_per_node = tasks_per_node * cpus_per_task
    else:
        cores_per_node = (ntasks or 1) * cpus_per_task // max(1, nodes or 1)
    if nodes is None and partitions:
        add("warning", "no --nodes: TRUBA's per-node rules ('node basina') reject jobs without it",
            "add #SBATCH --nodes=1")

    time_s: Optional[int] = None
    if not options.get("time"):
        add("error", "no --time: the default limit is only 2 minutes", "add #SBATCH --time=HH:MM:SS")
    else:
        try:
            time_s = parse_duration(options["time"])
        except ValueError:
            add("error", "cannot parse --time=%s" % options["time"])

    for part in partitions:
        if part not in located or snap is None or located[part] != cluster:
            continue
        pinfo = snap.partitions[part]
        rules = advisor.rules(part)
        if rules.get("gpu_required") and gpus == 0:
            add("error", "%s only accepts GPU jobs" % part, "add #SBATCH --gres=gpu:1")
        cpg = rules.get("cpus_per_gpu")
        if cpg and gpus and cores_per_node != cpg * gpus:
            add("error", "%s requires exactly %d cores per GPU: %d GPU(s) need %d cores per node, script asks %d" % (
                part, cpg, gpus, cpg * gpus, cores_per_node), "set --ntasks=1 --cpus-per-task=%d" % (cpg * gpus))
        allowed = rules.get("cores_per_node")
        if allowed and cores_per_node not in allowed:
            add("error", "%s requires %s cores per node, script asks %d" % (
                part, " or ".join(str(a) for a in allowed), cores_per_node),
                "set --nodes=%d --ntasks=1 --cpus-per-task=%d (or use smp/debug for small jobs)" % (
                    nodes or 1, min([a for a in allowed if a >= cores_per_node] or [max(allowed)])))
        if time_s and pinfo.max_time_s and time_s > pinfo.max_time_s:
            add("error", "--time=%s exceeds %s's limit %s" % (options["time"], part, fmt_slurm_time(pinfo.max_time_s)),
                "lower --time or checkpoint and chain jobs")
        total_cores = cores_per_node * (nodes or 1)
        try:
            mem_mb = parse_mem_mb(options["mem"]) if options.get("mem") else None
            mem_cpu = parse_mem_mb(options["mem-per-cpu"]) if options.get("mem-per-cpu") else None
        except ValueError:
            mem_mb = mem_cpu = None
            add("error", "cannot parse the memory request")
        if pinfo.max_mem_per_cpu:
            if mem_cpu and mem_cpu > pinfo.max_mem_per_cpu:
                add("warning", "--mem-per-cpu=%s exceeds %s's max %s per core; SLURM silently adds cores" % (
                    options["mem-per-cpu"], part, fmt_mem(pinfo.max_mem_per_cpu)), "lower it or request more cores")
            if mem_mb and mem_mb > pinfo.max_mem_per_cpu * cores_per_node + 1:
                add("warning", "--mem=%s exceeds %s for %d cores on %s; SLURM silently bills extra cores (and that "
                    "counts against your account core limit)" % (
                        options["mem"], fmt_mem(pinfo.max_mem_per_cpu * cores_per_node), cores_per_node, part),
                    "use --mem<=%dG or drop --mem" % int(pinfo.max_mem_per_cpu * cores_per_node / 1024))
        limit, _used = advisor.cpu_limit(snap)
        if limit is not None and total_cores > limit:
            add("error", "the job needs %d cores but your account limit on %s is %d: it would pend forever" % (
                total_cores, cluster, limit), "reduce GPUs/cores per job")
        if options.get("exclude"):
            unknown = [n for n in expand_hostlist(options["exclude"]) if n not in snap.nodes]
            if unknown:
                add("error", "--exclude names nodes that do not exist on %s: %s (sbatch fails with 'Invalid node "
                    "name')" % (cluster, ", ".join(unknown)), "remove them")
        advisor.prepare(snap)
        suggested = advisor.exclude_list(snap, part)
        present = set(expand_hostlist(options.get("exclude", "")))
        missing = [n for n in suggested if n not in present]
        if missing:
            add("tip", "known-bad node(s) on %s: %s" % (part, ", ".join(
                "%s (%s)" % (n, snap.nodes[n].excluded) for n in missing)),
                "add #SBATCH --exclude=%s" % ",".join(sorted(present | set(suggested))))

    if options.get("array") and snap is not None:
        spec = options["array"]
        numbers = [int(n) for n in re.findall(r"\d+", spec.split("%", 1)[0])]
        if numbers and max(numbers) >= snap.max_array_size:
            add("error", "--array=%s uses index %d but MaxArraySize is %d (valid indexes 0-%d)" % (
                spec, max(numbers), snap.max_array_size, snap.max_array_size - 1),
                "use --array=0-%d and map indexes to your values inside the script (truba_script array_values)" % (
                    min(count_array_tasks(spec), snap.max_array_size) - 1))
        if "%" not in spec and count_array_tasks(spec) > 2 and gpus:
            add("tip", "the array has no %throttle; all tasks compete for your limits at once",
                "e.g. --array=%s%%2" % spec)

    if cluster:
        prefixes = advisor.cfg.cluster(cluster).get("workdir_prefixes") or []
        chdir = options.get("chdir") or workdir or ""
        if prefixes and chdir and not any(chdir.startswith(p) for p in prefixes):
            add("error", "%s rejects jobs whose working directory is outside %s (got %s)" % (
                cluster, ", ".join(prefixes), chdir), "submit from / --chdir to a directory under " + prefixes[0])
        elif prefixes and not chdir:
            add("tip", "on %s submit from a directory under %s (or add --chdir)" % (cluster, ", ".join(prefixes)))

    for key in ("output", "error"):
        value = options.get(key, "")
        if "/" in value:
            add("warning", "--%s=%s points into a directory: SLURM does not create it and the job dies without "
                "any log if it is missing" % (key, value), "mkdir -p %s before sbatch" % value.rsplit("/", 1)[0])
    if gpus and not re.search(r"nvidia-smi|cuda\.is_available|CUDA_VISIBLE_DEVICES", body_text):
        add("tip", "no GPU sanity check at job start; a broken node then burns hours on CPU fallback",
            "truba_script adds one (gpu_sanity_check)")
    if re.search(r"\bconda activate\b", body_text) and "conda.sh" not in body_text and "conda shell" not in body_text:
        add("warning", "conda activate without sourcing conda.sh fails in batch jobs",
            "source /arf/sw/comp/python/miniconda3/etc/profile.d/conda.sh first")
    if cpus_per_task > 1 and "OMP_NUM_THREADS" not in body_text and "srun" not in body_text:
        add("tip", "OMP_NUM_THREADS is not set; libraries may oversubscribe or underuse the %d cores" % cpus_per_task,
            "export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK")
    return {
        "cluster": cluster, "partitions": partitions, "options": options, "gpus": gpus,
        "cores_per_node": cores_per_node, "nodes": nodes or 1, "time_s": time_s,
        "findings": findings, "errors": sum(1 for f in findings if f.level == "error"),
        "warnings": sum(1 for f in findings if f.level == "warning"),
    }


def _quote_lines(lines: Sequence[str]) -> List[str]:
    return [str(line).rstrip("\n") for line in lines if str(line).strip()]


def generate(spec: Dict[str, Any], scfg: Dict[str, Any], flags: Sequence[str], cluster: str,
             submit_command: str, notes: Sequence[str] = ()) -> str:
    """Render a batch script. ``flags`` are the resource flags chosen by the advisor."""
    name = spec.get("job_name") or "job"
    if not _NAME_RE.match(name):
        raise ValueError("job_name may only contain letters, digits and _.+- (max 64 chars)")
    commands = _quote_lines(spec.get("commands") or [])
    if not commands:
        raise ValueError("commands must contain at least one shell command")
    flag_map = dict(f[2:].split("=", 1) for f in flags if f.startswith("--") and "=" in f)
    gpus = int(spec.get("gpus") or _gres_gpus(flag_map))
    cpus = int(spec.get("cpus") or flag_map.get("cpus-per-task") or 1)
    lines: List[str] = [scfg.get("shebang") or "#!/bin/bash", "#SBATCH --job-name=%s" % name]
    lines += ["#SBATCH %s" % flag for flag in flags]
    array = spec.get("array")
    array_values = spec.get("array_values") or []
    if array_values and not array:
        array = "0-%d" % (len(array_values) - 1)
    if array:
        throttle = spec.get("array_throttle")
        array = str(array)
        if throttle and "%" not in array:
            array = "%s%%%d" % (array, int(throttle))
        lines.append("#SBATCH --array=%s" % array)
    log_dir = (spec.get("log_dir") if spec.get("log_dir") is not None else scfg.get("log_dir") or "").rstrip("/")
    pattern = scfg.get("array_output_pattern") if array else scfg.get("output_pattern")
    out_path = "%s/%s" % (log_dir, pattern) if log_dir else pattern
    lines.append("#SBATCH --output=%s" % out_path)
    if scfg.get("separate_stderr"):
        lines.append("#SBATCH --error=%s" % re.sub(r"\.out$", ".err", out_path))
    for key, flag in (("account", "--account"), ("qos", "--qos")):
        value = spec.get(key) or scfg.get(key)
        if value and not any(f.startswith(flag + "=") for f in flags):
            lines.append("#SBATCH %s=%s" % (flag, value))
    mail_user = spec.get("mail_user") or scfg.get("mail_user")
    if mail_user:
        lines.append("#SBATCH --mail-user=%s" % mail_user)
        lines.append("#SBATCH --mail-type=%s" % (spec.get("mail_type") or scfg.get("mail_type") or "END,FAIL"))
    requeue = spec.get("requeue") if spec.get("requeue") is not None else scfg.get("requeue")
    signal_s = int(spec.get("signal_seconds") if spec.get("signal_seconds") is not None else scfg.get("signal_seconds") or 0)
    if requeue:
        lines.append("#SBATCH --requeue")
        lines.append("#SBATCH --open-mode=append")
    if signal_s > 0:
        lines.append("#SBATCH --signal=B:USR1@%d" % signal_s)
    if spec.get("dependency"):
        lines.append("#SBATCH --dependency=%s" % spec["dependency"])
    for extra in spec.get("extra_sbatch") or []:
        extra = str(extra).strip()
        if not extra.startswith("-"):
            raise ValueError("extra_sbatch entries must be sbatch flags (got %r)" % extra)
        lines.append("#SBATCH %s" % extra)
    lines.append("#")
    lines.append("# Generated by truba-mcp %s for the %s cluster." % (__version__, cluster))
    lines.append("# Submit:  %s" % submit_command)
    if log_dir:
        lines.append("# First:   mkdir -p %s   (SLURM does not create log directories)" % log_dir)
    for note in notes:
        lines.append("# Note:    %s" % note)
    lines.append("")
    if scfg.get("strict_mode", True):
        lines.append("set -eo pipefail")
    if scfg.get("print_job_info", True):
        lines.append('echo "[job] ${SLURM_JOB_ID:-local} ${SLURM_JOB_NAME:-} on $(hostname) | '
                     'partition=${SLURM_JOB_PARTITION:-?} cpus=${SLURM_CPUS_PER_TASK:-?} '
                     'gpus=${CUDA_VISIBLE_DEVICES:-none} | $(date)"')
    lines.append("")
    modules = spec.get("modules") if spec.get("modules") is not None else scfg.get("modules") or []
    if modules:
        lines.append("module purge")
        lines += ["module load %s" % m for m in modules]
        lines.append("")
    conda_env = spec.get("conda_env") or scfg.get("conda_env")
    if conda_env:
        lines.append("source %s" % shlex.quote(scfg.get("conda_init") or "~/miniconda3/etc/profile.d/conda.sh"))
        lines.append("conda activate %s" % shlex.quote(conda_env))
        lines.append("")
    env: Dict[str, Any] = dict(scfg.get("env") or {})
    hf_offline = spec.get("hf_offline") if spec.get("hf_offline") is not None else scfg.get("hf_offline")
    if hf_offline:
        env.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1"})
    env.update(spec.get("env") or {})
    pack = max(1, int(spec.get("pack") or 1))
    omp = scfg.get("omp_threads", "auto")
    if omp == "auto":
        env.setdefault("OMP_NUM_THREADS", "${SLURM_CPUS_PER_TASK:-1}" if pack == 1 else str(max(1, cpus // pack)))
    elif omp:
        env.setdefault("OMP_NUM_THREADS", str(omp))
    for key, value in env.items():
        if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", str(key)):
            raise ValueError("invalid environment variable name %r" % key)
        value = str(value)
        rendered = '"%s"' % value if value.startswith("${") else shlex.quote(value)
        lines.append("export %s=%s" % (key, rendered))
    lines.append("")
    sanity = spec.get("gpu_sanity_check") if spec.get("gpu_sanity_check") is not None else scfg.get("gpu_sanity_check")
    if gpus and sanity:
        marker = (scfg.get("bad_node_marker") or "").replace("~/", "$HOME/")
        lines.append("# --- GPU sanity check: fail in seconds instead of training on CPU for hours")
        lines.append("gpu_fail() {")
        lines.append('  echo "[job] GPU check failed on $(hostname): $1" >&2')
        if marker:
            lines.append('  mkdir -p "$(dirname "%s")" 2>/dev/null && echo "%s $(hostname) ${SLURM_JOB_ID:-0} '
                         '$(date +%%FT%%T) $1" >> "%s" || true' % (marker, cluster, marker))
        lines.append("  exit 2")
        lines.append("}")
        if sanity in ("auto", "nvidia-smi", True):
            lines.append('nvidia-smi -L >/dev/null 2>&1 || gpu_fail "nvidia-smi sees no GPU"')
        if sanity in ("auto", "torch", True):
            guard = "if python3 -c 'import torch' 2>/dev/null; then\n  " if sanity != "torch" else ""
            check = ('python3 -c "import torch,sys; ok=torch.cuda.is_available(); '
                     "print('[job] torch', torch.__version__, 'cuda', ok, "
                     "torch.cuda.get_device_name(0) if ok else ''); sys.exit(0 if ok else 1)\" "
                     '|| gpu_fail "torch cannot use CUDA"')
            lines.append(guard + check + ("\nfi" if guard else ""))
        lines.append("")
    monitor = spec.get("gpu_monitor") if spec.get("gpu_monitor") is not None else scfg.get("gpu_monitor")
    if gpus and monitor:
        mon_dir = (scfg.get("gpu_monitor_dir") or "~/.cache/truba-mcp/gpu").replace("~/", "$HOME/")
        lines.append("# --- GPU usage log (read back by truba_job / truba_history)")
        lines.append('GPU_LOG="%s/%s-${SLURM_JOB_ID}.csv"' % (mon_dir, cluster))
        lines.append('mkdir -p "$(dirname "$GPU_LOG")"')
        lines.append("nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total "
                     '--format=csv,noheader,nounits -l %d > "$GPU_LOG" 2>/dev/null &' % int(scfg.get("gpu_monitor_interval", 30)))
        lines.append("GPU_MONITOR_PID=$!")
        lines.append("trap 'kill $GPU_MONITOR_PID 2>/dev/null || true' EXIT")
        lines.append("")
    if array_values:
        rendered = " ".join(shlex.quote(str(v)) for v in array_values)
        lines.append("# --- array index -> value (SLURM indexes must stay below MaxArraySize)")
        lines.append("VALUES=(%s)" % rendered)
        lines.append('VALUE="${VALUES[$SLURM_ARRAY_TASK_ID]}"')
        lines.append('echo "[job] array task $SLURM_ARRAY_TASK_ID -> VALUE=$VALUE"')
        lines.append("")
    lines += _quote_lines(spec.get("preamble") if spec.get("preamble") is not None else scfg.get("preamble") or [])
    if pack > 1:
        lines.append("# --- run up to %d commands at once on the allocated GPU(s)" % pack)
        lines.append("CMDS=(")
        lines += ["  %s" % shlex.quote(cmd) for cmd in commands]
        lines.append(")")
        lines.append("pids=(); fail=0")
        lines.append('running() { local n=0 p; for p in "${pids[@]}"; do if kill -0 "$p" 2>/dev/null; then n=$((n+1)); fi; done; echo "$n"; }')
        lines.append('for i in "${!CMDS[@]}"; do')
        lines.append("  while (( $(running) >= %d )); do sleep 2; done" % pack)
        lines.append('  echo "[pack] start $i: ${CMDS[$i]}"')
        lines.append('  bash -c "${CMDS[$i]}" > "${SLURM_JOB_NAME:-job}-${SLURM_JOB_ID:-0}-pack$i.log" 2>&1 &')
        lines.append("  pids+=($!)")
        lines.append("done")
        lines.append('for p in "${pids[@]}"; do wait "$p" || fail=1; done')
        lines.append('echo "[pack] all done (fail=$fail)"')
        tail = ["exit $fail"]
    elif signal_s > 0:
        lines.append("# --- SIGUSR1 arrives %ds before the time limit: pass it to the workload so it can checkpoint" % signal_s)
        lines.append("main() {")
        lines += ["  %s" % cmd for cmd in commands]
        lines.append("}")
        lines.append("main &")
        lines.append("MAIN_PID=$!")
        lines.append("trap 'NEAR_LIMIT=1; echo \"[job] time limit near: signalling the workload\"; "
                     "pkill -USR1 -P $MAIN_PID 2>/dev/null || true' USR1")
        lines.append("rc=0")
        lines.append("wait $MAIN_PID || rc=$?")
        lines.append('if [ -n "${NEAR_LIMIT:-}" ]; then')
        lines.append("  rc=0; wait $MAIN_PID || rc=$?   # the workload is checkpointing: wait for its real exit")
        if requeue:
            lines.append('  echo "[job] requeueing to continue from the checkpoint"')
            lines.append("  scontrol requeue $SLURM_JOB_ID")
        lines.append("fi")
        tail = ["exit $rc"]
    else:
        lines += commands
        tail = []
    lines += _quote_lines(spec.get("epilogue") if spec.get("epilogue") is not None else scfg.get("epilogue") or [])
    if scfg.get("print_job_info", True):
        lines.append('echo "[job] finished $(date)"')
    lines += tail
    return "\n".join(lines) + "\n"
