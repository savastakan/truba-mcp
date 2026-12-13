"""Runs SLURM commands on the right cluster: locally when we are on one of its
login nodes, otherwise through one multiplexed SSH round trip.

Commands are always argv lists (never interpolated shell strings) and the
executable must be on an allow-list, so tool arguments cannot inject commands.
"""

from __future__ import annotations

import getpass
import logging
import os
import secrets
import shlex
import shutil
import socket
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Sequence, Tuple

from .config import Config

log = logging.getLogger("truba_mcp.runner")

READ_ONLY_BINARIES = {
    "scontrol", "sinfo", "squeue", "sacct", "sacctmgr", "sshare", "sprio", "sstat",
    "sbatch",  # only ever invoked with --test-only outside the gated submit tool
    "lfs", "tail", "date", "id", "test", "df", "printenv",
}
MUTATING_BINARIES = {"scancel", "mkdir"}
_SCONTROL_READ_VERBS = {"show", "-d", "-o", "--details", "--oneliner", "version", "ping"}


class RunnerError(Exception):
    pass


class CmdResult:
    __slots__ = ("argv", "rc", "out", "err", "cluster", "host", "elapsed", "cached")

    def __init__(self, argv: Sequence[str], rc: int, out: str, err: str, cluster: str, host: str,
                 elapsed: float = 0.0, cached: bool = False):
        self.argv = list(argv)
        self.rc = rc
        self.out = out
        self.err = err
        self.cluster = cluster
        self.host = host
        self.elapsed = elapsed
        self.cached = cached

    @property
    def ok(self) -> bool:
        return self.rc == 0

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return "<CmdResult %s rc=%s %d bytes>" % (" ".join(self.argv[:3]), self.rc, len(self.out))


class Cmd:
    """One command plus its cache policy."""

    __slots__ = ("argv", "ttl", "cwd", "timeout", "mutating")

    def __init__(self, argv: Sequence[str], ttl: float = 0, cwd: Optional[str] = None,
                 timeout: Optional[float] = None, mutating: bool = False):
        self.argv = [str(a) for a in argv]
        self.ttl = ttl
        self.cwd = cwd
        self.timeout = timeout
        self.mutating = mutating


def check_allowed(cmd: Cmd) -> None:
    binary = cmd.argv[0] if cmd.argv else ""
    if binary in READ_ONLY_BINARIES:
        if binary == "sbatch" and "--test-only" not in cmd.argv and not cmd.mutating:
            raise RunnerError("refusing to run sbatch without --test-only outside the submit tool")
        if binary == "scontrol" and not cmd.mutating:
            verbs = [a for a in cmd.argv[1:] if not a.startswith("-")]
            if not verbs or verbs[0] not in _SCONTROL_READ_VERBS:
                raise RunnerError("refusing scontrol %s (read-only verbs only)" % (verbs[:1] or ["?"])[0])
        if binary == "sacctmgr":
            verbs = [a for a in cmd.argv[1:] if not a.startswith("-")]
            if not verbs or verbs[0] not in ("show", "list"):
                raise RunnerError("refusing sacctmgr %s (show/list only)" % (verbs[:1] or ["?"])[0])
        return
    if binary in MUTATING_BINARIES and cmd.mutating:
        return
    raise RunnerError("command %r is not on the allow-list" % binary)


class Runner:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self._cache: Dict[Tuple, Tuple[float, CmdResult]] = {}
        self._lock = threading.Lock()
        self._good_host: Dict[str, str] = {}
        self._users: Dict[str, str] = {}
        self._local: Dict[str, bool] = {}
        self._local_cluster_name: Optional[str] = None
        self._hostname = socket.gethostname().split(".")[0]
        self.stats = {"commands": 0, "cache_hits": 0, "ssh_calls": 0}

    # ------------------------------------------------------------------ topology
    def clusters(self) -> List[str]:
        return self.cfg.cluster_names()

    def is_local(self, cluster: str) -> bool:
        if cluster in self._local:
            return self._local[cluster]
        ccfg = self.cfg.cluster(cluster)
        transport = ccfg.get("transport", "auto")
        if transport == "local":
            local = True
        elif transport == "ssh":
            local = False
        else:
            local = self._hostname in ccfg.get("hosts", []) or self._detect_local_cluster() == cluster
        self._local[cluster] = local
        return local

    def _detect_local_cluster(self) -> Optional[str]:
        if self._local_cluster_name is None:
            name = ""
            if shutil.which("scontrol"):
                try:
                    proc = subprocess.run(["scontrol", "show", "config"], stdout=subprocess.PIPE,
                                          stderr=subprocess.DEVNULL, universal_newlines=True, timeout=10)
                    for line in proc.stdout.splitlines():
                        if line.startswith("ClusterName"):
                            name = line.split("=", 1)[1].strip()
                            break
                except (OSError, subprocess.SubprocessError):
                    name = ""
            self._local_cluster_name = name
        return self._local_cluster_name or None

    def describe(self, cluster: str) -> str:
        if self.is_local(cluster):
            return "local (%s)" % self._hostname
        return "ssh %s" % self._good_host.get(cluster, self.cfg.cluster(cluster)["hosts"][0])

    def submit_host(self, cluster: str) -> Optional[str]:
        """Host to ssh into for this cluster, or None when commands run locally."""
        if self.is_local(cluster):
            return None
        return self._good_host.get(cluster, self.cfg.cluster(cluster)["hosts"][0])

    def user(self, cluster: str) -> str:
        if cluster in self._users:
            return self._users[cluster]
        user = self.cfg.cluster(cluster).get("user") or self.cfg.get("user")
        if not user:
            if self.is_local(cluster):
                user = getpass.getuser()
            else:
                res = self.run(cluster, ["id", "-un"])
                user = res.out.strip() if res.ok and res.out.strip() else getpass.getuser()
        self._users[cluster] = user
        return user

    def home(self, cluster: str) -> str:
        """Home directory on the cluster side (for ~ expansion in configured paths)."""
        key = "home:" + cluster
        if key not in self._users:
            if self.is_local(cluster):
                self._users[key] = os.path.expanduser("~")
            else:
                res = self.run(cluster, ["printenv", "HOME"])
                self._users[key] = res.out.strip() if res.ok and res.out.strip() else "~"
        return self._users[key]

    def expand(self, cluster: str, path: str) -> str:
        return self.home(cluster) + path[1:] if path.startswith("~/") else path

    # ------------------------------------------------------------------ execution
    def run(self, cluster: str, argv: Sequence[str], ttl: float = 0, cwd: Optional[str] = None,
            timeout: Optional[float] = None, mutating: bool = False, refresh: bool = False) -> CmdResult:
        return self.run_many(cluster, [Cmd(argv, ttl, cwd, timeout, mutating)], refresh=refresh)[0]

    def run_many(self, cluster: str, cmds: Sequence[Cmd], refresh: bool = False) -> List[CmdResult]:
        """Run several commands on one cluster; cached results are reused and the
        rest share a single SSH round trip (or a small local thread pool)."""
        if cluster not in self.cfg.data.get("clusters", {}):
            raise RunnerError("unknown cluster %r (known: %s)" % (cluster, ", ".join(self.clusters())))
        for cmd in cmds:
            check_allowed(cmd)
        results: List[Optional[CmdResult]] = [None] * len(cmds)
        pending: List[int] = []
        use_cache = bool(self.cfg.get("cache.enabled", True))
        now = time.time()
        for idx, cmd in enumerate(cmds):
            key = (cluster, tuple(cmd.argv), cmd.cwd)
            if use_cache and cmd.ttl > 0 and not refresh and not cmd.mutating:
                with self._lock:
                    hit = self._cache.get(key)
                if hit and now - hit[0] <= cmd.ttl:
                    cached = hit[1]
                    results[idx] = CmdResult(cached.argv, cached.rc, cached.out, cached.err, cluster,
                                             cached.host, 0.0, True)
                    self.stats["cache_hits"] += 1
                    continue
            pending.append(idx)
        if pending:
            todo = [cmds[i] for i in pending]
            fresh = self._run_local(cluster, todo) if self.is_local(cluster) else self._run_ssh(cluster, todo)
            for idx, res in zip(pending, fresh):
                results[idx] = res
                cmd = cmds[idx]
                if use_cache and cmd.ttl > 0 and res.ok and not cmd.mutating:
                    with self._lock:
                        self._cache[(cluster, tuple(cmd.argv), cmd.cwd)] = (time.time(), res)
        return [r for r in results if r is not None]

    def clear_cache(self, cluster: Optional[str] = None) -> int:
        with self._lock:
            keys = [k for k in self._cache if cluster is None or k[0] == cluster]
            for key in keys:
                del self._cache[key]
        return len(keys)

    def _env(self) -> Dict[str, str]:
        return {str(k): str(v) for k, v in (self.cfg.get("runner.env") or {}).items()}

    def _timeout(self, cmd: Cmd) -> float:
        return float(cmd.timeout or self.cfg.get("timeouts.command", 30))

    def _run_local(self, cluster: str, cmds: Sequence[Cmd]) -> List[CmdResult]:
        env = dict(os.environ)
        env.update(self._env())

        def one(cmd: Cmd) -> CmdResult:
            start = time.time()
            self.stats["commands"] += 1
            try:
                proc = subprocess.run(cmd.argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                      stdin=subprocess.DEVNULL, universal_newlines=True, errors="replace",
                                      timeout=self._timeout(cmd), env=env, cwd=cmd.cwd)
                return CmdResult(cmd.argv, proc.returncode, proc.stdout, proc.stderr, cluster,
                                 self._hostname, time.time() - start)
            except subprocess.TimeoutExpired:
                return CmdResult(cmd.argv, 124, "", "timed out after %ss" % self._timeout(cmd), cluster,
                                 self._hostname, time.time() - start)
            except OSError as exc:
                return CmdResult(cmd.argv, 127, "", "%s: %s" % (cmd.argv[0], exc), cluster,
                                 self._hostname, time.time() - start)

        if len(cmds) == 1:
            return [one(cmds[0])]
        workers = max(1, min(int(self.cfg.get("runner.max_parallel", 4)), len(cmds)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(one, cmds))

    # ------------------------------------------------------------------ ssh
    def _ssh_argv(self, host: str) -> List[str]:
        ssh = self.cfg.get("ssh") or {}
        argv = [ssh.get("binary", "ssh"), "-T"] + [str(o) for o in ssh.get("options", [])]
        argv += ["-o", "ConnectTimeout=%d" % int(ssh.get("connect_timeout", 8))]
        if ssh.get("control_master"):
            path = os.path.expanduser(str(ssh.get("control_path", "~/.ssh/truba-mcp-%C")))
            try:
                os.makedirs(os.path.dirname(path), mode=0o700, exist_ok=True)
            except OSError:
                pass
            argv += ["-o", "ControlMaster=auto", "-o", "ControlPath=%s" % path,
                     "-o", "ControlPersist=%s" % ssh.get("control_persist", "10m")]
        if ssh.get("jump_host"):
            argv += ["-J", str(ssh["jump_host"])]
        if ssh.get("identity_file"):
            argv += ["-i", os.path.expanduser(str(ssh["identity_file"]))]
        target = (ssh.get("host_map") or {}).get(host, host)
        return argv + [target, "bash", "-s"]

    def build_remote_script(self, cmds: Sequence[Cmd], token: str) -> str:
        """Length-framed batch script: immune to login banners and odd output."""
        exports = " ".join("%s=%s" % (k, shlex.quote(v)) for k, v in sorted(self._env().items()))
        lines = [
            'T=$(mktemp -d "${TMPDIR:-/tmp}/truba-mcp.XXXXXX") || exit 97',
            "trap 'rm -rf \"$T\"' EXIT",
            "export %s" % exports if exports else ":",
        ]
        for idx, cmd in enumerate(cmds):
            body = " ".join(shlex.quote(a) for a in cmd.argv)
            body = "timeout %d %s" % (int(self._timeout(cmd)), body)
            if cmd.cwd:
                body = "cd %s && %s" % (shlex.quote(cmd.cwd), body)
            lines.append('( %s ) >"$T/o" 2>"$T/e" </dev/null; rc=$?' % body)
            lines.append(
                'printf \'\\n@@%s %d %%d %%d %%d\\n\' "$rc" "$(wc -c <"$T/o")" "$(wc -c <"$T/e")"; '
                'cat "$T/o" "$T/e"' % (token, idx)
            )
        lines.append("printf '\\n@@%s end\\n'" % token)
        return "\n".join(lines) + "\n"

    @staticmethod
    def parse_remote_output(raw: bytes, token: str, count: int) -> Dict[int, Tuple[int, str, str]]:
        marker = ("\n@@%s " % token).encode()
        parsed: Dict[int, Tuple[int, str, str]] = {}
        pos = 0
        while True:
            start = raw.find(marker, pos)
            if start < 0:
                break
            line_end = raw.find(b"\n", start + len(marker))
            if line_end < 0:
                break
            fields = raw[start + len(marker):line_end].split()
            if fields[:1] == [b"end"]:
                break
            try:
                idx, rc, out_len, err_len = (int(f) for f in fields[:4])
            except ValueError:
                pos = line_end
                continue
            body = line_end + 1
            out = raw[body:body + out_len]
            err = raw[body + out_len:body + out_len + err_len]
            if idx < count:
                parsed[idx] = (rc, out.decode("utf-8", "replace"), err.decode("utf-8", "replace"))
            pos = body + out_len + err_len - 1
        return parsed

    def _run_ssh(self, cluster: str, cmds: Sequence[Cmd]) -> List[CmdResult]:
        hosts = list(self.cfg.cluster(cluster).get("hosts", []))
        preferred = self._good_host.get(cluster)
        if preferred in hosts:
            hosts.remove(preferred)
            hosts.insert(0, preferred)
        token = secrets.token_hex(8)
        script = self.build_remote_script(cmds, token)
        total_timeout = sum(self._timeout(c) for c in cmds) + int(self.cfg.get("ssh.connect_timeout", 8)) + 10
        last_error = "no hosts configured"
        for host in hosts:
            start = time.time()
            self.stats["ssh_calls"] += 1
            try:
                proc = subprocess.run(self._ssh_argv(host), input=script.encode(), stdout=subprocess.PIPE,
                                      stderr=subprocess.PIPE, timeout=total_timeout)
            except subprocess.TimeoutExpired:
                last_error = "ssh %s timed out after %ds" % (host, total_timeout)
                log.warning(last_error)
                continue
            except OSError as exc:
                raise RunnerError("cannot execute ssh: %s" % exc)
            parsed = self.parse_remote_output(proc.stdout, token, len(cmds))
            if not parsed and proc.returncode != 0:
                last_error = "ssh %s failed (rc=%d): %s" % (
                    host, proc.returncode, proc.stderr.decode("utf-8", "replace").strip()[-300:])
                log.warning(last_error)
                continue
            self._good_host[cluster] = host
            elapsed = time.time() - start
            self.stats["commands"] += len(cmds)
            results = []
            for idx, cmd in enumerate(cmds):
                rc, out, err = parsed.get(idx, (255, "", "no output received from %s" % host))
                if rc == 124 and not err:
                    err = "timed out after %ss" % self._timeout(cmd)
                results.append(CmdResult(cmd.argv, rc, out, err, cluster, host, elapsed))
            return results
        return [CmdResult(c.argv, 255, "", last_error, cluster, hosts[0] if hosts else "?") for c in cmds]

    # ------------------------------------------------------------------ files
    def tail_file(self, cluster: str, path: str, lines: int, ttl: float = 0) -> CmdResult:
        return self.run(cluster, ["tail", "-n", str(int(lines)), "--", path], ttl=ttl)

    def write_file(self, cluster: str, path: str, content: str, mode: int = 0o644) -> None:
        """Write a text file on the cluster's shared filesystem (gated by permissions.allow_write)."""
        if self.is_local(cluster):
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(content)
            os.chmod(path, mode)
            return
        host = self.submit_host(cluster) or ""
        delim = "TRUBA_MCP_EOF_%s" % secrets.token_hex(8)
        script = "mkdir -p -- %s && cat > %s << '%s'\n%s\n%s\nchmod %o %s\n" % (
            shlex.quote(os.path.dirname(path) or "."), shlex.quote(path), delim,
            content.rstrip("\n"), delim, mode, shlex.quote(path))
        proc = subprocess.run(self._ssh_argv(host), input=script.encode(), stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, timeout=60)
        if proc.returncode != 0:
            raise RunnerError("could not write %s on %s: %s" % (
                path, host, proc.stderr.decode("utf-8", "replace").strip()[-300:]))
