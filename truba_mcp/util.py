"""Small parsing/formatting helpers shared by every module (stdlib only)."""

from __future__ import annotations

import datetime as _dt
import math
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence

NULLISH = {"", "N/A", "n/a", "(null)", "None", "NONE", "Unknown", "UNKNOWN", "N"}

_UNIT_SECONDS = {"s": 1, "m": 60, "h": 3600, "d": 86400, "w": 604800}
_HUMAN_RE = re.compile(r"(\d+(?:\.\d+)?)\s*([smhdw])", re.I)


def parse_duration(value: Any) -> Optional[int]:
    """Parse a SLURM or human duration into seconds.

    Accepts every sbatch ``--time`` form (``MM``, ``MM:SS``, ``HH:MM:SS``,
    ``D-HH``, ``D-HH:MM``, ``D-HH:MM:SS``) plus human forms such as ``4h``,
    ``90m``, ``1d12h`` and ``1.5h``.  A bare number means minutes, as in SLURM.
    Returns ``None`` for UNLIMITED / unknown values.
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return int(round(float(value) * 60))
    text = str(value).strip()
    if text in NULLISH or text.upper() in ("UNLIMITED", "INFINITE", "NOT_SET", "PARTITION_LIMIT"):
        return None
    if re.fullmatch(r"\d+(\.\d+)?", text):
        return int(round(float(text) * 60))
    human = _HUMAN_RE.findall(text)
    if human and _HUMAN_RE.sub("", text).strip() == "":
        return int(round(sum(float(n) * _UNIT_SECONDS[u.lower()] for n, u in human)))
    days = 0
    rest = text
    if "-" in text:
        day_part, rest = text.split("-", 1)
        if not day_part.isdigit():
            raise ValueError("invalid duration: %r" % (value,))
        days = int(day_part)
    parts = rest.split(":")
    if not all(re.fullmatch(r"\d+(\.\d+)?", p) for p in parts) or len(parts) > 3:
        raise ValueError("invalid duration: %r" % (value,))
    nums = [float(p) for p in parts]
    if "-" in text:  # D-HH[:MM[:SS]]
        nums += [0.0] * (3 - len(nums))
        hours, minutes, seconds = nums
    elif len(nums) == 3:
        hours, minutes, seconds = nums
    elif len(nums) == 2:  # MM:SS
        hours, (minutes, seconds) = 0.0, nums
    else:
        hours, minutes, seconds = 0.0, nums[0], 0.0
    return int(round(days * 86400 + hours * 3600 + minutes * 60 + seconds))


def fmt_slurm_time(seconds: Optional[float]) -> str:
    """Seconds -> ``D-HH:MM:SS`` (the form sbatch accepts everywhere)."""
    if seconds is None:
        return "UNLIMITED"
    total = int(math.ceil(max(0.0, seconds) / 60.0)) * 60  # sbatch rounds to minutes
    days, rem = divmod(total, 86400)
    hours, rem = divmod(rem, 3600)
    minutes, secs = divmod(rem, 60)
    if days:
        return "%d-%02d:%02d:%02d" % (days, hours, minutes, secs)
    return "%02d:%02d:%02d" % (hours, minutes, secs)


def human_duration(seconds: Optional[float]) -> str:
    """Seconds -> short human text (``3d 4h``, ``2h 05m``, ``45s``)."""
    if seconds is None:
        return "?"
    seconds = int(round(seconds))
    sign = "-" if seconds < 0 else ""
    seconds = abs(seconds)
    if seconds < 60:
        return "%s%ds" % (sign, seconds)
    if seconds < 3600:
        return "%s%dm" % (sign, seconds // 60)
    if seconds < 86400:
        return "%s%dh %02dm" % (sign, seconds // 3600, (seconds % 3600) // 60)
    return "%s%dd %dh" % (sign, seconds // 86400, (seconds % 86400) // 3600)


_MEM_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([KMGTP]?)(?:i?B)?([cn]?)\s*$", re.I)
_MEM_FACTOR = {"": 1.0, "K": 1.0 / 1024, "M": 1.0, "G": 1024.0, "T": 1024.0 ** 2, "P": 1024.0 ** 3}


def parse_mem_mb(value: Any, default_unit: str = "M") -> Optional[float]:
    """Parse ``224000M`` / ``437.50G`` / ``8G`` / ``4000Mc`` into megabytes."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value) * _MEM_FACTOR[default_unit.upper()]
    text = str(value).strip()
    if text in NULLISH:
        return None
    match = _MEM_RE.match(text)
    if not match:
        raise ValueError("invalid memory size: %r" % (value,))
    number, unit, _per = match.groups()
    return float(number) * _MEM_FACTOR[(unit or default_unit).upper()]


def fmt_mem(mb: Optional[float]) -> str:
    if mb is None:
        return "?"
    if mb >= 1024 * 1024:
        return "%.1f TB" % (mb / 1024.0 / 1024.0)
    if mb >= 1024:
        gb = mb / 1024.0
        return ("%.0f GB" if gb >= 10 else "%.1f GB") % gb
    return "%.0f MB" % mb


def parse_tres(text: Optional[str]) -> Dict[str, str]:
    """``cpu=16,mem=224000M,gres/gpu=1`` -> dict (values kept as strings)."""
    result: Dict[str, str] = {}
    if not text or text in NULLISH:
        return result
    for item in text.split(","):
        if "=" in item:
            key, val = item.split("=", 1)
            result[key.strip()] = val.strip()
    return result


def tres_int(tres: Dict[str, str], key: str) -> int:
    try:
        return int(float(tres.get(key, "0") or 0))
    except ValueError:
        return 0


def parse_time(text: Optional[str]) -> Optional[_dt.datetime]:
    """SLURM ISO timestamp -> naive datetime in cluster-local time."""
    if not text:
        return None
    text = text.strip()
    if text in NULLISH:
        return None
    for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M"):
        try:
            return _dt.datetime.strptime(text, fmt)
        except ValueError:
            continue
    return None


def fmt_time(value: Optional[_dt.datetime]) -> str:
    return value.strftime("%Y-%m-%d %H:%M") if value else "?"


_GRES_COUNT_RE = re.compile(r"^(\d+)([KMG]?)$", re.I)


def parse_gres_gpus(text: Optional[str]) -> Dict[str, int]:
    """Parse a Gres/GresUsed string into ``{gpu_type: count}``.

    Handles ``gpu:4``, ``gpu:h100:4``, ``gpu:a100:8(S:0-1)``,
    ``gpu:(null):2(IDX:0-1)`` and comma separated mixtures.  Untyped GPUs are
    stored under the empty-string key.
    """
    result: Dict[str, int] = {}
    if not text or text in NULLISH:
        return result
    for item in re.split(r",(?![^(]*\))", text):
        item = re.sub(r"\(.*?\)", "", item).strip()
        parts = item.split(":")
        if not parts or parts[0] != "gpu":
            continue
        gtype = ""
        count = 1
        if len(parts) == 2:
            match = _GRES_COUNT_RE.match(parts[1])
            if match:
                count = int(match.group(1))
            else:
                gtype = parts[1]
        elif len(parts) >= 3:
            gtype = parts[1]
            match = _GRES_COUNT_RE.match(parts[2])
            count = int(match.group(1)) if match else 0
        if gtype in ("null", "N/A"):
            gtype = ""
        result[gtype] = result.get(gtype, 0) + count
    return result


def expand_hostlist(text: Optional[str]) -> List[str]:
    """Expand ``kolyoz[1-24,26-60],akya1`` into individual node names."""
    if not text or text in NULLISH:
        return []
    names: List[str] = []
    for chunk in re.split(r",(?![^\[]*\])", text.strip()):
        chunk = chunk.strip()
        if not chunk:
            continue
        names.extend(_expand_chunk(chunk))
    return names


def _expand_chunk(chunk: str) -> List[str]:
    match = re.search(r"\[([^\]]+)\]", chunk)
    if not match:
        return [chunk]
    prefix, suffix = chunk[: match.start()], chunk[match.end():]
    out: List[str] = []
    for part in match.group(1).split(","):
        if "-" in part:
            lo, hi = part.split("-", 1)
            width = len(lo) if lo.startswith("0") else 0
            for num in range(int(lo), int(hi) + 1):
                out.extend(_expand_chunk("%s%s%s" % (prefix, str(num).zfill(width), suffix)))
        else:
            out.extend(_expand_chunk("%s%s%s" % (prefix, part, suffix)))
    return out


def natural_key(name: str) -> List[Any]:
    return [int(tok) if tok.isdigit() else tok for tok in re.split(r"(\d+)", name)]


def table(headers: Sequence[str], rows: Iterable[Sequence[Any]], right: Sequence[int] = ()) -> str:
    """Render a compact aligned text table (``right`` = right-aligned column indexes)."""
    str_rows = [["" if cell is None else str(cell) for cell in row] for row in rows]
    widths = [len(h) for h in headers]
    for row in str_rows:
        for idx, cell in enumerate(row):
            if idx < len(widths):
                widths[idx] = max(widths[idx], len(cell))

    def render(cells: Sequence[str]) -> str:
        out = []
        for idx, cell in enumerate(cells):
            out.append(cell.rjust(widths[idx]) if idx in right else cell.ljust(widths[idx]))
        return "  ".join(out).rstrip()

    lines = [render(list(headers))]
    lines.extend(render(row) for row in str_rows)
    return "\n".join(lines)


def pct(value: Optional[float]) -> str:
    return "?" if value is None else "%d%%" % round(value * 100)


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def truncate(text: str, max_chars: int) -> str:
    if max_chars and len(text) > max_chars:
        return text[:max_chars] + "\n… [truncated %d chars; narrow the query or raise output.max_chars]" % (
            len(text) - max_chars
        )
    return text
