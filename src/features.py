"""Feature extraction from Cowrie honeypot JSON/JSONL logs."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

FEATURE_COLUMNS: tuple[str, ...] = (
    "total_events",
    "session_count",
    "login_attempts",
    "failed_logins",
    "success_logins",
    "login_success_rate",
    "unique_usernames",
    "unique_passwords",
    "command_count",
    "unique_commands",
    "avg_cmds_per_session",
    "download_count",
    "avg_session_duration",
    "recon_cmd_ratio",
    "malware_cmd_ratio",
    "persistence_cmd_ratio",
)

_RECON_RE = re.compile(
    r"\b(uname|whoami|id|lscpu|free|df|ps|uptime|w|ifconfig|ip\s+addr|netstat)\b|/proc/cpuinfo",
    re.IGNORECASE,
)
_MALWARE_RE = re.compile(
    r"\b(wget|curl|tftp|chmod\s+\+x|busybox|rm\s+-rf|nohup|sh|bash|python|perl)\b|\./",
    re.IGNORECASE,
)
_PERSIST_RE = re.compile(
    r"(authorized_keys|crontab|\bpasswd\b|\buseradd\b|\biptables\b|\bsystemctl\b|/etc/passwd|/etc/shadow)",
    re.IGNORECASE,
)


def load_cowrie_events(path: Path | str) -> list[dict[str, Any]]:
    """Load Cowrie events from a JSON Lines file or a JSON array file."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Input log file not found: {file_path}")

    raw_text = file_path.read_text(encoding="utf-8").strip()
    if not raw_text:
        raise ValueError(f"Input log file is empty: {file_path}")

    if raw_text.startswith("["):
        parsed = json.loads(raw_text)
        if not isinstance(parsed, list):
            raise ValueError(f"Expected JSON array in {file_path}")
        events = [item for item in parsed if isinstance(item, dict)]
    else:
        events = []
        for line_no, line in enumerate(raw_text.splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            item = json.loads(stripped)
            if not isinstance(item, dict):
                raise ValueError(f"Line {line_no} in {file_path} is not a JSON object")
            events.append(item)

    if not events:
        raise ValueError(f"No valid Cowrie events found in {file_path}")
    return events


def _compute_session_durations(df: pd.DataFrame) -> pd.Series:
    """Return per-session duration in seconds using closed-event duration or timestamp span."""
    closed = df[df["eventid"] == "cowrie.session.closed"].copy()
    durations: dict[str, float] = {}

    if not closed.empty and "duration" in closed.columns:
        valid_closed = closed.dropna(subset=["session", "duration"])
        for sid, val in zip(valid_closed["session"], valid_closed["duration"]):
            try:
                durations[str(sid)] = max(0.0, float(val))
            except (TypeError, ValueError):
                continue

    missing_sessions = set(df["session"].dropna().astype(str)) - set(durations.keys())
    if missing_sessions and "timestamp_dt" in df.columns:
        subset = df[df["session"].astype(str).isin(missing_sessions)]
        grouped = subset.groupby("session")["timestamp_dt"].agg(["min", "max"])
        for sid, row in grouped.iterrows():
            if pd.notna(row["min"]) and pd.notna(row["max"]):
                durations[str(sid)] = max(0.0, float((row["max"] - row["min"]).total_seconds()))

    return pd.Series(durations, dtype=float)


def extract_actor_features(events: Sequence[dict[str, Any]]) -> pd.DataFrame:
    """Aggregate behavioral features per source IP (`src_ip`) from Cowrie events."""
    df = pd.DataFrame(events)
    if df.empty or "src_ip" not in df.columns or "eventid" not in df.columns:
        raise ValueError("Events must contain at least 'src_ip' and 'eventid' fields")

    df = df.dropna(subset=["src_ip"]).copy()
    df["src_ip"] = df["src_ip"].astype(str)
    if "session" not in df.columns:
        df["session"] = "unknown"
    df["session"] = df["session"].fillna("unknown").astype(str)

    if "timestamp" in df.columns:
        df["timestamp_dt"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)

    session_durations = _compute_session_durations(df)
    ip_sessions = df.groupby("src_ip")["session"].unique()

    rows: list[dict[str, Any]] = []
    for src_ip, group in df.groupby("src_ip", sort=True):
        event_ids = group["eventid"].astype(str)
        failed_logins = int((event_ids == "cowrie.login.failed").sum())
        success_logins = int((event_ids == "cowrie.login.success").sum())
        login_attempts = failed_logins + success_logins
        login_success_rate = float(success_logins / login_attempts) if login_attempts > 0 else 0.0

        login_rows = group[event_ids.isin(("cowrie.login.failed", "cowrie.login.success"))]
        unique_usernames = (
            int(login_rows["username"].dropna().astype(str).nunique())
            if "username" in login_rows.columns
            else 0
        )
        unique_passwords = (
            int(login_rows["password"].dropna().astype(str).nunique())
            if "password" in login_rows.columns
            else 0
        )

        cmd_rows = group[event_ids == "cowrie.command.input"]
        cmds = (
            cmd_rows["input"].dropna().astype(str).tolist()
            if "input" in cmd_rows.columns
            else []
        )
        command_count = len(cmds)
        unique_commands = len(set(cmds))

        session_count = max(1, int(group["session"].nunique()))
        avg_cmds_per_session = float(command_count / session_count)
        download_count = int((event_ids == "cowrie.session.file_download").sum())

        sess_list = [str(s) for s in ip_sessions[src_ip] if str(s) in session_durations.index]
        avg_duration = float(session_durations.loc[sess_list].mean()) if sess_list else 0.0

        if command_count > 0:
            recon_hits = sum(1 for c in cmds if _RECON_RE.search(c))
            malware_hits = sum(1 for c in cmds if _MALWARE_RE.search(c))
            persist_hits = sum(1 for c in cmds if _PERSIST_RE.search(c))
            recon_ratio = recon_hits / command_count
            malware_ratio = malware_hits / command_count
            persist_ratio = persist_hits / command_count
        else:
            recon_ratio = 0.0
            malware_ratio = 0.0
            persist_ratio = 0.0

        rows.append(
            {
                "src_ip": src_ip,
                "total_events": int(len(group)),
                "session_count": int(group["session"].nunique()),
                "login_attempts": login_attempts,
                "failed_logins": failed_logins,
                "success_logins": success_logins,
                "login_success_rate": round(login_success_rate, 4),
                "unique_usernames": unique_usernames,
                "unique_passwords": unique_passwords,
                "command_count": command_count,
                "unique_commands": unique_commands,
                "avg_cmds_per_session": round(avg_cmds_per_session, 4),
                "download_count": download_count,
                "avg_session_duration": round(avg_duration, 4),
                "recon_cmd_ratio": round(recon_ratio, 4),
                "malware_cmd_ratio": round(malware_ratio, 4),
                "persistence_cmd_ratio": round(persist_ratio, 4),
            }
        )

    return pd.DataFrame(rows)


def scale_features(
    df: pd.DataFrame,
    feature_cols: Sequence[str] = FEATURE_COLUMNS,
) -> tuple[np.ndarray, StandardScaler]:
    """Standardize numeric actor features to zero mean and unit variance."""
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[list(feature_cols)].to_numpy(dtype=float))
    return X_scaled, scaler
