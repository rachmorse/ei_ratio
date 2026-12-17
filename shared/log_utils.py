"""Logging setup and run log files shared by the pipeline scripts.

Each script calls setup_logging once at the start of main(). Every file gets its own logger with
logging.getLogger(__name__).
"""

import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, TextIO

from config import LOG_ROOT

LOG_FORMAT = "%(asctime)s - %(levelname)s - %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


class _Tee:
    """Write to a terminal stream and a log file at the same time."""

    def __init__(self, stream: TextIO, log_file: TextIO) -> None:
        self.stream = stream
        self.log_file = log_file

    def write(self, text: str) -> int:
        self.stream.write(text)
        self.log_file.write(text)
        self.log_file.flush()
        return len(text)

    def flush(self) -> None:
        self.stream.flush()
        self.log_file.flush()

    def __getattr__(self, name: str) -> Any:
        # Anything else (e.g., isatty, encoding) comes from the terminal stream
        return getattr(self.stream, name)


def run_log_path(script: str, name: str, atlas: str | None, test_subject: str | None = None) -> Path:
    """Get a new log file for one run in LOG_ROOT / <folder with script>.

    Args:
        script: Path to the script being run (usually __file__).
        name: Start of the log file name (e.g., "extract_timeseries").
        atlas: Atlas the run uses (None if the script does not use one).
        test_subject: Subject of a test run. Added to the file name if set.

    Returns:
        Path to the log file (e.g., logs/fmri_hurst/extract_timeseries_desikan_killiany_000_S_0001_20261215_1400.out).
    """
    log_dir = LOG_ROOT / Path(script).resolve().parent.name
    log_dir.mkdir(parents=True, exist_ok=True)
    parts = [name, atlas, test_subject, datetime.now().strftime("%Y%m%d_%H%M")]
    return log_dir / ("_".join(part for part in parts if part) + ".out")


def setup_logging(log_file: Path | None = None, debug: bool = False) -> None:
    """Send log messages to the terminal and also copy all output to log_file if one is given.

    A script passes a log_file to keep a run log. The log holds the prints, log messages, and tracebacks.

    Args:
        log_file: File to also write the prints, log messages, and tracebacks to.
        debug: Show debug messages from the script being run if True.
    """
    if log_file:
        log = log_file.open("a")
        sys.stdout = _Tee(sys.stdout, log)
        sys.stderr = _Tee(sys.stderr, log)

    # stdout keeps log lines in order with print output
    logging.basicConfig(
        level=logging.INFO,
        format=LOG_FORMAT,
        datefmt=DATE_FORMAT,
        handlers=[logging.StreamHandler(sys.stdout)],
        force=True,
    )

    # Only the script being run shows debug messages. Libraries such as matplotlib stay at INFO.
    if debug:
        logging.getLogger("__main__").setLevel(logging.DEBUG)


def summary_entry(
    script: str, cohort: str, session: str | None, n_successful: int, failed: list[str]
) -> dict[str, Any]:
    """Build the success/failure counts for one cohort and session of a script.

    Args:
        script: Path to the script reporting the results (usually __file__).
        cohort: Cohort processed.
        session: Session or stage processed (None if the script uses all sessions together).
        n_successful: Number of subjects processed successfully.
        failed: IDs of subjects that failed.

    Returns:
        The counts for one line of the summary.
    """
    return {
        "script": Path(script).name,
        "cohort": cohort,
        "session": session,
        "n_successful": n_successful,
        "failed": list(failed),
    }


def summary_text(entries: list[dict[str, Any]], atlas: str | None) -> str:
    """Build the summary text from the success/failure counts.

    Args:
        entries: Counts from summary_entry, in the order to list them.
        atlas: Atlas the run used (None if the script does not use one).

    Returns:
        The summary text.
    """
    lines = ["", "=" * 60, f"PIPELINE SUMMARY ({atlas})" if atlas else "PIPELINE SUMMARY", "=" * 60]
    if not entries:
        lines.append("No results recorded (no subjects needed processing).")
        return "\n".join(lines)

    current_script = None
    total_successful = 0
    total_failed = 0
    for e in entries:
        if e["script"] != current_script:
            current_script = e["script"]
            lines.append(f"\n{current_script}")
        group = f"{e['cohort']} {e['session']}" if e["session"] else e["cohort"]
        lines.append(f"  {group}: {e['n_successful']} successful, {len(e['failed'])} failed")
        if e["failed"]:
            lines.append(f"    Failed: {', '.join(e['failed'])}")
        total_successful += e["n_successful"]
        total_failed += len(e["failed"])

    lines.append(f"\nTotal across all scripts: {total_successful} successful, {total_failed} failed")
    lines.append("=" * 60)
    return "\n".join(lines)
