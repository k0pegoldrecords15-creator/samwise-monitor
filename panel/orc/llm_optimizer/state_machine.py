"""state_machine.py -- finite-state machine + cross-process lock for optimizer cycles.

States:  IDLE -> BUILDING -> VALIDATING -> APPLYING? -> COMPLETE / FAILED
Persist: orc/optimizer_state.json   (atomic write; json)
Lock:    <state_file>.lock           (atomic O_CREAT|O_EXCL, deleted on exit)

Allowed transitions are explicit; any unlisted transition raises
StateLockError so the orchestrator catches it.
"""

from __future__ import annotations

import os
import json
import time
import contextlib
import logging
from enum import Enum

LOG = logging.getLogger("llm_optimizer.state_machine")


class State(str, Enum):
    IDLE         = "IDLE"
    BUILDING     = "BUILDING"
    QUERYING_LLM = "QUERYING_LLM"
    VALIDATING   = "VALIDATING"
    APPLYING     = "APPLYING"
    COMPLETE     = "COMPLETE"
    FAILED       = "FAILED"


ALLOWED: dict[State, set[State]] = {
    State.IDLE:           {State.BUILDING},
    State.BUILDING:       {State.QUERYING_LLM, State.FAILED, State.COMPLETE},
    State.QUERYING_LLM:   {State.VALIDATING,   State.COMPLETE, State.FAILED, State.IDLE},
    State.VALIDATING:     {State.APPLYING,     State.COMPLETE, State.FAILED, State.IDLE},
    State.APPLYING:       {State.COMPLETE,     State.FAILED},
    State.COMPLETE:       {State.IDLE},                                          # finished -> next cycle
    State.FAILED:         {State.IDLE, State.BUILDING},                           # crash / mid-state recovery
}


class StateLockError(RuntimeError):
    pass


def _iso_now() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat()


class StateMachine:
    """Loads/persists state. Raises StateLockError on illegal transitions."""

    def __init__(self, state_file: str, lock_file: str | None = None):
        self.state_file = state_file
        self.lock_file = lock_file or state_file + ".lock"

    # ── read ──
    def get_state(self) -> State:
        try:
            with open(self.state_file, "r") as f:
                raw = json.load(f)
        except FileNotFoundError:
            return State.IDLE
        except Exception as e:
            LOG.warning("state read failed (%s); defaulting to IDLE", e)
            return State.IDLE
        return State(raw.get("state", "IDLE"))

    def get_full(self) -> dict:
        try:
            with open(self.state_file, "r") as f:
                return json.load(f)
        except Exception:
            return {"state": State.IDLE.value, "reason": "", "ts": 0.0, "human_ts": ""}

    # ── write ──
    def set_state(self, state: State, reason: str = "") -> None:
        os.makedirs(os.path.dirname(self.state_file) or ".", exist_ok=True)
        payload = {
            "state": state.value,
            "reason": reason,
            "ts": time.time(),
            "human_ts": _iso_now(),
        }
        tmp = self.state_file + ".tmp"
        with open(tmp, "w") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp, self.state_file)   # atomic on POSIX and Windows
        LOG.info("STATE -> %s (%s)", state.value, reason or "—")

    def transition(self, new_state: State, reason: str = "") -> None:
        cur = self.get_state()
        if new_state not in ALLOWED.get(cur, set()):
            raise StateLockError(
                f"illegal transition {cur.value} -> {new_state.value} "
                f"(allowed from {cur.value}: {sorted(s.value for s in ALLOWED.get(cur, set()))})"
            )
        self.set_state(new_state, reason)

    # ── lock ──
    @contextlib.contextmanager
    def run_with_lock(self, timeout_s: float = 0.0):
        """Acquire an exclusive cross-process lock.

        Uses O_CREAT|O_EXCL semantics so the OS guarantees atomicity.
        Before failing, it checks whether the recorded PID is still alive; if
        not, the lock file is treated as stale and reused (this recovers from
        process kills that left a dangling lock file). Raises StateLockError
        if another live cycle is holding the lock.
        """
        if os.path.exists(self.lock_file):
            try:
                with open(self.lock_file) as f:
                    other_pid = int((f.read() or "0").strip() or "0")
            except Exception:
                other_pid = 0
            if other_pid and other_pid != os.getpid() and not _pid_alive(other_pid):
                try:
                    os.unlink(self.lock_file)
                    LOG.warning("removed stale lock %s (pid %d alive=no)",
                                self.lock_file, other_pid)
                except FileNotFoundError:
                    pass
            else:
                raise StateLockError(
                    f"another optimizer cycle holds {self.lock_file}"
                    f" (pid {other_pid})"
                )

        try:
            fd = os.open(self.lock_file, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode("utf-8"))
        except FileExistsError as e:
            raise StateLockError(
                f"another optimizer cycle holds {self.lock_file}"
            ) from e
        except OSError as e:
            raise StateLockError(f"could not create {self.lock_file}: {e}") from e

        try:
            yield self
        finally:
            try:
                os.close(fd)
            except Exception:
                pass
            try:
                os.unlink(self.lock_file)
            except FileNotFoundError:
                pass


def get_state_machine(state_file: str) -> StateMachine:
    return StateMachine(state_file)


def _pid_alive(pid: int) -> bool:
    """Cross-platform liveness probe; returns False if PID is gone."""
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        # We were denied permission to signal the PID but it exists.
        return True
    except OSError:
        return False
