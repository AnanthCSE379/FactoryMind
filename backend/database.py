"""
SQLite Persistence Layer for FactoryMind.

Stores saved simulation snapshots and their step-by-step decision logs so users
can save, load, resume, inspect, and delete factory scheduling runs across
server restarts.
"""

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


DEFAULT_DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "factorymind.db")


def get_db_path() -> str:
    return os.environ.get("FACTORYMIND_DB_PATH", DEFAULT_DB_PATH)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def get_connection():
    conn = sqlite3.connect(get_db_path())
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    """Create database tables if they do not already exist."""
    with get_connection() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS simulations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                steps_done INTEGER NOT NULL DEFAULT 0,
                total_steps INTEGER NOT NULL DEFAULT 4000,
                cumulative_reward REAL NOT NULL DEFAULT 0.0,
                hitl_overrides INTEGER NOT NULL DEFAULT 0,
                snapshot_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS step_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                simulation_id INTEGER NOT NULL,
                step INTEGER NOT NULL,
                action INTEGER NOT NULL,
                label TEXT NOT NULL,
                source TEXT NOT NULL,
                reward REAL NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (simulation_id) REFERENCES simulations(id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_step_logs_sim_id
                ON step_logs(simulation_id, step DESC);
            """
        )


def _row_to_summary(row: sqlite3.Row) -> Dict[str, Any]:
    return {
        "id": row["id"],
        "name": row["name"],
        "steps_done": row["steps_done"],
        "total_steps": row["total_steps"],
        "cumulative_reward": round(float(row["cumulative_reward"]), 4),
        "hitl_overrides": row["hitl_overrides"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def list_simulations() -> List[Dict[str, Any]]:
    """Return metadata for all saved simulations, newest updated first."""
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT id, name, steps_done, total_steps, cumulative_reward,
                   hitl_overrides, created_at, updated_at
            FROM simulations
            ORDER BY updated_at DESC, id DESC
            """
        ).fetchall()
        return [_row_to_summary(r) for r in rows]


def get_simulation(sim_id: int) -> Optional[Dict[str, Any]]:
    """Return a single simulation including its deserialized snapshot."""
    with get_connection() as conn:
        row = conn.execute(
            """
            SELECT id, name, steps_done, total_steps, cumulative_reward,
                   hitl_overrides, snapshot_json, created_at, updated_at
            FROM simulations
            WHERE id = ?
            """,
            (sim_id,),
        ).fetchone()
        if row is None:
            return None
        result = _row_to_summary(row)
        result["snapshot"] = json.loads(row["snapshot_json"])
        return result


def create_simulation(
    name: str,
    steps_done: int,
    total_steps: int,
    cumulative_reward: float,
    hitl_overrides: int,
    snapshot: Dict[str, Any],
    step_logs: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Insert a new saved simulation and any buffered step logs."""
    now = _utc_now_iso()
    snapshot_json = json.dumps(snapshot)

    with get_connection() as conn:
        cursor = conn.execute(
            """
            INSERT INTO simulations (
                name, steps_done, total_steps, cumulative_reward,
                hitl_overrides, snapshot_json, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                name,
                int(steps_done),
                int(total_steps),
                float(cumulative_reward),
                int(hitl_overrides),
                snapshot_json,
                now,
                now,
            ),
        )
        sim_id = cursor.lastrowid

        if step_logs:
            conn.executemany(
                """
                INSERT INTO step_logs (
                    simulation_id, step, action, label, source, reward, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        sim_id,
                        int(log["step"]),
                        int(log["action"]),
                        str(log["label"]),
                        str(log["source"]),
                        float(log["reward"]),
                        log.get("created_at") or now,
                    )
                    for log in step_logs
                ],
            )

        row = conn.execute(
            """
            SELECT id, name, steps_done, total_steps, cumulative_reward,
                   hitl_overrides, created_at, updated_at
            FROM simulations
            WHERE id = ?
            """,
            (sim_id,),
        ).fetchone()
        return _row_to_summary(row)


def update_simulation(
    sim_id: int,
    steps_done: int,
    total_steps: int,
    cumulative_reward: float,
    hitl_overrides: int,
    snapshot: Dict[str, Any],
    name: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Update an existing simulation snapshot and stats."""
    now = _utc_now_iso()
    snapshot_json = json.dumps(snapshot)

    with get_connection() as conn:
        if name is not None:
            cursor = conn.execute(
                """
                UPDATE simulations
                SET name = ?, steps_done = ?, total_steps = ?,
                    cumulative_reward = ?, hitl_overrides = ?,
                    snapshot_json = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    name,
                    int(steps_done),
                    int(total_steps),
                    float(cumulative_reward),
                    int(hitl_overrides),
                    snapshot_json,
                    now,
                    sim_id,
                ),
            )
        else:
            cursor = conn.execute(
                """
                UPDATE simulations
                SET steps_done = ?, total_steps = ?,
                    cumulative_reward = ?, hitl_overrides = ?,
                    snapshot_json = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    int(steps_done),
                    int(total_steps),
                    float(cumulative_reward),
                    int(hitl_overrides),
                    snapshot_json,
                    now,
                    sim_id,
                ),
            )

        if cursor.rowcount == 0:
            return None

        row = conn.execute(
            """
            SELECT id, name, steps_done, total_steps, cumulative_reward,
                   hitl_overrides, created_at, updated_at
            FROM simulations
            WHERE id = ?
            """,
            (sim_id,),
        ).fetchone()
        return _row_to_summary(row)


def append_step_log(
    sim_id: int,
    step: int,
    action: int,
    label: str,
    source: str,
    reward: float,
) -> Dict[str, Any]:
    """Append a single step decision log to an existing simulation."""
    now = _utc_now_iso()
    with get_connection() as conn:
        cursor = conn.execute(
            """
            INSERT INTO step_logs (
                simulation_id, step, action, label, source, reward, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (sim_id, int(step), int(action), str(label), str(source), float(reward), now),
        )
        return {
            "id": cursor.lastrowid,
            "simulation_id": sim_id,
            "step": int(step),
            "action": int(action),
            "label": str(label),
            "source": str(source),
            "reward": round(float(reward), 4),
            "created_at": now,
        }


def get_step_logs(sim_id: int, limit: int = 200) -> List[Dict[str, Any]]:
    """Fetch step decision logs for a simulation, newest step first."""
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT id, simulation_id, step, action, label, source, reward, created_at
            FROM step_logs
            WHERE simulation_id = ?
            ORDER BY step DESC, id DESC
            LIMIT ?
            """,
            (sim_id, limit),
        ).fetchall()
        return [
            {
                "id": r["id"],
                "simulation_id": r["simulation_id"],
                "step": r["step"],
                "action": r["action"],
                "label": r["label"],
                "source": r["source"],
                "reward": round(float(r["reward"]), 4),
                "created_at": r["created_at"],
            }
            for r in rows
        ]


def delete_simulation(sim_id: int) -> bool:
    """Delete a saved simulation and its cascaded step logs."""
    with get_connection() as conn:
        cursor = conn.execute("DELETE FROM simulations WHERE id = ?", (sim_id,))
        return cursor.rowcount > 0
