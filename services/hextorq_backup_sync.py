"""
HexTorq Cloud Console Automated Backup ZIP Fetcher & Daily Scheduler.

Connects to HexTorq Cloud Console API, optionally triggers a fresh daily
database backup, downloads the ZIP archive, extracts unique SQL dumps,
and mirrors schemas + rows idempotently into PostgreSQL (campus_ai_db).
"""
import asyncio
import logging
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
from dotenv import load_dotenv

from services.backup_sql_mirror import (
    get_mirrored_tables_overview,
    ingest_backup_zip,
    is_backup_id_already_synced,
)

logger = logging.getLogger("hextorq_backup_sync")

_SYNC_LOCK = asyncio.Lock()


class HexTorqBackupSyncService:
    """Client & orchestrator for daily HexTorq Cloud Console backup ingestion."""

    def __init__(self):
        self._load_env()
        self.base_dir = Path(__file__).resolve().parent.parent
        self.backup_dir = self.base_dir / "uploads" / "hextorq_backups"
        self.backup_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _load_env() -> None:
        root = Path(__file__).resolve().parent.parent
        for p in [root / ".env", root.parent / ".env"]:
            if p.is_file():
                load_dotenv(dotenv_path=p, override=False)

    def _get_config(self) -> Dict[str, str]:
        self._load_env()
        return {
            "api_url": os.getenv("HEXTORQ_API_URL", "https://git-pipeline.metatronhost.in/cloud-console/api").rstrip("/"),
            "email": os.getenv("HEXTORQ_EMAIL", "").strip(),
            "password": os.getenv("HEXTORQ_PASSWORD", "").strip(),
        }

    def is_configured(self) -> bool:
        cfg = self._get_config()
        return bool(cfg["api_url"] and cfg["email"] and cfg["password"])

    async def _login(self, client: httpx.AsyncClient, cfg: Dict[str, str]) -> str:
        resp = await client.post(
            f"{cfg['api_url']}/auth/login",
            json={"email": cfg["email"], "password": cfg["password"]},
        )
        resp.raise_for_status()
        data = resp.json()
        token = data.get("token") or data.get("accessToken") or data.get("access_token")
        if not token:
            raise RuntimeError("HexTorq login succeeded but returned no bearer token.")
        return token

    async def _trigger_and_wait_backup(
        self,
        client: httpx.AsyncClient,
        api_url: str,
        headers: Dict[str, str],
        timeout_seconds: int = 120,
    ) -> Optional[Dict[str, Any]]:
        """Trigger a fresh backup across all enabled databases and poll until completion."""
        opt_resp = await client.get(f"{api_url}/database-backups/options", headers=headers)
        opt_resp.raise_for_status()
        opt_data = opt_resp.json()
        dbs = [
            {"accessId": d["accessId"], "databaseName": d["databaseName"]}
            for d in opt_data.get("databases", [])
            if d.get("backupEnabled")
        ]
        if not dbs:
            logger.warning("[HEXTORQ] No backupEnabled databases found in options.")
            return None

        logger.info(f"[HEXTORQ] Triggering fresh backup across {len(dbs)} database(s)...")
        create_resp = await client.post(
            f"{api_url}/database-backups",
            headers=headers,
            json={"databases": dbs},
        )
        create_resp.raise_for_status()
        created = create_resp.json().get("backup")
        if not created or not created.get("id"):
            return None

        target_id = created["id"]
        elapsed = 0
        while elapsed < timeout_seconds:
            await asyncio.sleep(3)
            elapsed += 3
            list_resp = await client.get(f"{api_url}/database-backups", headers=headers)
            list_resp.raise_for_status()
            backups = list_resp.json().get("backups", [])
            match = next((b for b in backups if b.get("id") == target_id), None)
            if match:
                st = str(match.get("status", "")).upper()
                if st == "SUCCESS" and match.get("archiveSizeBytes"):
                    logger.info(f"[HEXTORQ] Fresh backup '{match.get('archiveName')}' completed successfully.")
                    return match
                if st in ("FAILED", "ERROR", "CANCELLED"):
                    raise RuntimeError(f"Fresh HexTorq backup '{target_id}' failed with status '{st}'.")

        raise TimeoutError(f"Timed out waiting for HexTorq backup '{target_id}' after {timeout_seconds}s.")

    def _prune_old_zips(self, keep_latest: int = 3) -> None:
        zips = sorted(self.backup_dir.glob("*.zip"), key=lambda p: p.stat().st_mtime, reverse=True)
        for old_zip in zips[keep_latest:]:
            try:
                old_zip.unlink(missing_ok=True)
            except Exception:
                pass

    async def sync_latest_backup(
        self,
        trigger_fresh: bool = False,
        force: bool = False,
    ) -> Dict[str, Any]:
        """
        Fetch the latest (or freshly triggered) backup ZIP from HexTorq Cloud Console
        and mirror/upsert all SQL tables and rows into PostgreSQL with zero duplicates.
        """
        if not self.is_configured():
            return {
                "status": "skipped_unconfigured",
                "message": "HEXTORQ_EMAIL / HEXTORQ_PASSWORD not configured in .env.",
            }

        async with _SYNC_LOCK:
            cfg = self._get_config()
            async with httpx.AsyncClient(timeout=90.0, follow_redirects=True) as client:
                token = await self._login(client, cfg)
                headers = {"Authorization": f"Bearer {token}"}

                list_resp = await client.get(f"{cfg['api_url']}/database-backups", headers=headers)
                list_resp.raise_for_status()
                backups = list_resp.json().get("backups", [])

                target_backup: Optional[Dict[str, Any]] = None
                if trigger_fresh:
                    # Trigger fresh if no SUCCESS backup exists from today (UTC) or explicitly forced
                    today_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d")
                    todays_ok = next(
                        (
                            b for b in backups
                            if b.get("status") == "SUCCESS"
                            and b.get("archiveSizeBytes")
                            and str(b.get("createdAt", "")).startswith(today_utc)
                        ),
                        None,
                    )
                    if force or not todays_ok:
                        target_backup = await self._trigger_and_wait_backup(client, cfg["api_url"], headers)
                    else:
                        target_backup = todays_ok

                if not target_backup:
                    target_backup = next(
                        (b for b in backups if b.get("status") == "SUCCESS" and b.get("archiveSizeBytes")),
                        None,
                    )

                if not target_backup:
                    return {
                        "status": "no_backup_available",
                        "message": "No completed SUCCESS backup archive available on HexTorq.",
                    }

                backup_id = target_backup["id"]
                archive_name = target_backup.get("archiveName") or f"hextorq-backup-{backup_id}.zip"

                if not force and is_backup_id_already_synced(backup_id):
                    overview = get_mirrored_tables_overview()
                    logger.info(f"[HEXTORQ] Backup '{archive_name}' ({backup_id}) is already synced.")
                    return {
                        "status": "up_to_date",
                        "message": f"Latest backup '{archive_name}' is already synced in PostgreSQL.",
                        "backup_id": backup_id,
                        "archive_name": archive_name,
                        "rows_inserted": 0,
                        "rows_updated": 0,
                        "rows_skipped": 0,
                        "overview": overview,
                    }

                logger.info(f"[HEXTORQ] Downloading backup archive '{archive_name}' ({backup_id})...")
                dl_resp = await client.get(
                    f"{cfg['api_url']}/database-backups/{backup_id}/download",
                    headers=headers,
                    timeout=180.0,
                )
                dl_resp.raise_for_status()

                zip_path = self.backup_dir / archive_name
                zip_path.write_bytes(dl_resp.content)

            # Extract, deduplicate, and mirror into PostgreSQL
            ingest_result = await asyncio.to_thread(
                ingest_backup_zip,
                str(zip_path),
                backup_id,
                archive_name,
                force,
            )
            self._prune_old_zips(keep_latest=3)

            # Refresh AI Engine context immediately
            try:
                from services.ai_engine import ai_engine
                ai_engine.refresh_context()
            except Exception as exc:
                logger.warning(f"Failed to refresh AI engine context: {exc}")

            overview = get_mirrored_tables_overview()
            return {
                **ingest_result,
                "overview": overview,
            }


async def run_daily_hextorq_scheduler() -> None:
    """
    Background loop inside FastAPI lifespan that automatically fetches and ingests
    the HexTorq Cloud Console backup ZIP every day at the configured UTC/local hour.
    """
    svc = hextorq_backup_sync

    # Optional initial startup check (non-blocking 3s grace delay)
    if os.getenv("HEXTORQ_AUTO_SYNC_ON_STARTUP", "true").lower() in ("1", "true", "yes"):
        await asyncio.sleep(3)
        try:
            logger.info("[HEXTORQ SCHEDULER] Running initial startup backup check...")
            res = await svc.sync_latest_backup(trigger_fresh=False, force=False)
            logger.info(f"[HEXTORQ SCHEDULER] Startup sync status: {res.get('status')} | {res.get('archive_name', '')}")
        except Exception as exc:
            logger.error(f"[HEXTORQ SCHEDULER] Startup sync error: {exc}", exc_info=True)

        try:
            from services.food_tracker_sync import food_tracker_sync
            if food_tracker_sync.is_configured():
                ft_res = await food_tracker_sync.sync_all()
                logger.info(f"[HEXTORQ SCHEDULER] Startup Food Tracker sync: {ft_res.get('status')} ({ft_res.get('total_synced', 0)} rows)")
        except Exception as ft_exc:
            logger.error(f"[HEXTORQ SCHEDULER] Startup Food Tracker sync error: {ft_exc}", exc_info=True)

    # Daily loop
    while True:
        try:
            target_hour = int(os.getenv("HEXTORQ_DAILY_SYNC_HOUR", "5"))
            target_minute = int(os.getenv("HEXTORQ_DAILY_SYNC_MINUTE", "0"))
            now = datetime.now()
            next_run = now.replace(hour=target_hour, minute=target_minute, second=0, microsecond=0)
            if next_run <= now:
                next_run += timedelta(days=1)

            wait_seconds = max(60.0, (next_run - now).total_seconds())
            logger.info(f"[HEXTORQ SCHEDULER] Next automated daily backup sync scheduled at {next_run.isoformat()} ({wait_seconds:.0f}s).")
            await asyncio.sleep(wait_seconds)

            logger.info("[HEXTORQ SCHEDULER] Executing daily automated HexTorq backup sync...")
            res = await svc.sync_latest_backup(trigger_fresh=True, force=False)
            logger.info(f"[HEXTORQ SCHEDULER] Daily sync completed: {res.get('status')} (+{res.get('rows_inserted', 0)} inserted, ~{res.get('rows_updated', 0)} updated).")

            try:
                from services.food_tracker_sync import food_tracker_sync
                if food_tracker_sync.is_configured():
                    ft_res = await food_tracker_sync.sync_all()
                    logger.info(f"[HEXTORQ SCHEDULER] Daily Food Tracker sync completed: {ft_res.get('status')} ({ft_res.get('total_synced', 0)} rows).")
            except Exception as ft_exc:
                logger.error(f"[HEXTORQ SCHEDULER] Daily Food Tracker sync failed: {ft_exc}", exc_info=True)
        except asyncio.CancelledError:
            logger.info("[HEXTORQ SCHEDULER] Daily backup scheduler stopped cleanly.")
            break
        except Exception as exc:
            logger.error(f"[HEXTORQ SCHEDULER] Daily backup sync failed: {exc}", exc_info=True)
            await asyncio.sleep(3600)


hextorq_backup_sync = HexTorqBackupSyncService()
