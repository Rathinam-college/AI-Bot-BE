"""
Live Rathinam Food Tracker API Sync Engine.

Connects to https://www.rguedu.in/food_tracker/api to synchronize exact
itemized purchases (Purchased Report), Month-wise Summaries, Purchase Requests,
Items, and Vendors with zero duplicates on both PostgreSQL and SQLite.
"""
import asyncio
import json
import logging
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx
from dotenv import load_dotenv

from database.db import get_active_db_engine, get_connection, init_db

logger = logging.getLogger("food_tracker_sync")

_FT_SYNC_LOCK = asyncio.Lock()

MONTH_ABBR_MAP = {
    "jan": "01", "january": "01",
    "feb": "02", "february": "02",
    "mar": "03", "march": "03",
    "apr": "04", "april": "04",
    "may": "05",
    "jun": "06", "june": "06",
    "jul": "07", "july": "07",
    "aug": "08", "august": "08",
    "sep": "09", "sept": "09", "september": "09",
    "oct": "10", "october": "10",
    "nov": "11", "november": "11",
    "dec": "12", "december": "12",
}


def normalize_month_key(raw_key: str) -> str:
    """Normalize labels like 'OCT 2026', 'Oct-2026', '2026-10', '2026-10-01' -> '2026-10'."""
    s = str(raw_key or "").strip()
    m_iso = re.match(r"^(20\d{2})[-/](\d{1,2})", s)
    if m_iso:
        return f"{m_iso.group(1)}-{int(m_iso.group(2)):02d}"
    m_txt = re.search(r"([A-Za-z]{3,9})[\s\-_,]*(20\d{2})", s)
    if m_txt:
        mm = MONTH_ABBR_MAP.get(m_txt.group(1).lower())
        if mm:
            return f"{m_txt.group(2)}-{mm}"
    return s


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None or val == "":
        return default
    try:
        return float(str(val).replace(",", "").strip())
    except Exception:
        return default


class FoodTrackerSyncService:
    """Sync client for Rathinam Food Tracker REST API."""

    @staticmethod
    def _load_env() -> None:
        root = Path(__file__).resolve().parent.parent
        for p in [root / ".env", root.parent / ".env"]:
            if p.is_file():
                load_dotenv(dotenv_path=p, override=False)

    def _get_config(self) -> Dict[str, str]:
        self._load_env()
        return {
            "api_url": os.getenv("FOOD_TRACKER_API_URL", "https://www.rguedu.in/food_tracker/api").rstrip("/"),
            "username": os.getenv("FOOD_TRACKER_USERNAME", "").strip(),
            "password": os.getenv("FOOD_TRACKER_PASSWORD", "").strip(),
            "token": os.getenv("FOOD_TRACKER_TOKEN", "").strip(),
        }

    def is_configured(self) -> bool:
        cfg = self._get_config()
        return bool(cfg["api_url"] and (cfg["token"] or (cfg["username"] and cfg["password"])))

    async def _authenticate(self, client: httpx.AsyncClient, cfg: Dict[str, str], force_login: bool = False) -> str:
        if cfg["token"] and not force_login:
            return cfg["token"]
        if not (cfg["username"] and cfg["password"]):
            raise RuntimeError("Food Tracker credentials (FOOD_TRACKER_USERNAME / FOOD_TRACKER_PASSWORD) not configured.")

        resp = await client.post(
            f"{cfg['api_url']}/auth/login/",
            json={"username": cfg["username"], "password": cfg["password"]},
        )
        resp.raise_for_status()
        data = resp.json()
        tok = data.get("token") or data.get("key") or data.get("access")
        if not tok:
            raise RuntimeError("Food Tracker login succeeded but did not return a token.")
        return tok

    async def _get_paginated(
        self,
        client: httpx.AsyncClient,
        url: str,
        headers: Dict[str, str],
        max_pages: int = 50,
    ) -> List[Dict[str, Any]]:
        """Fetch all pages from a Django REST paginated endpoint or list endpoint."""
        all_rows: List[Dict[str, Any]] = []
        next_url: Optional[str] = url
        page_idx = 0

        while next_url and page_idx < max_pages:
            page_idx += 1
            resp = await client.get(next_url, headers=headers)
            if resp.status_code == 404:
                break
            resp.raise_for_status()
            payload = resp.json()
            if isinstance(payload, list):
                all_rows.extend([r for r in payload if isinstance(r, dict)])
                break
            elif isinstance(payload, dict):
                items = payload.get("results", payload.get("data", payload.get("items", [])))
                if isinstance(items, list):
                    all_rows.extend([r for r in items if isinstance(r, dict)])
                nxt = payload.get("next")
                if nxt and isinstance(nxt, str):
                    # Ensure https if reverse-proxied behind http internally
                    if nxt.startswith("http://") and url.startswith("https://"):
                        nxt = "https://" + nxt[len("http://"):]
                    next_url = nxt
                else:
                    next_url = None
            else:
                break

        return all_rows

    def _upsert_food_data(
        self,
        procurement_rows: List[Dict[str, Any]],
        monthwise_rows: List[Dict[str, Any]],
        pr_rows: List[Dict[str, Any]],
        item_rows: List[Dict[str, Any]],
        vendor_rows: List[Dict[str, Any]],
        categories_map: Dict[str, str],
        db_path: Optional[str] = None,
    ) -> Dict[str, int]:
        """Idempotent zero-duplicate upserts for PostgreSQL and SQLite."""
        init_db(db_path)
        conn = get_connection(db_path)
        is_pg = "postgres" in type(conn).__name__.lower()
        now_ts = datetime.now(timezone.utc).isoformat()

        counts = {
            "procurement": 0,
            "monthwise": 0,
            "purchase_requests": 0,
            "items": 0,
            "vendors": 0,
        }

        try:
            with conn:
                cur = conn.cursor()

                # 1. food_procurement (Purchased Report line items)
                if procurement_rows:
                    sql_proc = """
                        INSERT INTO food_procurement (
                            id, purchase_date, vendor_name, invoice_number, item_name,
                            quantity, unit, unit_price, tax_rate, total_price, purchase_type, raw_json
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT (id) DO UPDATE SET
                            purchase_date = EXCLUDED.purchase_date,
                            vendor_name = EXCLUDED.vendor_name,
                            invoice_number = EXCLUDED.invoice_number,
                            item_name = EXCLUDED.item_name,
                            quantity = EXCLUDED.quantity,
                            unit = EXCLUDED.unit,
                            unit_price = EXCLUDED.unit_price,
                            tax_rate = EXCLUDED.tax_rate,
                            total_price = EXCLUDED.total_price,
                            purchase_type = EXCLUDED.purchase_type,
                            raw_json = EXCLUDED.raw_json;
                    """
                    params_proc = []
                    for r in procurement_rows:
                        rid = f"FT-PROC-{r.get('id') or r.get('invoice_number') or ''}-{r.get('item_name') or r.get('item') or ''}"[:120]
                        if rid == "FT-PROC--":
                            continue
                        pdate = str(r.get("purchase_date") or r.get("date") or r.get("received_date") or r.get("created_at") or "")[:10]
                        vname = str(r.get("vendor_name") or (r.get("vendor", {}).get("name") if isinstance(r.get("vendor"), dict) else r.get("vendor")) or "Unknown Vendor")
                        iname = str(r.get("item_name") or (r.get("item", {}).get("name") if isinstance(r.get("item"), dict) else r.get("item")) or "Item")
                        unit = str(r.get("unit") or (r.get("item", {}).get("unit") if isinstance(r.get("item"), dict) else "") or "Units")
                        qty = _safe_float(r.get("quantity") or r.get("qty"))
                        up = _safe_float(r.get("unit_price") or r.get("price") or r.get("rate"))
                        tax = _safe_float(r.get("tax_rate") or r.get("tax"))
                        tot = _safe_float(r.get("total_price") or r.get("total_amount") or r.get("amount") or (qty * up))
                        inv = str(r.get("invoice_number") or r.get("bill_number") or r.get("pr_reference") or "")
                        ptype = str(r.get("purchase_type") or r.get("type") or "Regular")
                        params_proc.append((rid, pdate, vname, inv, iname, qty, unit, up, tax, tot, ptype, json.dumps(r, default=str)))
                    if params_proc:
                        cur.executemany(sql_proc, params_proc)
                        counts["procurement"] = len(params_proc)

                # 2. food_monthwise_summary (Month-wise Summary per item & month)
                if monthwise_rows:
                    sql_mws = """
                        INSERT INTO food_monthwise_summary (
                            id, item_id, item_name, category_name, unit, month_key, qty, amount, avg_rate, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT (id) DO UPDATE SET
                            item_id = EXCLUDED.item_id,
                            item_name = EXCLUDED.item_name,
                            category_name = EXCLUDED.category_name,
                            unit = EXCLUDED.unit,
                            month_key = EXCLUDED.month_key,
                            qty = EXCLUDED.qty,
                            amount = EXCLUDED.amount,
                            avg_rate = EXCLUDED.avg_rate,
                            updated_at = EXCLUDED.updated_at;
                    """
                    params_mws = []
                    for mrow in monthwise_rows:
                        iid = str(mrow.get("item_id") or mrow.get("id") or "")
                        iname = str(mrow.get("item_name") or mrow.get("name") or iid)
                        cat = str(mrow.get("category_name") or mrow.get("category") or categories_map.get(str(mrow.get("category_id") or ""), ""))
                        unit = str(mrow.get("unit") or "Units")
                        mdata = mrow.get("monthly_data") or {}
                        if isinstance(mdata, dict):
                            for raw_mo, vals in mdata.items():
                                if not isinstance(vals, dict):
                                    continue
                                mo_key = normalize_month_key(raw_mo)
                                qty = _safe_float(vals.get("qty") or vals.get("quantity"))
                                amt = _safe_float(vals.get("amount") or vals.get("total"))
                                avg_r = (amt / qty) if qty > 0 else 0.0
                                pk_id = f"MWS-{iid or iname}-{mo_key}"[:120]
                                params_mws.append((pk_id, iid, iname, cat, unit, mo_key, qty, amt, round(avg_r, 2), now_ts))
                    if params_mws:
                        cur.executemany(sql_mws, params_mws)
                        counts["monthwise"] = len(params_mws)

                # 3. food_purchase_requests
                if pr_rows:
                    sql_pr = """
                        INSERT INTO food_purchase_requests (
                            id, pr_reference, order_date, delivery_date, vendor_id, total_amount, status, raw_json
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT (id) DO UPDATE SET
                            pr_reference = EXCLUDED.pr_reference,
                            order_date = EXCLUDED.order_date,
                            delivery_date = EXCLUDED.delivery_date,
                            vendor_id = EXCLUDED.vendor_id,
                            total_amount = EXCLUDED.total_amount,
                            status = EXCLUDED.status,
                            raw_json = EXCLUDED.raw_json;
                    """
                    params_pr = []
                    for pr in pr_rows:
                        pr_ref = str(pr.get("pr_reference") or pr.get("id") or "")
                        rid = f"PR-{pr_ref}" if not pr_ref.startswith("PR-PR-") else pr_ref
                        vid = str(pr.get("vendor_id") or (pr.get("vendor", {}).get("id") if isinstance(pr.get("vendor"), dict) else pr.get("vendor")) or "")
                        amt = _safe_float(pr.get("total_amount"))
                        params_pr.append((
                            rid[:120],
                            pr_ref[:120],
                            str(pr.get("order_date") or "")[:64],
                            str(pr.get("delivery_date") or "")[:64],
                            vid[:120],
                            amt,
                            str(pr.get("status") or "SUBMITTED")[:64],
                            json.dumps(pr, default=str),
                        ))
                    if params_pr:
                        cur.executemany(sql_pr, params_pr)
                        counts["purchase_requests"] = len(params_pr)

                # 4. food_items
                if item_rows:
                    sql_it = """
                        INSERT INTO food_items (id, name, unit, min_stock_level, status, raw_json)
                        VALUES (?, ?, ?, ?, ?, ?)
                        ON CONFLICT (id) DO UPDATE SET
                            name = EXCLUDED.name,
                            unit = EXCLUDED.unit,
                            min_stock_level = EXCLUDED.min_stock_level,
                            status = EXCLUDED.status,
                            raw_json = EXCLUDED.raw_json;
                    """
                    params_it = []
                    for it in item_rows:
                        rid = f"FOOD-ITEM-{it.get('id')}"
                        params_it.append((
                            rid[:120],
                            str(it.get("name") or rid)[:250],
                            str(it.get("unit") or "Units")[:32],
                            _safe_float(it.get("min_stock_level")),
                            "Active" if it.get("is_active", True) else "Inactive",
                            json.dumps(it, default=str),
                        ))
                    if params_it:
                        cur.executemany(sql_it, params_it)
                        counts["items"] = len(params_it)

                # 5. food_vendors
                if vendor_rows:
                    sql_vnd = """
                        INSERT INTO food_vendors (id, name, contact_person, phone, address, raw_json)
                        VALUES (?, ?, ?, ?, ?, ?)
                        ON CONFLICT (id) DO UPDATE SET
                            name = EXCLUDED.name,
                            contact_person = EXCLUDED.contact_person,
                            phone = EXCLUDED.phone,
                            address = EXCLUDED.address,
                            raw_json = EXCLUDED.raw_json;
                    """
                    params_vnd = []
                    for v in vendor_rows:
                        rid = f"FOOD-VND-{v.get('id')}"
                        params_vnd.append((
                            rid[:120],
                            str(v.get("name") or rid)[:250],
                            str(v.get("contact_person") or "")[:120],
                            str(v.get("phone") or "")[:64],
                            str(v.get("address") or ""),
                            json.dumps(v, default=str),
                        ))
                    if params_vnd:
                        cur.executemany(sql_vnd, params_vnd)
                        counts["vendors"] = len(params_vnd)

                total_synced = sum(counts.values())
                cur.execute(
                    """
                    INSERT INTO sync_history (synced_at, software_name, fetched_count, inserted_count, updated_count, skipped_count)
                    VALUES (?, ?, ?, ?, ?, ?);
                    """,
                    (now_ts, "FoodTracker:LiveAPI", total_synced, counts["procurement"] + counts["monthwise"], counts["purchase_requests"], 0),
                )
        finally:
            conn.close()

        return counts

    async def sync_all(self, db_path: Optional[str] = None) -> Dict[str, Any]:
        """Pull latest exact procurement, month-wise summaries, PRs, items, and vendors from Food Tracker."""
        if not self.is_configured():
            return {
                "status": "skipped_unconfigured",
                "message": "FOOD_TRACKER_USERNAME / FOOD_TRACKER_PASSWORD (or FOOD_TRACKER_TOKEN) not configured in .env.",
            }

        async with _FT_SYNC_LOCK:
            cfg = self._get_config()
            api_url = cfg["api_url"]
            async with httpx.AsyncClient(timeout=45.0, follow_redirects=True) as client:
                token = await self._authenticate(client, cfg, force_login=False)
                headers = {"Authorization": f"Token {token}"}

                # Probe token validity; auto-relogin if expired
                probe = await client.get(f"{api_url}/categories/", headers=headers)
                if probe.status_code in (401, 403) and cfg["username"] and cfg["password"]:
                    token = await self._authenticate(client, cfg, force_login=True)
                    headers = {"Authorization": f"Token {token}"}
                    probe = await client.get(f"{api_url}/categories/", headers=headers)

                categories_map: Dict[str, str] = {}
                if probe.status_code == 200:
                    cats_raw = probe.json()
                    cats_list = cats_raw.get("results", cats_raw) if isinstance(cats_raw, dict) else cats_raw
                    if isinstance(cats_list, list):
                        for c_item in cats_list:
                            if isinstance(c_item, dict) and c_item.get("id") is not None:
                                categories_map[str(c_item["id"])] = str(c_item.get("name") or "")

                # Fetch month-wise summary across last 12 months (all categories)
                monthwise_rows: List[Dict[str, Any]] = []
                mws_resp = await client.get(f"{api_url}/procurement/month_wise_summary/?months=12", headers=headers)
                if mws_resp.status_code == 200:
                    mws_json = mws_resp.json()
                    if isinstance(mws_json, list):
                        monthwise_rows = [r for r in mws_json if isinstance(r, dict)]
                    elif isinstance(mws_json, dict):
                        for key in ("summary", "items", "rows", "data", "results"):
                            if isinstance(mws_json.get(key), list):
                                monthwise_rows = [r for r in mws_json[key] if isinstance(r, dict)]
                                break

                # Fetch itemized Purchased Report, Purchase Requests, Items, Vendors
                procurement_rows, pr_rows, item_rows, vendor_rows = await asyncio.gather(
                    self._get_paginated(client, f"{api_url}/procurement/?page=1&page_size=200", headers),
                    self._get_paginated(client, f"{api_url}/purchase-requests/?page=1&page_size=200", headers),
                    self._get_paginated(client, f"{api_url}/items/?page=1&page_size=500", headers),
                    self._get_paginated(client, f"{api_url}/vendors/", headers),
                )

            counts = await asyncio.to_thread(
                self._upsert_food_data,
                procurement_rows,
                monthwise_rows,
                pr_rows,
                item_rows,
                vendor_rows,
                categories_map,
                db_path,
            )

            try:
                from services.ai_engine import ai_engine
                ai_engine.refresh_context()
            except Exception:
                pass

            logger.info(f"[FOOD TRACKER SYNC] Synced live Food Tracker data: {counts}")
            return {
                "status": "success",
                "counts": counts,
                "total_synced": sum(counts.values()),
            }


food_tracker_sync = FoodTrackerSyncService()
