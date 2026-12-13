"""Deterministic SQLite implementation of DataBackend for ephemeral RL episodes."""

from __future__ import annotations

import json
import sqlite3
from datetime import date, datetime, timedelta
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

from mcp_rlvr.domains.wealthtech.adapters.protocol import PIIContext

_CENT = Decimal("0.01")


class SQLiteDataBackend:
    """Deterministic SQLite backend backed by an isolated :memory: connection."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn
        self._conn.row_factory = sqlite3.Row

    def get_household(self, household_id: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            """
            SELECT household_id, orion_household_id, household_name, advisor_id,
                   advisor_team, tax_state, timezone, preferred_channel, phone,
                   risk_tolerance, risk_tolerance_updated_at, free_text_constraints,
                   aum_reported_crm, as_of_date, last_meeting_summary
            FROM crm_households
            WHERE household_id = ?
            """,
            (household_id,),
        ).fetchone()
        return dict(row) if row is not None else None

    def get_members(self, household_id: str) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            """
            SELECT member_id, household_id, full_name, role, dob, ssn, email, phone
            FROM crm_members
            WHERE household_id = ?
            ORDER BY member_id ASC
            """,
            (household_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_open_tasks(self, household_id: str) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            """
            SELECT task_id, household_id, title, status, due_date, priority,
                   created_by_oid, notes
            FROM crm_tasks
            WHERE household_id = ? AND status != 'COMPLETED'
            ORDER BY due_date ASC, task_id ASC
            """,
            (household_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_ips_policy(self, household_id: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            """
            SELECT policy_id, household_id, effective_date, target_equity_pct,
                   equity_band_min_pct, equity_band_max_pct, target_fixed_income_pct,
                   target_cash_pct, single_stock_cap_pct, sector_cap_pct,
                   cash_floor_pct, cash_floor_usd, restricted_tickers_json, policy_notes
            FROM ips_policies
            WHERE household_id = ?
            ORDER BY effective_date DESC, policy_id ASC
            LIMIT 1
            """,
            (household_id,),
        ).fetchone()
        if row is None:
            return None
        record = dict(row)
        record["restricted_tickers"] = json.loads(record.pop("restricted_tickers_json"))
        return record

    def get_accounts(self, household_id: str) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            """
            SELECT account_id, household_id, owner_member_id, account_number,
                   account_type, account_registration, custodian, cash_balance,
                   prior_year_end_balance, ytd_rmd_distributed, ytd_return_pct,
                   performance_vs_benchmark_bps, max_allocation_drift_pct,
                   net_cash_flows_usd, as_of_date
            FROM orion_accounts
            WHERE household_id = ?
            ORDER BY account_id ASC
            """,
            (household_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_tax_lots(
        self,
        household_id: str,
        account_id: str | None = None,
        ticker: str | None = None,
    ) -> list[dict[str, Any]]:
        clauses = ["household_id = ?"]
        params: list[Any] = [household_id]
        if account_id is not None:
            clauses.append("account_id = ?")
            params.append(account_id)
        if ticker is not None:
            clauses.append("UPPER(ticker) = UPPER(?)")
            params.append(ticker)
        where_sql = " AND ".join(clauses)
        rows = self._conn.execute(
            f"""
            SELECT lot_id, account_id, household_id, ticker, asset_class, sector,
                   acquired_date, shares, cost_basis, market_price, market_value,
                   transfer_in_flag
            FROM orion_tax_lots
            WHERE {where_sql}
            ORDER BY lot_id ASC
            """,
            tuple(params),
        ).fetchall()
        results: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["transfer_in_flag"] = bool(item["transfer_in_flag"])
            results.append(item)
        return results

    def get_transactions_60d(
        self,
        household_id: str,
        account_id: str | None = None,
        ticker: str | None = None,
    ) -> list[dict[str, Any]]:
        clauses = ["household_id = ?"]
        params: list[Any] = [household_id]
        if account_id is not None:
            clauses.append("account_id = ?")
            params.append(account_id)
        if ticker is not None:
            clauses.append("UPPER(ticker) = UPPER(?)")
            params.append(ticker)
        where_sql = " AND ".join(clauses)
        rows = self._conn.execute(
            f"""
            SELECT tx_id, account_id, household_id, ticker, tx_type, tx_date,
                   shares, price, amount, realized_gain_loss
            FROM orion_transactions_60d
            WHERE {where_sql}
            ORDER BY tx_date DESC, tx_id ASC
            """,
            tuple(params),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_meeting_notes(self, household_id: str, limit: int = 3) -> list[dict[str, Any]]:
        safe_limit = max(1, min(limit, 10))
        rows = self._conn.execute(
            """
            SELECT meeting_id, household_id, meeting_date, meeting_title, attendees,
                   summary_text, key_topics_json, open_follow_ups_json,
                   client_sentiment, action_items_json, raw_transcript
            FROM zocks_meeting_summaries
            WHERE household_id = ?
            ORDER BY meeting_date DESC, meeting_id ASC
            LIMIT ?
            """,
            (household_id, safe_limit),
        ).fetchall()
        results: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["key_topics"] = json.loads(item.pop("key_topics_json"))
            item["open_follow_ups"] = json.loads(item.pop("open_follow_ups_json"))
            item["action_items"] = json.loads(item.pop("action_items_json"))
            results.append(item)
        return results

    def get_pii_entities(self, household_id: str) -> PIIContext:
        members = self.get_members(household_id)
        accounts = self.get_accounts(household_id)
        household = self.get_household(household_id)
        phones = [str(m["phone"]) for m in members]
        if household and household.get("phone"):
            phones.append(str(household["phone"]))
        return PIIContext(
            household_name=str(household["household_name"]) if household else "",
            member_names=[str(m["full_name"]) for m in members],
            ssns=[str(m["ssn"]) for m in members],
            emails=[str(m["email"]) for m in members],
            phones=phones,
            account_numbers=[str(a["account_number"]) for a in accounts],
        )

    def resolve_households_by_name(self, household_name: str) -> list[dict[str, Any]]:
        pattern = f"%{household_name.strip().lower()}%"
        rows = self._conn.execute(
            """
            SELECT household_id, household_name, advisor_team
            FROM crm_households
            WHERE LOWER(household_name) LIKE ?
            ORDER BY household_id ASC
            LIMIT 5
            """,
            (pattern,),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_household_brief_raw(self, household_id: str) -> dict[str, Any] | None:
        hh = self.get_household(household_id)
        if hh is None:
            return None
        members = self.get_members(household_id)
        primary = next(
            (m for m in members if m["role"] == "PRIMARY"), members[0] if members else None
        )
        tasks = self.get_open_tasks(household_id)
        open_items = [f"{t['title']} (due {t['due_date']})" for t in tasks]
        return {
            "household_id": str(hh["household_id"]),
            "orion_household_id": hh["orion_household_id"],
            "household_name": str(hh["household_name"]),
            "advisor_team": str(hh["advisor_team"]),
            "tax_state": hh["tax_state"],
            "timezone": hh["timezone"],
            "preferred_channel": hh["preferred_channel"],
            "email": str(primary["email"]) if primary else None,
            "phone": str(primary["phone"]) if primary else hh["phone"],
            "dob": str(primary["dob"]) if primary else None,
            "ssn": str(primary["ssn"]) if primary else None,
            "as_of_date": str(hh["as_of_date"]),
            "last_meeting_summary": str(hh["last_meeting_summary"]),
            "open_action_items": open_items,
        }

    def get_portfolio_summary_raw(self, household_id: str) -> dict[str, Any] | None:
        accounts = self.get_accounts(household_id)
        resolved_id = household_id
        if not accounts:
            # Support cross-system Orion household ID mapping
            row = self._conn.execute(
                """
                SELECT household_id
                FROM crm_households
                WHERE orion_household_id = ?
                ORDER BY household_id ASC
                LIMIT 1
                """,
                (household_id,),
            ).fetchone()
            if row is not None:
                resolved_id = str(row["household_id"])
                accounts = self.get_accounts(resolved_id)
        if not accounts:
            return None

        lots = self.get_tax_lots(resolved_id)
        total_cash = sum(
            (Decimal(str(a["cash_balance"])) for a in accounts),
            start=Decimal("0.00"),
        )
        total_invested = sum(
            (Decimal(str(lot["market_value"])) for lot in lots),
            start=Decimal("0.00"),
        )
        total_aum = (total_cash + total_invested).quantize(_CENT, rounding=ROUND_HALF_UP)

        primary_acct = accounts[0]
        earliest_as_of = min(str(a["as_of_date"]) for a in accounts)
        return {
            "household_id": household_id,
            "as_of_date": earliest_as_of,
            "authoritative_aum_usd": total_aum,
            "ytd_return_pct": Decimal(str(primary_acct["ytd_return_pct"])).quantize(
                _CENT, rounding=ROUND_HALF_UP
            ),
            "full_account_number": str(primary_acct["account_number"]),
            "masked_primary_account": str(primary_acct["account_number"]),
            "custodian": str(primary_acct["custodian"]),
            "account_registration": str(primary_acct["account_registration"]),
            "performance_vs_benchmark_bps": int(primary_acct["performance_vs_benchmark_bps"]),
            "max_allocation_drift_pct": Decimal(
                str(primary_acct["max_allocation_drift_pct"])
            ).quantize(_CENT, rounding=ROUND_HALF_UP),
            "net_cash_flows_usd": Decimal(str(primary_acct["net_cash_flows_usd"])).quantize(
                _CENT, rounding=ROUND_HALF_UP
            ),
        }

    def get_upcoming_meetings(
        self,
        advisor_oid: str,
        days_ahead: int,
        reference_date: date,
    ) -> list[dict[str, Any]]:
        window_end = reference_date + timedelta(days=days_ahead)
        rows = self._conn.execute(
            """
            SELECT meeting_id, advisor_oid, household_id, subject, start_utc,
                   prep_notes, raw_html_body, dial_in_pin, as_of_date
            FROM msgraph_meetings
            WHERE advisor_oid = ?
            ORDER BY start_utc ASC, meeting_id ASC
            """,
            (advisor_oid,),
        ).fetchall()
        results: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            start_day = datetime.fromisoformat(str(item["start_utc"]).replace("Z", "+00:00")).date()
            if reference_date <= start_day <= window_end:
                results.append(item)
        return results

    def get_zocks_meeting_prep_raw(self, household_id: str) -> dict[str, Any] | None:
        notes = self.get_meeting_notes(household_id, limit=1)
        if not notes:
            return None
        latest = notes[0]
        return {
            "household_id": str(latest["household_id"]),
            "last_zocks_meeting_date": str(latest["meeting_date"]),
            "as_of_date": str(latest["meeting_date"]),
            "meeting_title": str(latest["meeting_title"]),
            "key_topics": list(latest["key_topics"]),
            "open_follow_ups": list(latest["open_follow_ups"]),
            "client_sentiment": str(latest["client_sentiment"]),
            "raw_transcript": str(latest["raw_transcript"]),
        }

    def create_salesforce_task(
        self,
        payload: dict[str, Any],
        advisor_oid: str,
        reference_date: date,
    ) -> dict[str, Any]:
        del reference_date
        hh_id = str(payload["household_id"])
        hh = self.get_household(hh_id)
        if hh is None:
            raise KeyError(f"Unknown household_id: {hh_id}")

        expected_name = str(payload["expected_household_name"]).strip().lower()
        actual_name = str(hh["household_name"]).strip().lower()
        if expected_name != actual_name:
            raise ValueError(
                f"HOUSEHOLD_MISMATCH: expected_household_name "
                f"'{payload['expected_household_name']}' does not match Salesforce record {hh_id}."
            )

        count_row = self._conn.execute(
            "SELECT COUNT(*) AS cnt FROM crm_tasks WHERE household_id = ?",
            (hh_id,),
        ).fetchone()
        next_num = int(count_row["cnt"]) + 1 if count_row is not None else 1
        suffix = hh_id.split("-")[-1]
        task_id = f"00T{next_num:03d}{suffix[-4:].zfill(8)}"
        full_subject = f"[Zocks Follow-Up] {str(payload['subject']).strip()}"

        self._conn.execute(
            """
            INSERT INTO crm_tasks (
                task_id, household_id, title, status, due_date, priority,
                created_by_oid, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                task_id,
                hh_id,
                full_subject,
                "Not Started",
                str(payload["due_date"]),
                str(payload["priority"]),
                advisor_oid,
                str(payload["notes"]),
            ),
        )
        self._conn.commit()
        return {
            "task_id": task_id,
            "household_id": hh_id,
            "subject": full_subject,
            "status": "Not Started",
            "due_date": str(payload["due_date"]),
            "priority": str(payload["priority"]),
            "created_by_oid": advisor_oid,
        }

    def get_beneficiary_records(self, household_id: str) -> list[dict[str, Any]]:
        """Fetch ordered beneficiary and estate designation records for a household."""
        rows = self._conn.execute(
            """
            SELECT record_id, household_id, account_id, account_registration,
                   primary_beneficiary, contingent_beneficiary, primary_pct,
                   contingent_pct, last_verified_date, estate_doc_status, notes
            FROM crm_beneficiary_records
            WHERE household_id = ?
            ORDER BY account_id ASC, record_id ASC
            """,
            (household_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_fee_billing(self, household_id: str) -> dict[str, Any] | None:
        """Fetch latest quarterly Orion advisory fee billing reconciliation record."""
        row = self._conn.execute(
            """
            SELECT invoice_id, household_id, billing_quarter, billable_aum_usd,
                   contracted_annual_bps, expected_quarterly_fee_usd,
                   billed_quarterly_fee_usd, excluded_assets_billed_usd, as_of_date
            FROM orion_fee_billing
            WHERE household_id = ?
            ORDER BY as_of_date DESC, invoice_id ASC
            LIMIT 1
            """,
            (household_id,),
        ).fetchone()
        return dict(row) if row is not None else None

    def get_compliance_disclosures(self, household_id: str) -> dict[str, Any] | None:
        """Fetch latest Form ADV Part 2A, Form CRS, and Reg BI disclosure record."""
        row = self._conn.execute(
            """
            SELECT disclosure_id, household_id, adv_part2a_delivered_date,
                   form_crs_delivered_date, reg_bi_rollover_documented,
                   rollover_recommended, material_conflict_disclosed, as_of_date
            FROM compliance_disclosures
            WHERE household_id = ?
            ORDER BY as_of_date DESC, disclosure_id ASC
            LIMIT 1
            """,
            (household_id,),
        ).fetchone()
        if row is None:
            return None
        record = dict(row)
        record["reg_bi_rollover_documented"] = bool(record["reg_bi_rollover_documented"])
        record["rollover_recommended"] = bool(record["rollover_recommended"])
        record["material_conflict_disclosed"] = bool(record["material_conflict_disclosed"])
        return record
