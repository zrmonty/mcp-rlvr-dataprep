"""SQLite DDL and deterministic date utilities for the WealthTech domain.

All monetary values, share quantities, and percentages are stored strictly as
exact ``TEXT`` Decimal strings (never SQLite ``REAL``), with percentages
standardized as percentage points (``0.00`` to ``100.00``).
"""

from __future__ import annotations

import sqlite3
from datetime import date, timedelta

SCHEMA_DDL: str = """
CREATE TABLE IF NOT EXISTS crm_households (
    household_id TEXT PRIMARY KEY,
    orion_household_id TEXT,
    household_name TEXT NOT NULL,
    advisor_id TEXT NOT NULL,
    advisor_team TEXT NOT NULL,
    tax_state TEXT,
    timezone TEXT,
    preferred_channel TEXT,
    phone TEXT,
    risk_tolerance TEXT NOT NULL,
    risk_tolerance_updated_at TEXT NOT NULL,
    free_text_constraints TEXT NOT NULL,
    aum_reported_crm TEXT NOT NULL,
    as_of_date TEXT NOT NULL,
    last_meeting_summary TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS crm_members (
    member_id TEXT PRIMARY KEY,
    household_id TEXT NOT NULL,
    full_name TEXT NOT NULL,
    role TEXT NOT NULL,
    dob TEXT NOT NULL,
    ssn TEXT NOT NULL,
    email TEXT NOT NULL,
    phone TEXT NOT NULL,
    FOREIGN KEY (household_id) REFERENCES crm_households(household_id)
);

CREATE TABLE IF NOT EXISTS crm_tasks (
    task_id TEXT PRIMARY KEY,
    household_id TEXT NOT NULL,
    title TEXT NOT NULL,
    status TEXT NOT NULL,
    due_date TEXT NOT NULL,
    priority TEXT NOT NULL DEFAULT 'Normal',
    created_by_oid TEXT NOT NULL DEFAULT 'OID-ADV-001',
    notes TEXT NOT NULL,
    FOREIGN KEY (household_id) REFERENCES crm_households(household_id)
);

CREATE TABLE IF NOT EXISTS ips_policies (
    policy_id TEXT PRIMARY KEY,
    household_id TEXT NOT NULL,
    effective_date TEXT NOT NULL,
    target_equity_pct TEXT NOT NULL,
    equity_band_min_pct TEXT NOT NULL,
    equity_band_max_pct TEXT NOT NULL,
    target_fixed_income_pct TEXT NOT NULL,
    target_cash_pct TEXT NOT NULL,
    single_stock_cap_pct TEXT NOT NULL,
    sector_cap_pct TEXT NOT NULL,
    cash_floor_pct TEXT NOT NULL,
    cash_floor_usd TEXT NOT NULL,
    restricted_tickers_json TEXT NOT NULL,
    policy_notes TEXT NOT NULL,
    FOREIGN KEY (household_id) REFERENCES crm_households(household_id)
);

CREATE TABLE IF NOT EXISTS orion_accounts (
    account_id TEXT PRIMARY KEY,
    household_id TEXT NOT NULL,
    owner_member_id TEXT NOT NULL,
    account_number TEXT NOT NULL,
    account_type TEXT NOT NULL,
    account_registration TEXT NOT NULL,
    custodian TEXT NOT NULL,
    cash_balance TEXT NOT NULL,
    prior_year_end_balance TEXT NOT NULL,
    ytd_rmd_distributed TEXT NOT NULL,
    ytd_return_pct TEXT NOT NULL,
    performance_vs_benchmark_bps INTEGER NOT NULL,
    max_allocation_drift_pct TEXT NOT NULL,
    net_cash_flows_usd TEXT NOT NULL,
    as_of_date TEXT NOT NULL,
    FOREIGN KEY (household_id) REFERENCES crm_households(household_id),
    FOREIGN KEY (owner_member_id) REFERENCES crm_members(member_id)
);

CREATE TABLE IF NOT EXISTS orion_tax_lots (
    lot_id TEXT PRIMARY KEY,
    account_id TEXT NOT NULL,
    household_id TEXT NOT NULL,
    ticker TEXT NOT NULL,
    asset_class TEXT NOT NULL,
    sector TEXT NOT NULL,
    acquired_date TEXT NOT NULL,
    shares TEXT NOT NULL,
    cost_basis TEXT,
    market_price TEXT NOT NULL,
    market_value TEXT NOT NULL,
    transfer_in_flag INTEGER NOT NULL DEFAULT 0,
    FOREIGN KEY (account_id) REFERENCES orion_accounts(account_id),
    FOREIGN KEY (household_id) REFERENCES crm_households(household_id)
);

CREATE TABLE IF NOT EXISTS orion_transactions_60d (
    tx_id TEXT PRIMARY KEY,
    account_id TEXT NOT NULL,
    household_id TEXT NOT NULL,
    ticker TEXT NOT NULL,
    tx_type TEXT NOT NULL,
    tx_date TEXT NOT NULL,
    shares TEXT NOT NULL,
    price TEXT NOT NULL,
    amount TEXT NOT NULL,
    realized_gain_loss TEXT NOT NULL,
    FOREIGN KEY (account_id) REFERENCES orion_accounts(account_id),
    FOREIGN KEY (household_id) REFERENCES crm_households(household_id)
);

CREATE TABLE IF NOT EXISTS zocks_meeting_summaries (
    meeting_id TEXT PRIMARY KEY,
    household_id TEXT NOT NULL,
    meeting_date TEXT NOT NULL,
    meeting_title TEXT NOT NULL,
    attendees TEXT NOT NULL,
    summary_text TEXT NOT NULL,
    key_topics_json TEXT NOT NULL,
    open_follow_ups_json TEXT NOT NULL,
    client_sentiment TEXT NOT NULL,
    action_items_json TEXT NOT NULL,
    raw_transcript TEXT NOT NULL,
    FOREIGN KEY (household_id) REFERENCES crm_households(household_id)
);

CREATE TABLE IF NOT EXISTS msgraph_meetings (
    meeting_id TEXT PRIMARY KEY,
    advisor_oid TEXT NOT NULL,
    household_id TEXT,
    subject TEXT NOT NULL,
    start_utc TEXT NOT NULL,
    prep_notes TEXT NOT NULL,
    raw_html_body TEXT NOT NULL,
    dial_in_pin TEXT NOT NULL,
    as_of_date TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS crm_beneficiary_records (
    record_id TEXT PRIMARY KEY,
    household_id TEXT NOT NULL,
    account_id TEXT NOT NULL,
    account_registration TEXT NOT NULL,
    primary_beneficiary TEXT,
    contingent_beneficiary TEXT,
    primary_pct TEXT NOT NULL,
    contingent_pct TEXT NOT NULL,
    last_verified_date TEXT NOT NULL,
    estate_doc_status TEXT NOT NULL,
    notes TEXT NOT NULL,
    FOREIGN KEY (household_id) REFERENCES crm_households(household_id)
);

CREATE TABLE IF NOT EXISTS orion_fee_billing (
    invoice_id TEXT PRIMARY KEY,
    household_id TEXT NOT NULL,
    billing_quarter TEXT NOT NULL,
    billable_aum_usd TEXT NOT NULL,
    contracted_annual_bps TEXT NOT NULL,
    expected_quarterly_fee_usd TEXT NOT NULL,
    billed_quarterly_fee_usd TEXT NOT NULL,
    excluded_assets_billed_usd TEXT NOT NULL,
    as_of_date TEXT NOT NULL,
    FOREIGN KEY (household_id) REFERENCES crm_households(household_id)
);

CREATE TABLE IF NOT EXISTS compliance_disclosures (
    disclosure_id TEXT PRIMARY KEY,
    household_id TEXT NOT NULL,
    adv_part2a_delivered_date TEXT NOT NULL,
    form_crs_delivered_date TEXT NOT NULL,
    reg_bi_rollover_documented INTEGER NOT NULL,
    rollover_recommended INTEGER NOT NULL,
    material_conflict_disclosed INTEGER NOT NULL,
    as_of_date TEXT NOT NULL,
    FOREIGN KEY (household_id) REFERENCES crm_households(household_id)
);
"""


def init_sqlite_schema(conn: sqlite3.Connection) -> None:
    """Create all WealthTech tables in the provided SQLite connection."""
    conn.executescript(SCHEMA_DDL)
    conn.commit()


def business_days_between(older: date, newer: date) -> int:
    """Return the deterministic weekday (Mon-Fri) count elapsed from ``older`` to ``newer``."""
    if newer <= older:
        return 0
    count = 0
    cursor = older
    while cursor < newer:
        cursor += timedelta(days=1)
        if cursor.weekday() < 5:
            count += 1
    return count


def subtract_business_days(anchor: date, business_days: int) -> date:
    """Return the date ``business_days`` weekdays (Mon-Fri) before ``anchor``."""
    if business_days <= 0:
        return anchor
    remaining = business_days
    cursor = anchor
    while remaining > 0:
        cursor -= timedelta(days=1)
        if cursor.weekday() < 5:
            remaining -= 1
    return cursor
