"""Configuration for the ledger simulator and the monitoring pipeline.

All amounts are in a single reporting currency (EUR). Jurisdictions use the ISO 3166
user-assigned codes XA-XZ so that no real country is labelled as high risk; a bank would
replace ``high_risk_jurisdictions`` with its own country risk list.
"""

from __future__ import annotations

from dataclasses import dataclass, field

HOME = "HOME"
FOREIGN = tuple(f"X{c}" for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ")
HIGH_RISK = ("XU", "XV", "XW", "XX", "XY", "XZ")

TYPOLOGIES = (
    "structuring",
    "mule_fan_in",
    "fan_out",
    "cycle",
    "scatter_gather",
    "layering_chain",
    "shell_trade",
    "cash_commingling",
)


@dataclass
class SimConfig:
    """Size and behaviour of the simulated bank."""

    seed: int = 0
    n_customers: int = 10_000
    n_days: int = 245  # 35 weeks
    start_date: str = "2025-01-06"  # a Monday, so weeks align with calendar weeks

    # customer mix (shares of customers)
    segment_shares: dict[str, float] = field(
        default_factory=lambda: {
            "retail": 0.61,
            "freelancer": 0.05,
            "student": 0.08,
            "remitter": 0.07,
            "landlord": 0.03,
            "sme_cash": 0.06,
            "sme_trade": 0.04,
            "sme_service": 0.045,
            "corporate": 0.015,
        }
    )
    new_account_rate: float = 0.06  # share of legit accounts opened during the horizon
    card_rate: float = 0.55  # card payments per retail customer per day
    p2p_degree: float = 4.0  # mean friends per retail customer

    # laundering
    schemes_per_1k_customers: float = 10.0
    typology_weights: dict[str, float] = field(
        default_factory=lambda: {
            "structuring": 1.0,
            "mule_fan_in": 1.4,
            "fan_out": 1.0,
            "cycle": 0.8,
            "scatter_gather": 1.0,
            "layering_chain": 0.9,
            "shell_trade": 0.8,
            "cash_commingling": 0.7,
        }
    )
    reporting_threshold: float = 10_000.0  # cash transaction report threshold
    high_risk_jurisdictions: tuple[str, ...] = HIGH_RISK


@dataclass
class MonitorConfig:
    """Calendar of the study and the operating constraints of the investigation team."""

    burn_in_weeks: int = 9  # history only: never scored or used for training
    train_weeks: tuple[int, int] = (9, 23)  # [start, end)
    valid_weeks: tuple[int, int] = (23, 27)
    test_weeks: tuple[int, int] = (27, 35)
    alerts_per_week: int = 30  # investigator capacity
    hibernation_weeks: int = 4  # an account closed as a false positive is not re-alerted
    detection_grace_days: int = 14  # an alert this long after a scheme ends still counts
    reporting_threshold: float = 10_000.0
