"""Formal human-readable feature labels and abbreviation glossary for charts & PDF reports.

Converts internal model column identifiers (e.g. ``total_race_mu__rel_to_best``,
``grid_x_overtaking_diff``, ``driver_ewma_quali_5``) into clear, publication-grade
parameter names and generates concise English explanatory footnotes for shortened terms.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class FeatureDescriptor:
    """Formal display name, concise English definition, and abbreviations used in the label."""

    label: str
    definition: str
    abbreviations: tuple[str, ...] = ()


ABBREVIATION_GLOSSARY: dict[str, str] = {
    "EWMA": "Exponentially Weighted Moving Average (recency-weighted rolling form across recent rounds)",
    "Quali": "Qualifying (one-lap shootout setting the starting grid)",
    "Quali-Sim": "Qualifying Simulation (fastest low-fuel single lap during Free Practice)",
    "FP": "Free Practice (FP1, FP2, or FP3 track sessions)",
    "SQ": "Sprint Qualifying (grid-setting shootout for the Sprint Race)",
    "DNF": "Did Not Finish (retirement due to mechanical failure or on-track incident)",
    "SC": "Safety Car (historical probability of a Safety Car or VSC intervention)",
    "EB": "Empirical Bayes (rate stabilized with hierarchical historical shrinkage)",
    "Z-Score": "Standardized score relative to the grid mean and standard deviation within the same session",
    "sigma": "Bayesian prior epistemic uncertainty (higher values allow faster updating from new telemetry)",
}

# Authoritative mapping from internal feature columns to formal human-readable labels.
FEATURE_DESCRIPTORS: dict[str, FeatureDescriptor] = {
    # Dynamic Bayesian State-Space Ratings
    "total_race_mu": FeatureDescriptor(
        "Combined Race Pace Rating",
        "Combined driver and car race-pace rating from the Bayesian State-Space model (% faster than grid median).",
    ),
    "total_race_mu__rel_to_best": FeatureDescriptor(
        "Race Pace Rating vs Leader",
        "Combined driver and car race-pace rating gap relative to the weekend benchmark car.",
    ),
    "total_race_mu_zscore": FeatureDescriptor(
        "Combined Race Rating (Z-Score)",
        "Combined driver and car race-pace rating standardized across the active grid.",
        ("Z-Score",),
    ),
    "total_race_sigma": FeatureDescriptor(
        "Combined Race Uncertainty (sigma)",
        "Total pre-session uncertainty around the driver-car race-pace estimate.",
        ("sigma",),
    ),
    "total_quali_mu": FeatureDescriptor(
        "Combined Quali Pace Rating",
        "Combined driver and car single-lap qualifying pace rating from the Bayesian State-Space model.",
        ("Quali",),
    ),
    "total_quali_mu__rel_to_best": FeatureDescriptor(
        "Quali Pace Rating vs Leader",
        "Combined qualifying pace gap relative to the fastest projected qualifier on the grid.",
        ("Quali",),
    ),
    "total_quali_mu_zscore": FeatureDescriptor(
        "Combined Quali Rating (Z-Score)",
        "Combined single-lap qualifying rating standardized across the grid.",
        ("Quali", "Z-Score"),
    ),
    "total_quali_sigma": FeatureDescriptor(
        "Combined Quali Uncertainty (sigma)",
        "Total uncertainty around the driver-car single-lap qualifying estimate.",
        ("Quali", "sigma"),
    ),
    "car_race_mu": FeatureDescriptor(
        "Constructor Race Pace Rating",
        "Isolated constructor race-pace capability separated from driver skill.",
    ),
    "car_race_mu__rel_to_best": FeatureDescriptor(
        "Constructor Race Pace vs Leader",
        "Constructor race-pace deficit relative to the benchmark chassis on the grid.",
    ),
    "car_race_mu_zscore": FeatureDescriptor(
        "Constructor Race Rating (Z-Score)",
        "Standardized constructor race-pace strength across the field.",
        ("Z-Score",),
    ),
    "car_race_sigma": FeatureDescriptor(
        "Constructor Race Uncertainty (sigma)",
        "Uncertainty in constructor race strength, elevated after 2022, 2026, and 2027 regulation resets.",
        ("sigma",),
    ),
    "car_quali_mu": FeatureDescriptor(
        "Constructor Quali Pace Rating",
        "Isolated single-lap qualifying speed of the constructor package.",
        ("Quali",),
    ),
    "car_quali_mu__rel_to_best": FeatureDescriptor(
        "Constructor Quali Pace vs Leader",
        "Constructor single-lap pace relative to the fastest car on the grid.",
        ("Quali",),
    ),
    "car_quali_mu_zscore": FeatureDescriptor(
        "Constructor Quali Rating (Z-Score)",
        "Standardized constructor single-lap qualifying pace.",
        ("Quali", "Z-Score"),
    ),
    "car_quali_sigma": FeatureDescriptor(
        "Constructor Quali Uncertainty (sigma)",
        "Uncertainty in the constructor single-lap performance estimate.",
        ("Quali", "sigma"),
    ),
    "driver_race_mu": FeatureDescriptor(
        "Driver Race Skill Rating",
        "Pure driver race-pace skill isolated from constructor performance.",
    ),
    "driver_race_mu__rel_to_best": FeatureDescriptor(
        "Driver Race Skill vs Leader",
        "Driver race-pace skill relative to the top-rated driver on the grid.",
    ),
    "driver_race_sigma": FeatureDescriptor(
        "Driver Race Uncertainty (sigma)",
        "Uncertainty in the driver race-skill estimate (highest for rookies).",
        ("sigma",),
    ),
    "driver_quali_mu": FeatureDescriptor(
        "Driver Quali Skill Rating",
        "Pure driver one-lap qualifying speed isolated from machinery.",
        ("Quali",),
    ),
    "driver_quali_mu__rel_to_best": FeatureDescriptor(
        "Driver Quali Skill vs Leader",
        "Driver single-lap qualifying skill relative to the top-rated qualifier.",
        ("Quali",),
    ),
    "driver_quali_sigma": FeatureDescriptor(
        "Driver Quali Uncertainty (sigma)",
        "Uncertainty in the driver one-lap qualifying estimate.",
        ("Quali", "sigma"),
    ),
    # Rolling Recent Form & Career
    "driver_ewma_quali_5": FeatureDescriptor(
        "Recent Quali Form (5-Race EWMA)",
        "Recency-weighted average qualifying position over the last 5 rounds.",
        ("Quali", "EWMA"),
    ),
    "driver_ewma_quali_3": FeatureDescriptor(
        "Recent Quali Form (3-Race EWMA)",
        "Recency-weighted average qualifying position over the last 3 rounds.",
        ("Quali", "EWMA"),
    ),
    "driver_ewma_finish_5": FeatureDescriptor(
        "Recent Race Form (5-Race EWMA)",
        "Recency-weighted average race finishing position over the last 5 rounds.",
        ("EWMA",),
    ),
    "driver_ewma_finish_3": FeatureDescriptor(
        "Recent Race Form (3-Race EWMA)",
        "Recency-weighted average race finishing position over the last 3 rounds.",
        ("EWMA",),
    ),
    "driver_career_starts": FeatureDescriptor(
        "Driver Experience (Career Starts)",
        "Cumulative historical Grand Prix starts prior to the current weekend.",
    ),
    "driver_circuit_affinity_eb": FeatureDescriptor(
        "Driver Circuit Affinity (EB)",
        "Historical driver over- or under-performance at this specific circuit vs career baseline.",
        ("EB",),
    ),
    "team_circuit_affinity_eb": FeatureDescriptor(
        "Constructor Circuit Affinity (EB)",
        "Historical constructor performance tendency at this specific venue.",
        ("EB",),
    ),
    "driver_wet_skill_delta": FeatureDescriptor(
        "Driver Wet-Track Skill Delta",
        "Historical driver performance delta in wet sessions compared with dry conditions.",
    ),
    # Reliability & Circuit Risk
    "team_mech_dnf_rate_eb": FeatureDescriptor(
        "Constructor Mechanical DNF Rate (EB)",
        "Historical probability of mechanical retirement for this constructor.",
        ("DNF", "EB"),
    ),
    "driver_incident_dnf_rate_eb": FeatureDescriptor(
        "Driver Incident DNF Rate (EB)",
        "Historical probability of driver retirement from collisions or on-track incidents.",
        ("DNF", "EB"),
    ),
    "driver_overall_dnf_rate_eb": FeatureDescriptor(
        "Overall DNF Risk Rate (EB)",
        "Combined mechanical and incident non-finish probability.",
        ("DNF", "EB"),
    ),
    "circuit_sc_rate_eb": FeatureDescriptor(
        "Circuit Safety Car Rate (EB)",
        "Historical incidence of Safety Car or VSC periods at this circuit.",
        ("SC", "EB"),
    ),
    # Weekend Practice & Telemetry Features
    "best_quali_sim_gap_pct": FeatureDescriptor(
        "FP Quali-Sim Pace Gap (%)",
        "Fastest low-fuel Free Practice lap deficit relative to the session leader (%).",
        ("FP", "Quali-Sim"),
    ),
    "best_quali_sim_gap_pct__rel_to_best": FeatureDescriptor(
        "FP Quali-Sim Gap vs Leader (%)",
        "Practice single-lap pace deficit relative to the quickest car of the weekend.",
        ("FP", "Quali-Sim"),
    ),
    "best_quali_sim_zscore": FeatureDescriptor(
        "FP Quali-Sim Pace (Z-Score)",
        "Standardized single-lap Free Practice speed across the grid.",
        ("FP", "Quali-Sim", "Z-Score"),
    ),
    "best_quali_sim_teammate_delta_pct": FeatureDescriptor(
        "FP Quali-Sim Delta vs Teammate (%)",
        "Single-lap practice pace advantage or deficit against the teammate in identical machinery.",
        ("FP", "Quali-Sim"),
    ),
    "long_run_pace_gap_pct": FeatureDescriptor(
        "FP Long-Run Race Pace Gap (%)",
        "Fuel-corrected practice long-run pace gap relative to the weekend benchmark (%).",
        ("FP",),
    ),
    "long_run_pace_gap_pct__rel_to_best": FeatureDescriptor(
        "FP Long-Run Pace vs Leader (%)",
        "Fuel-corrected race-simulation pace gap relative to the fastest long-run car.",
        ("FP",),
    ),
    "long_run_pace_zscore": FeatureDescriptor(
        "FP Long-Run Pace (Z-Score)",
        "Standardized fuel-corrected practice long-run pace across the field.",
        ("FP", "Z-Score"),
    ),
    "tyre_deg_slope_s_per_lap": FeatureDescriptor(
        "Tyre Degradation Slope (s/lap)",
        "Estimated lap-time drop-off per lap during practice long runs (seconds/lap).",
    ),
    "speed_st_zscore": FeatureDescriptor(
        "Straight-Line Speed Trap (Z-Score)",
        "Top speed measured at the circuit speed trap relative to the grid average.",
        ("Z-Score",),
    ),
    "straight_to_corner_zscore": FeatureDescriptor(
        "Straight-to-Corner Balance (Z-Score)",
        "Ratio of straight-line velocity to cornering pace (car drag vs downforce setup).",
        ("Z-Score",),
    ),
    "n_practice_laps_completed": FeatureDescriptor(
        "Practice Laps Completed",
        "Total Free Practice laps logged by the driver ahead of this checkpoint.",
    ),
    "n_clean_laps_completed": FeatureDescriptor(
        "Clean Representative Laps",
        "Representative green-flag laps recorded without pit traffic or yellow flags.",
    ),
    "driver_missed_fp1_rookie": FeatureDescriptor(
        "Missed FP1 (Rookie Quota)",
        "Indicates whether the regular driver sat out FP1 for a mandatory rookie outing.",
        ("FP",),
    ),
    # Qualifying & Starting Grid Features
    "grid_position": FeatureDescriptor(
        "Starting Grid Position",
        "Official starting grid slot including any applied Power Unit or gearbox penalties.",
    ),
    "grid_position__rel_to_best": FeatureDescriptor(
        "Starting Grid Offset from Pole",
        "Grid slots behind the pole-sitter (0 indicates starting from P1).",
    ),
    "unified_grid_position": FeatureDescriptor(
        "Starting Grid Position",
        "Official starting slot for the Main Race or Sprint Race.",
    ),
    "sprint_grid_position": FeatureDescriptor(
        "Sprint Starting Grid Position",
        "Official starting slot for the 100 km Sprint Race.",
    ),
    "sprint_grid_position__rel_to_best": FeatureDescriptor(
        "Sprint Grid Offset from Pole",
        "Grid slots behind the Sprint pole-sitter.",
    ),
    "quali_position": FeatureDescriptor(
        "Qualifying Result Position",
        "Raw qualifying classification before grid penalties are applied.",
    ),
    "unified_quali_position": FeatureDescriptor(
        "Qualifying Result Position",
        "Raw qualifying classification for Main Qualifying or Sprint Qualifying.",
    ),
    "sq_position": FeatureDescriptor(
        "Sprint Qualifying Position",
        "Raw classification from the Sprint Qualifying shootout.",
        ("SQ",),
    ),
    "q_gap_to_pole_pct": FeatureDescriptor(
        "Qualifying Gap to Pole (%)",
        "Percentage lap-time deficit to the pole-position lap.",
    ),
    "q_gap_to_pole_pct__rel_to_best": FeatureDescriptor(
        "Quali Gap to Pole vs Leader (%)",
        "Qualifying lap-time deficit relative to the session benchmark.",
        ("Quali",),
    ),
    "unified_quali_gap_pct": FeatureDescriptor(
        "Qualifying Gap to Pole (%)",
        "Percentage lap-time deficit to pole in the relevant qualifying session.",
    ),
    "sq_gap_to_pole_pct": FeatureDescriptor(
        "Sprint Quali Gap to Pole (%)",
        "Percentage lap-time deficit to Sprint pole.",
        ("Quali",),
    ),
    "q_teammate_delta_pct": FeatureDescriptor(
        "Quali Delta vs Teammate (%)",
        "Qualifying lap-time margin over or behind the teammate (%).",
        ("Quali",),
    ),
    "reached_q3": FeatureDescriptor(
        "Reached Q3 Final Shootout",
        "Indicator for advancing into the top-10 Q3 pole shootout.",
    ),
    "reached_sq3": FeatureDescriptor(
        "Reached SQ3 Final Shootout",
        "Indicator for advancing into the top-10 SQ3 shootout.",
        ("SQ",),
    ),
    "grid_penalty_places": FeatureDescriptor(
        "Grid Penalty Places Applied",
        "Grid drop places imposed for Power Unit, gearbox, or sporting infractions.",
    ),
    "grid_x_overtaking_diff": FeatureDescriptor(
        "Grid x Circuit Overtaking Difficulty",
        "Interaction between starting grid slot and track overtaking difficulty (heavier at tight circuits).",
    ),
    "grid_x_overtaking_x_wet": FeatureDescriptor(
        "Grid x Overtaking x Wet Track",
        "Three-way interaction of starting position, overtaking difficulty, and wet track conditions.",
    ),
    "quali_vs_bayesian_surprise_pct": FeatureDescriptor(
        "Quali vs Prior Rating Surprise (%)",
        "Difference between actual weekend qualifying pace and prior Bayesian expectation.",
        ("Quali",),
    ),
    "sprint_finish_position": FeatureDescriptor(
        "Sprint Race Finish Position",
        "Finishing position in the Sprint Race (observed before Main Qualifying).",
    ),
    "sprint_race_pace_gap_pct": FeatureDescriptor(
        "Sprint Race Pace Gap (%)",
        "Average Sprint race-pace deficit relative to the Sprint winner (%).",
    ),
    # Context & Track
    "overtaking_difficulty_score": FeatureDescriptor(
        "Circuit Overtaking Difficulty",
        "Circuit overtaking difficulty rating from 1 (easy) to 5 (very difficult, e.g. Monaco).",
    ),
    "lap_length_km": FeatureDescriptor(
        "Circuit Lap Length (km)",
        "Single-lap circuit distance in kilometers.",
    ),
    "latest_track_temp": FeatureDescriptor(
        "Track Surface Temperature (C)",
        "Latest recorded asphalt temperature in degrees Celsius.",
    ),
    "latest_air_temp": FeatureDescriptor(
        "Ambient Air Temperature (C)",
        "Latest recorded ambient air temperature in degrees Celsius.",
    ),
    "any_wet_weekend_session": FeatureDescriptor(
        "Wet Track Condition Flag",
        "Indicates rain or wet-track running during the current race weekend.",
    ),
    "is_sprint_weekend": FeatureDescriptor(
        "Sprint Weekend Format Flag",
        "Indicates a Sprint Weekend format (single FP1 and Split Parc Ferme).",
    ),
    "is_sprint_session": FeatureDescriptor(
        "Sprint Session Target Flag",
        "Distinguishes Sprint from Main sessions inside the pooled transfer model.",
    ),
    "round_of_season": FeatureDescriptor(
        "Season Round Number",
        "Calendar round index within the championship season.",
    ),
    "n_drivers_in_session": FeatureDescriptor(
        "Grid Size (Cars in Session)",
        "Active cars competing in the session (20 cars in 2018-2025, 22 cars in 2026-2027).",
    ),
    "circuit_type": FeatureDescriptor(
        "Circuit Type (Street / Permanent)",
        "Track classification: street circuit or permanent road course.",
    ),
    "power_vs_downforce": FeatureDescriptor(
        "Circuit Aero / Power Profile",
        "Dominant circuit demand profile (power, balanced, or high downforce).",
    ),
}


def format_feature_label(raw_name: str) -> str:
    """Convert a raw feature column name into a formal, human-readable label."""
    if raw_name in FEATURE_DESCRIPTORS:
        return FEATURE_DESCRIPTORS[raw_name].label

    suffix = ""
    base = raw_name
    if base.endswith("__rel_to_best"):
        base = base[: -len("__rel_to_best")]
        suffix = " vs Leader"
    elif base.endswith("__session_z"):
        base = base[: -len("__session_z")]
        suffix = " (Z-Score)"

    if base in FEATURE_DESCRIPTORS:
        return f"{FEATURE_DESCRIPTORS[base].label}{suffix}"

    tokens = base.replace("_pct", " (%)").replace("_sec", " (s)").replace("_eb", " (EB)").split("_")
    upper_keep = {"ewma", "dnf", "sc", "fp1", "fp2", "fp3", "q1", "q2", "q3", "sq", "sq3", "pu", "eb"}
    pretty = " ".join(t.upper() if t.lower() in upper_keep else t.capitalize() for t in tokens if t)
    return f"{pretty}{suffix}"


def get_feature_definition(raw_name: str) -> str:
    """Return plain-English definition for a feature column."""
    if raw_name in FEATURE_DESCRIPTORS:
        return FEATURE_DESCRIPTORS[raw_name].definition
    base = raw_name.replace("__rel_to_best", "").replace("__session_z", "")
    if base in FEATURE_DESCRIPTORS:
        extra = " (measured relative to the session leader)" if "__rel_to_best" in raw_name else ""
        return f"{FEATURE_DESCRIPTORS[base].definition.rstrip('.')}{extra}."
    return f"Model parameter: {format_feature_label(raw_name)}."


def collect_abbreviations(raw_names: Iterable[str]) -> list[tuple[str, str]]:
    """Collect unique abbreviation definitions actually referenced by ``raw_names``."""
    found: list[str] = []
    for raw in raw_names:
        desc = FEATURE_DESCRIPTORS.get(raw)
        if desc is not None:
            for abbr in desc.abbreviations:
                if abbr in ABBREVIATION_GLOSSARY and abbr not in found:
                    found.append(abbr)
        else:
            lbl = format_feature_label(raw)
            for abbr in ABBREVIATION_GLOSSARY:
                if abbr in lbl and abbr not in found:
                    found.append(abbr)
    return [(abbr, ABBREVIATION_GLOSSARY[abbr]) for abbr in found]


def build_glossary_footnote(raw_names: Iterable[str], max_items: int = 5) -> str:
    """Build a compact English footnote explaining shortened terms shown in a chart."""
    items = collect_abbreviations(raw_names)[:max_items]
    if not items:
        return ""
    parts = [f"{abbr}: {defn}" for abbr, defn in items]
    return "Abbreviations: " + "; ".join(parts) + "."
