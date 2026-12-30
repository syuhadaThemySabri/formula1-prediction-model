"""Formal human-readable feature labels and abbreviation glossary for charts & PDF reports.

Converts internal model column identifiers (e.g. ``total_race_mu__rel_to_best``,
``grid_x_overtaking_diff``, ``driver_ewma_quali_5``) into clear, publication-grade
parameter names and generates targeted explanatory footnotes for any shortened terms.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class FeatureDescriptor:
    """Formal display name, concise definition, and abbreviations used in the label."""

    label: str
    definition: str
    abbreviations: tuple[str, ...] = ()


ABBREVIATION_GLOSSARY: dict[str, str] = {
    "EWMA": "Exponentially Weighted Moving Average (rata-rata bergerak berbobot yang lebih menekankan seri terbaru)",
    "Quali": "Qualifying (sesi kualifikasi penentuan posisi start)",
    "Quali-Sim": "Qualifying Simulation (lap tunggal tercepat saat Free Practice dengan bahan bakar rendah)",
    "FP": "Free Practice (sesi latihan bebas FP1, FP2, atau FP3)",
    "SQ": "Sprint Qualifying (kualifikasi penentuan grid Sprint Race)",
    "DNF": "Did Not Finish (gagal finis akibat masalah teknis atau insiden)",
    "SC": "Safety Car (probabilitas intervensi Safety Car pada sirkuit)",
    "EB": "Empirical Bayes (estimasi probabilitas yang distabilkan terhadap prior historis)",
    "Z-Score": "Skor terstandarisasi relatif terhadap rata-rata dan simpangan baku grid pada sesi yang sama",
    "sigma": "Ketidakpastian epistemik prior (semakin besar nilainya, semakin besar ruang pembaruan dari data sesi baru)",
}

# Authoritative mapping from internal feature columns to formal human-readable labels.
FEATURE_DESCRIPTORS: dict[str, FeatureDescriptor] = {
    # Dynamic Bayesian State-Space Ratings
    "total_race_mu": FeatureDescriptor(
        "Combined Race Pace Rating",
        "Gabungan rating kecepatan balapan pembalap dan mobil dari model Bayesian State-Space (% di atas median grid).",
    ),
    "total_race_mu__rel_to_best": FeatureDescriptor(
        "Race Pace Rating vs Leader",
        "Selisih rating kecepatan balapan pembalap+mobil dibanding kandidat tercepat pada grid akhir pekan tersebut.",
    ),
    "total_race_mu_zscore": FeatureDescriptor(
        "Combined Race Rating (Z-Score)",
        "Rating kecepatan balapan gabungan yang distandarisasi terhadap seluruh grid.",
        ("Z-Score",),
    ),
    "total_race_sigma": FeatureDescriptor(
        "Combined Race Uncertainty (sigma)",
        "Tingkat ketidakpastian gabungan pada estimasi kecepatan balapan sebelum sesi dimulai.",
        ("sigma",),
    ),
    "total_quali_mu": FeatureDescriptor(
        "Combined Quali Pace Rating",
        "Gabungan rating kecepatan kualifikasi pembalap dan mobil dari model Bayesian State-Space.",
        ("Quali",),
    ),
    "total_quali_mu__rel_to_best": FeatureDescriptor(
        "Quali Pace Rating vs Leader",
        "Selisih rating kecepatan kualifikasi pembalap+mobil dibanding kandidat tercepat di grid.",
        ("Quali",),
    ),
    "total_quali_mu_zscore": FeatureDescriptor(
        "Combined Quali Rating (Z-Score)",
        "Rating kecepatan kualifikasi gabungan yang distandarisasi terhadap seluruh grid.",
        ("Quali", "Z-Score"),
    ),
    "total_quali_sigma": FeatureDescriptor(
        "Combined Quali Uncertainty (sigma)",
        "Tingkat ketidakpastian gabungan pada estimasi kecepatan kualifikasi.",
        ("Quali", "sigma"),
    ),
    "car_race_mu": FeatureDescriptor(
        "Constructor Race Pace Rating",
        "Estimasi murni kekuatan kecepatan balapan mobil konstruktor, terpisah dari skill pembalap.",
    ),
    "car_race_mu__rel_to_best": FeatureDescriptor(
        "Constructor Race Pace vs Leader",
        "Selisih kecepatan balapan mobil konstruktor dibanding mobil tercepat di grid.",
    ),
    "car_race_mu_zscore": FeatureDescriptor(
        "Constructor Race Rating (Z-Score)",
        "Rating kekuatan balapan mobil konstruktor yang distandarisasi terhadap grid.",
        ("Z-Score",),
    ),
    "car_race_sigma": FeatureDescriptor(
        "Constructor Race Uncertainty (sigma)",
        "Ketidakpastian kekuatan mobil konstruktor (meningkat saat perubahan regulasi 2022, 2026, dan 2027).",
        ("sigma",),
    ),
    "car_quali_mu": FeatureDescriptor(
        "Constructor Quali Pace Rating",
        "Estimasi murni kecepatan kualifikasi satu lap mobil konstruktor.",
        ("Quali",),
    ),
    "car_quali_mu__rel_to_best": FeatureDescriptor(
        "Constructor Quali Pace vs Leader",
        "Selisih kecepatan kualifikasi mobil konstruktor dibanding mobil tercepat di grid.",
        ("Quali",),
    ),
    "car_quali_mu_zscore": FeatureDescriptor(
        "Constructor Quali Rating (Z-Score)",
        "Rating kecepatan kualifikasi mobil konstruktor terstandarisasi.",
        ("Quali", "Z-Score"),
    ),
    "car_quali_sigma": FeatureDescriptor(
        "Constructor Quali Uncertainty (sigma)",
        "Ketidakpastian kecepatan kualifikasi mobil konstruktor.",
        ("Quali", "sigma"),
    ),
    "driver_race_mu": FeatureDescriptor(
        "Driver Race Skill Rating",
        "Estimasi murni kemampuan kecepatan balapan pembalap, terpisah dari performa mobil.",
    ),
    "driver_race_mu__rel_to_best": FeatureDescriptor(
        "Driver Race Skill vs Leader",
        "Selisih kemampuan balapan murni pembalap dibanding pembalap terbaik di grid.",
    ),
    "driver_race_sigma": FeatureDescriptor(
        "Driver Race Uncertainty (sigma)",
        "Ketidakpastian estimasi skill balapan pembalap (lebih tinggi untuk rookie).",
        ("sigma",),
    ),
    "driver_quali_mu": FeatureDescriptor(
        "Driver Quali Skill Rating",
        "Estimasi murni kecepatan satu lap kualifikasi pembalap, terpisah dari mobil.",
        ("Quali",),
    ),
    "driver_quali_mu__rel_to_best": FeatureDescriptor(
        "Driver Quali Skill vs Leader",
        "Selisih skill kualifikasi murni pembalap dibanding pembalap terbaik di grid.",
        ("Quali",),
    ),
    "driver_quali_sigma": FeatureDescriptor(
        "Driver Quali Uncertainty (sigma)",
        "Ketidakpastian estimasi skill kualifikasi pembalap.",
        ("Quali", "sigma"),
    ),
    # Rolling Recent Form & Career
    "driver_ewma_quali_5": FeatureDescriptor(
        "Recent Quali Form (5-Race EWMA)",
        "Rata-rata berbobot posisi kualifikasi pembalap dalam 5 seri terakhir.",
        ("Quali", "EWMA"),
    ),
    "driver_ewma_quali_3": FeatureDescriptor(
        "Recent Quali Form (3-Race EWMA)",
        "Rata-rata berbobot posisi kualifikasi pembalap dalam 3 seri terakhir.",
        ("Quali", "EWMA"),
    ),
    "driver_ewma_finish_5": FeatureDescriptor(
        "Recent Race Form (5-Race EWMA)",
        "Rata-rata berbobot posisi finis balapan pembalap dalam 5 seri terakhir.",
        ("EWMA",),
    ),
    "driver_ewma_finish_3": FeatureDescriptor(
        "Recent Race Form (3-Race EWMA)",
        "Rata-rata berbobot posisi finis balapan pembalap dalam 3 seri terakhir.",
        ("EWMA",),
    ),
    "driver_career_starts": FeatureDescriptor(
        "Driver Experience (Career Starts)",
        "Jumlah total start Grand Prix historis pembalap sebelum seri berjalan.",
    ),
    "driver_circuit_affinity_eb": FeatureDescriptor(
        "Driver Circuit Affinity (EB)",
        "Kecenderungan performa historis pembalap pada sirkuit spesifik ini dibanding rata-ratanya.",
        ("EB",),
    ),
    "team_circuit_affinity_eb": FeatureDescriptor(
        "Constructor Circuit Affinity (EB)",
        "Kecenderungan performa historis konstruktor pada sirkuit spesifik ini.",
        ("EB",),
    ),
    "driver_wet_skill_delta": FeatureDescriptor(
        "Driver Wet-Track Skill Delta",
        "Keunggulan atau penurunan performa historis pembalap pada lintasan basah dibanding kering.",
    ),
    # Reliability & Circuit Risk
    "team_mech_dnf_rate_eb": FeatureDescriptor(
        "Constructor Mechanical DNF Rate (EB)",
        "Probabilitas historis gagal finis akibat masalah mekanis pada mobil tim.",
        ("DNF", "EB"),
    ),
    "driver_incident_dnf_rate_eb": FeatureDescriptor(
        "Driver Incident DNF Rate (EB)",
        "Probabilitas historis gagal finis akibat insiden atau tabrakan pembalap.",
        ("DNF", "EB"),
    ),
    "driver_overall_dnf_rate_eb": FeatureDescriptor(
        "Overall DNF Risk Rate (EB)",
        "Gabungan probabilitas gagal finis (mekanis dan insiden) pembalap+mobil.",
        ("DNF", "EB"),
    ),
    "circuit_sc_rate_eb": FeatureDescriptor(
        "Circuit Safety Car Rate (EB)",
        "Tingkat historis kemunculan Safety Car pada sirkuit ini.",
        ("SC", "EB"),
    ),
    # Weekend Practice & Telemetry Features
    "best_quali_sim_gap_pct": FeatureDescriptor(
        "FP Quali-Sim Pace Gap (%)",
        "Jarak waktu lap tunggal tercepat di sesi latihan bebas terhadap pembalap tercepat (%).",
        ("FP", "Quali-Sim"),
    ),
    "best_quali_sim_gap_pct__rel_to_best": FeatureDescriptor(
        "FP Quali-Sim Gap vs Leader (%)",
        "Selisih jarak lap Quali-Sim terhadap pembalap tercepat pada akhir pekan berjalan.",
        ("FP", "Quali-Sim"),
    ),
    "best_quali_sim_zscore": FeatureDescriptor(
        "FP Quali-Sim Pace (Z-Score)",
        "Kecepatan lap tunggal latihan bebas yang distandarisasi terhadap seluruh grid.",
        ("FP", "Quali-Sim", "Z-Score"),
    ),
    "best_quali_sim_teammate_delta_pct": FeatureDescriptor(
        "FP Quali-Sim Delta vs Teammate (%)",
        "Selisih kecepatan lap Quali-Sim pembalap dibanding rekan setimnya di mobil yang sama.",
        ("FP", "Quali-Sim"),
    ),
    "long_run_pace_gap_pct": FeatureDescriptor(
        "FP Long-Run Race Pace Gap (%)",
        "Jarak kecepatan simulasi balapan (stint panjang terkoreksi bahan bakar) terhadap tercepat (%).",
        ("FP",),
    ),
    "long_run_pace_gap_pct__rel_to_best": FeatureDescriptor(
        "FP Long-Run Pace vs Leader (%)",
        "Selisih pace simulasi balapan terkoreksi bahan bakar terhadap pemimpin sesi.",
        ("FP",),
    ),
    "long_run_pace_zscore": FeatureDescriptor(
        "FP Long-Run Pace (Z-Score)",
        "Kecepatan simulasi balapan sesi latihan bebas yang distandarisasi terhadap grid.",
        ("FP", "Z-Score"),
    ),
    "tyre_deg_slope_s_per_lap": FeatureDescriptor(
        "Tyre Degradation Slope (s/lap)",
        "Laju penurunan performa ban per putaran pada stint panjang latihan bebas (detik/lap).",
    ),
    "speed_st_zscore": FeatureDescriptor(
        "Straight-Line Speed Trap (Z-Score)",
        "Kecepatan puncak lintasan lurus (speed trap) relatif terhadap rata-rata grid.",
        ("Z-Score",),
    ),
    "straight_to_corner_zscore": FeatureDescriptor(
        "Straight-to-Corner Balance (Z-Score)",
        "Rasio kecepatan lurus terhadap kecepatan tikungan (profil drag vs downforce mobil).",
        ("Z-Score",),
    ),
    "n_practice_laps_completed": FeatureDescriptor(
        "Practice Laps Completed",
        "Jumlah total putaran latihan bebas yang diselesaikan pembalap pada akhir pekan ini.",
    ),
    "n_clean_laps_completed": FeatureDescriptor(
        "Clean Representative Laps",
        "Jumlah putaran bersih (tanpa traffic, pit, atau bendera kuning) yang tercatat.",
    ),
    "driver_missed_fp1_rookie": FeatureDescriptor(
        "Missed FP1 (Rookie Quota)",
        "Penanda apakah pembalap reguler melewatkan FP1 karena sesi wajib pembalap rookie.",
        ("FP",),
    ),
    # Qualifying & Starting Grid Features
    "grid_position": FeatureDescriptor(
        "Starting Grid Position",
        "Posisi start resmi pada garis awal balapan (termasuk penalti grid jika ada).",
    ),
    "grid_position__rel_to_best": FeatureDescriptor(
        "Starting Grid Offset from Pole",
        "Selisih posisi start pembalap terhadap peraih Pole Position (0 berarti start P1).",
    ),
    "unified_grid_position": FeatureDescriptor(
        "Starting Grid Position",
        "Posisi start resmi pada garis awal balapan (Main Race maupun Sprint Race).",
    ),
    "sprint_grid_position": FeatureDescriptor(
        "Sprint Starting Grid Position",
        "Posisi start resmi pada balapan Sprint.",
    ),
    "sprint_grid_position__rel_to_best": FeatureDescriptor(
        "Sprint Grid Offset from Pole",
        "Selisih posisi start Sprint terhadap peraih Sprint Pole.",
    ),
    "quali_position": FeatureDescriptor(
        "Qualifying Result Position",
        "Posisi finis murni sesi kualifikasi sebelum penalti grid diterapkan.",
    ),
    "unified_quali_position": FeatureDescriptor(
        "Qualifying Result Position",
        "Posisi finis murni sesi kualifikasi (Main Q atau Sprint Qualifying).",
    ),
    "sq_position": FeatureDescriptor(
        "Sprint Qualifying Position",
        "Posisi finis murni sesi Sprint Qualifying.",
        ("SQ",),
    ),
    "q_gap_to_pole_pct": FeatureDescriptor(
        "Qualifying Gap to Pole (%)",
        "Jarak waktu kualifikasi terhadap peraih Pole Position dalam persen (%).",
    ),
    "q_gap_to_pole_pct__rel_to_best": FeatureDescriptor(
        "Quali Gap to Pole vs Leader (%)",
        "Selisih jarak waktu kualifikasi terhadap waktu tercepat di sesi.",
        ("Quali",),
    ),
    "unified_quali_gap_pct": FeatureDescriptor(
        "Qualifying Gap to Pole (%)",
        "Jarak waktu kualifikasi terhadap peraih Pole pada sesi terkait (%).",
    ),
    "sq_gap_to_pole_pct": FeatureDescriptor(
        "Sprint Quali Gap to Pole (%)",
        "Jarak waktu Sprint Qualifying terhadap peraih Sprint Pole (%).",
        ("Quali",),
    ),
    "q_teammate_delta_pct": FeatureDescriptor(
        "Quali Delta vs Teammate (%)",
        "Selisih waktu kualifikasi pembalap dibanding rekan setimnya (%).",
        ("Quali",),
    ),
    "reached_q3": FeatureDescriptor(
        "Reached Q3 Final Shootout",
        "Penanda lolos ke sesi kualifikasi akhir (Q3, 10 besar tercepat).",
    ),
    "reached_sq3": FeatureDescriptor(
        "Reached SQ3 Final Shootout",
        "Penanda lolos ke sesi Sprint Qualifying akhir (SQ3).",
        ("SQ",),
    ),
    "grid_penalty_places": FeatureDescriptor(
        "Grid Penalty Places Applied",
        "Jumlah posisi mundur start akibat penalti Power Unit, gearbox, atau steward.",
    ),
    "grid_x_overtaking_diff": FeatureDescriptor(
        "Grid x Circuit Overtaking Difficulty",
        "Interaksi posisi start dengan tingkat kesulitan menyalip sirkuit (semakin menentukan di sirkuit sempit).",
    ),
    "grid_x_overtaking_x_wet": FeatureDescriptor(
        "Grid x Overtaking x Wet Track",
        "Interaksi posisi start, tingkat kesulitan menyalip, dan kondisi lintasan basah.",
    ),
    "quali_vs_bayesian_surprise_pct": FeatureDescriptor(
        "Quali vs Prior Rating Surprise (%)",
        "Perbedaan kecepatan kualifikasi aktual akhir pekan ini dibanding ekspektasi rating Bayesian sebelumnya.",
        ("Quali",),
    ),
    "sprint_finish_position": FeatureDescriptor(
        "Sprint Race Finish Position",
        "Posisi finis pembalap pada Sprint Race (tersedia sebelum Main Qualifying).",
    ),
    "sprint_race_pace_gap_pct": FeatureDescriptor(
        "Sprint Race Pace Gap (%)",
        "Jarak kecepatan rata-rata balapan Sprint terhadap pemimpin balapan (%).",
    ),
    # Context & Track
    "overtaking_difficulty_score": FeatureDescriptor(
        "Circuit Overtaking Difficulty",
        "Skor kesulitan menyalip sirkuit pada skala 1 (mudah) hingga 5 (sangat sulit seperti Monaco).",
    ),
    "lap_length_km": FeatureDescriptor(
        "Circuit Lap Length (km)",
        "Panjang satu putaran sirkuit dalam kilometer.",
    ),
    "latest_track_temp": FeatureDescriptor(
        "Track Surface Temperature (C)",
        "Suhu permukaan aspal lintasan pada sesi terakhir (derajat Celcius).",
    ),
    "latest_air_temp": FeatureDescriptor(
        "Ambient Air Temperature (C)",
        "Suhu udara ambien lintasan pada sesi terakhir (derajat Celcius).",
    ),
    "any_wet_weekend_session": FeatureDescriptor(
        "Wet Track Condition Flag",
        "Penanda apakah lintasan mengalami hujan/basah pada sesi akhir pekan berjalan.",
    ),
    "is_sprint_weekend": FeatureDescriptor(
        "Sprint Weekend Format Flag",
        "Penanda akhir pekan berformat Sprint (1 sesi latihan bebas + Split Parc Ferme).",
    ),
    "is_sprint_session": FeatureDescriptor(
        "Sprint Session Target Flag",
        "Penanda target prediksi sesi Sprint pada model transfer gabungan Main+Sprint.",
    ),
    "round_of_season": FeatureDescriptor(
        "Season Round Number",
        "Nomor seri balapan dalam kalender musim berjalan.",
    ),
    "n_drivers_in_session": FeatureDescriptor(
        "Grid Size (Cars in Session)",
        "Jumlah mobil aktif pada grid sesi (20 mobil pada 2018 sampai 2025, 22 mobil pada 2026 sampai 2027).",
    ),
    "circuit_type": FeatureDescriptor(
        "Circuit Type (Street / Permanent)",
        "Kategori lintasan apakah sirkuit jalan raya (street) atau permanen.",
    ),
    "power_vs_downforce": FeatureDescriptor(
        "Circuit Aero / Power Profile",
        "Karakteristik dominan sirkuit (power, balanced, atau high downforce).",
    ),
}


def format_feature_label(raw_name: str) -> str:
    """Convert a raw feature column name into a formal, human-readable label."""
    if raw_name in FEATURE_DESCRIPTORS:
        return FEATURE_DESCRIPTORS[raw_name].label

    # Handle dynamic relative suffix for any unmapped column cleanly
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

    # Fallback: readable title case with clean units
    tokens = base.replace("_pct", " (%)").replace("_sec", " (s)").replace("_eb", " (EB)").split("_")
    upper_keep = {"ewma", "dnf", "sc", "fp1", "fp2", "fp3", "q1", "q2", "q3", "sq", "sq3", "pu", "eb"}
    pretty = " ".join(t.upper() if t.lower() in upper_keep else t.capitalize() for t in tokens if t)
    return f"{pretty}{suffix}"


def get_feature_definition(raw_name: str) -> str:
    """Return plain-language definition for a feature column."""
    if raw_name in FEATURE_DESCRIPTORS:
        return FEATURE_DESCRIPTORS[raw_name].definition
    base = raw_name.replace("__rel_to_best", "").replace("__session_z", "")
    if base in FEATURE_DESCRIPTORS:
        extra = " (diukur relatif terhadap pemimpin sesi)" if "__rel_to_best" in raw_name else ""
        return f"{FEATURE_DESCRIPTORS[base].definition.rstrip('.')}{extra}."
    return f"Parameter model: {format_feature_label(raw_name)}."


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
    """Build a compact single/two-line footnote explaining shortened terms in a chart."""
    items = collect_abbreviations(raw_names)[:max_items]
    if not items:
        return ""
    parts = [f"{abbr}: {defn}" for abbr, defn in items]
    return "Keterangan singkatan: " + "; ".join(parts) + "."
