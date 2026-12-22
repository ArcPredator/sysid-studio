"""Shared engineering typography helpers: clean channel labels, physical units, Greek symbols, and Typst math."""

from __future__ import annotations

import re

# Known CSV column -> (Human label, Clean physical unit)
CHANNEL_METADATA: dict[str, tuple[str, str]] = {
    "speed_rpm": ("Speed", "rpm"),
    "n_rpm": ("Speed", "rpm"),
    "omega_rad_s": ("Angular velocity", "rad/s"),
    "current_A": ("Current", "A"),
    "i_A": ("Current", "A"),
    "voltage_V": ("Voltage", "V"),
    "voltage_out_V": ("Output voltage", "V"),
    "u_V": ("Voltage", "V"),
    "power_W": ("Power", "W"),
    "temp_C": ("Temperature", "°C"),
    "position_mm": ("Position", "mm"),
    "velocity_m_s": ("Velocity", "m/s"),
    "load_torque_Nm": ("Load torque", "N·m"),
    "load_torque_mNm": ("Load torque", "mN·m"),
    "force_N": ("Force", "N"),
    "torque_Nm": ("Torque", "N·m"),
    "heater_voltage_V": ("Heater voltage", "V"),
    "outlet_temp_V": ("Outlet temp. sensor", "V"),
}

# ASCII parameter symbol -> Unicode display symbol (for CLI, audit text, and tooltips)
SYMBOL_UNICODE: dict[str, str] = {
    "K": "K",
    "tau": "τ",
    "y_0": "y₀",
    "z_0": "z₀",
    "T_d": "T_d",
    "omega_n": "ωₙ",
    "zeta": "ζ",
    "R": "R",
    "L": "L",
    "k_t": "kₜ",
    "J": "J",
    "b": "b",
}

# ASCII parameter symbol -> Typst math markup (rendered inside $...$)
SYMBOL_TYPST_MATH: dict[str, str] = {
    "K": "$K$",
    "tau": "$tau$",
    "y_0": "$y_0$",
    "z_0": "$z_0$",
    "T_d": "$T_d$",
    "omega_n": "$omega_n$",
    "zeta": "$zeta$",
    "R": "$R$",
    "L": "$L$",
    "k_t": "$k_t$",
    "J": "$J$",
    "b": "$b$",
}


def parse_channel_meta(col_name: str, fallback_unit: str = "") -> tuple[str, str]:
    """Return (clean_name, clean_unit) for a CSV column name without duplicating units."""
    if col_name in CHANNEL_METADATA:
        return CHANNEL_METADATA[col_name]

    # Try stripping trailing _{unit} suffix like pressure_bar -> ("Pressure", "bar")
    if fallback_unit and fallback_unit != col_name:
        suffix = f"_{fallback_unit}"
        if col_name.endswith(suffix):
            base = col_name[: -len(suffix)].replace("_", " ").strip().capitalize()
            return base or col_name, format_unit_unicode(fallback_unit)

    parts = col_name.split("_")
    if len(parts) >= 2 and len(parts[-1]) <= 4:
        base = " ".join(parts[:-1]).capitalize()
        unit = format_unit_unicode(parts[-1])
        return base, unit

    clean_name = col_name.replace("_", " ").capitalize()
    clean_unit = "" if fallback_unit == col_name else format_unit_unicode(fallback_unit)
    return clean_name, clean_unit


def format_axis_label(col_name: str, fallback_unit: str = "") -> str:
    """Format a Matplotlib axis label like 'Current (A)' or 'Temperature (°C)' without duplication."""
    name, unit = parse_channel_meta(col_name, fallback_unit)
    return f"{name} ({unit})" if unit else name


def format_residual_axis_label(col_name: str, fallback_unit: str = "") -> str:
    """Format a clean residual y-axis label like 'Residual (rpm)' or 'Residual (°C)'."""
    name, unit = parse_channel_meta(col_name, fallback_unit)
    return f"Residual ({unit})" if unit else f"Residual ({name})"


def infer_ratio_unit(y_col: str, u_col: str) -> str:
    """Infer clean physical DC-gain unit such as '°C/W' or 'mm/V' from output/input columns."""
    _, y_unit = parse_channel_meta(y_col)
    _, u_unit = parse_channel_meta(u_col)
    if y_unit and u_unit:
        return f"{y_unit}/{u_unit}"
    return f"{y_col}/{u_col}"


def infer_output_unit(y_col: str) -> str:
    """Infer clean output unit such as '°C' or 'mm' from an output column name."""
    _, y_unit = parse_channel_meta(y_col)
    return y_unit or y_col


def symbol_unicode(sym: str) -> str:
    """Convert internal ASCII parameter symbol to crisp Unicode (e.g. 'omega_n' -> 'ωₙ')."""
    return SYMBOL_UNICODE.get(sym, sym)


def symbol_typst(sym: str) -> str:
    """Convert internal ASCII parameter symbol to crisp Typst math (e.g. 'omega_n' -> '$omega_n$')."""
    if sym in SYMBOL_TYPST_MATH:
        return SYMBOL_TYPST_MATH[sym]
    escaped = str(sym).replace("\\", "\\\\").replace('"', '\\"')
    return f'#raw("{escaped}")'


def format_unit_unicode(unit: str) -> str:
    """Format physical units cleanly in Unicode (Ω, ·, ², ³, °C, µ)."""
    if not unit or unit == "-":
        return "—"
    u = unit
    u = u.replace("mNm", "mN·m")
    u = u.replace("Ohm", "Ω")
    u = u.replace("g*cm^2", "g·cm²")
    u = u.replace("kg*m^2", "kg·m²")
    u = u.replace("N*m*s/rad", "N·m·s/rad")
    u = u.replace("*", "·")
    u = u.replace("^2", "²").replace("^3", "³").replace("^-1", "⁻¹")
    return u


def format_unit_typst(unit: str) -> str:
    """Format physical units in crisp Typst markup with full injection-safe escaping and true superscripts."""
    if not unit or unit == "-":
        return "—"
    u = format_unit_unicode(unit)
    # Normalize newlines and protect intentional superscripts with sentinels BEFORE escaping all Typst specials
    u = re.sub(r"[\r\n]+", " ", u)
    u = u.replace("²", "\x00SUP2\x00").replace("³", "\x00SUP3\x00").replace("⁻¹", "\x00SUPM1\x00")
    for ch in ("\\", "#", "$", "@", "[", "]", "<", ">", "*", "_", "`", "/"):
        u = u.replace(ch, f"\\{ch}")
    u = u.replace("\x00SUP2\x00", "#super[2]").replace("\x00SUP3\x00", "#super[3]").replace("\x00SUPM1\x00", "#super[−1]")
    return u
