# src/sleep/analyze_sleep.py
"""
Analiza el sueño por noches:
- Limpieza básica
- Etiquetas: 'school' vs 'vacation' (aprox. meses)
- Score de calidad usando etapas (REM / Deep / Core)
- Figuras: cantidad vs calidad por grupo, scatter horas vs score
Guarda:
- data/processed/sleep_clean.csv
- reports/figures/{qty_by_group.png, quality_by_group.png, qty_vs_quality_scatter.png}
"""

from pathlib import Path
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"
FIGS = ROOT / "reports" / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

def load_data():
    nights = pd.read_csv(PROC / "sleep_nights.csv", parse_dates=["night_date"])
    # Puede que no existan todas las columnas; las creamos si faltan
    for c in ["asleep_core", "asleep_deep", "asleep_rem", "in_bed_total", "awake_total"]:
        if c not in nights.columns:
            nights[c] = 0.0
    return nights

def basic_clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # 1) descartar noches con 0 registro
    df = df[df["asleep_total"] > 0]
    # 2) umbrales razonables (ajústalos si quieres)
    df = df[(df["asleep_total"] >= 3.0) & (df["asleep_total"] <= 12.0)]
    # 3) eficiencia (si hay in_bed)
    df["sleep_efficiency"] = np.where(
        df["in_bed_total"] > 0, df["asleep_total"] / df["in_bed_total"], np.nan
    )
    return df

def tag_school_vacation(df: pd.DataFrame) -> pd.DataFrame:
    """Etiqueta simple por mes (ajústalo cuando tengas calendario real)."""
    m = df["night_date"].dt.month
    # ejemplo: mar-may + sep = school; jun-ago = vacation (ajústalo a tu realidad)
    cond_school = m.isin([3,4,5,9])
    cond_vac   = m.isin([6,7,8])
    df["period"] = np.where(cond_school, "school",
                      np.where(cond_vac, "vacation", "other"))
    return df

def quality_score(df: pd.DataFrame) -> pd.DataFrame:
    """
    Score de 0 a 100 ponderando etapas:
      - deep: 0.5, rem: 0.3, core: 0.2 (suma 1.0)
      - penalización por awake: 0.3 h por h despierto en cama
      - normalizamos contra 8h objetivo
    Puedes ajustar pesos/objetivos a tus preferencias.
    """
    w_deep, w_rem, w_core = 0.5, 0.3, 0.2
    penalty_awake = 0.3     # penalización por hora awake
    target_hours = 8.0

    raw = (
        w_deep * df["asleep_deep"] +
        w_rem  * df["asleep_rem"]  +
        w_core * df["asleep_core"] -
        penalty_awake * df["awake_total"]
    )
    # normaliza a 0-100
    df["quality_score"] = (raw / target_hours).clip(lower=0) * 100.0
    return df

def plot_qty_by_group(df: pd.DataFrame):
    g = df[df["period"].isin(["school","vacation"])].groupby("period")["asleep_total"].mean()
    x = g.index.tolist(); y = g.values
    plt.figure(figsize=(6,4))
    plt.bar(x, y)
    plt.ylabel("Avg hours asleep")
    plt.title("Average Sleep — School vs Vacation")
    plt.tight_layout()
    out = FIGS / "qty_by_group.png"
    plt.savefig(out, dpi=180); plt.close()
    print(f"[OK] Figura: {out}")

def plot_quality_by_group(df: pd.DataFrame):
    g = df[df["period"].isin(["school","vacation"])].groupby("period")["quality_score"].mean()
    x = g.index.tolist(); y = g.values
    plt.figure(figsize=(6,4))
    plt.bar(x, y)
    plt.ylabel("Quality score (0–100)")
    plt.title("Sleep Quality — School vs Vacation")
    plt.tight_layout()
    out = FIGS / "quality_by_group.png"
    plt.savefig(out, dpi=180); plt.close()
    print(f"[OK] Figura: {out}")

def plot_qty_vs_quality(df: pd.DataFrame):
    plt.figure(figsize=(6,5))
    colors = df["period"].map({"school":"tab:blue","vacation":"tab:orange"}).fillna("gray")
    plt.scatter(df["asleep_total"], df["quality_score"], alpha=0.7, c=colors)
    # recta de tendencia simple
    z = np.polyfit(df["asleep_total"], df["quality_score"], 1)
    xx = np.linspace(df["asleep_total"].min(), df["asleep_total"].max(), 50)
    yy = z[0]*xx + z[1]
    plt.plot(xx, yy)
    plt.xlabel("Hours asleep (per night)")
    plt.ylabel("Quality score (0–100)")
    plt.title("Quantity vs Quality (colored by period)")
    plt.tight_layout()
    out = FIGS / "qty_vs_quality_scatter.png"
    plt.savefig(out, dpi=180); plt.close()
    print(f"[OK] Figura: {out}")

def main():
    df = load_data()
    df = basic_clean(df)
    df = tag_school_vacation(df)
    df = quality_score(df)

    # Guardar limpio
    out_csv = PROC / "sleep_clean.csv"
    df.to_csv(out_csv, index=False)
    print(f"[OK] Guardado: {out_csv} (noches={len(df):,})")

    # Métricas rápidas
    summary = (
        df[df["period"].isin(["school","vacation"])]
        .groupby("period")[["asleep_total","quality_score","sleep_efficiency"]]
        .mean()
        .round(2)
    )
    print("\nPromedios por periodo (school vs vacation):")
    print(summary)

    # Gráficas
    plot_qty_by_group(df)
    plot_quality_by_group(df)
    plot_qty_vs_quality(df)

if __name__ == "__main__":
    main()