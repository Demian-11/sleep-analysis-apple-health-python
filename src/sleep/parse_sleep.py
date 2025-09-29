# src/sleep/parse_sleep.py
"""
Lee el export.xml de Apple Health y produce:
- data/processed/sleep_segments.csv : cada tramo de sueño (inicio, fin, etapa, duración)
- data/processed/sleep_nights.csv   : resumen por noche (horas por etapa y total)

Ejemplos de uso:
  # Usar últimos 6 meses (default)
  python src/sleep/parse_sleep.py --xml "Data/apple_health_export 2/export.xml"

  # Especificar ventana: últimos 4 meses
  python src/sleep/parse_sleep.py --xml "Data/apple_health_export 2/export.xml" --last-months 4

  # Especificar fechas exactas
  python src/sleep/parse_sleep.py --xml "Data/apple_health_export 2/export.xml" --start 2025-06-01 --end 2025-09-30

  # Además generar gráfica
  python src/sleep/parse_sleep.py --xml "Data/apple_health_export 2/export.xml" --last-months 6 --plot
"""

from pathlib import Path
import argparse
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta
import pandas as pd

# Sólo importamos matplotlib si el usuario pide --plot (evita dependencia innecesaria)
try:
    import matplotlib.pyplot as plt  # noqa: F401
    _HAS_MPL = True
except Exception:
    _HAS_MPL = False

# --------- Utilidades ---------
def parse_apple_date(s: str) -> datetime:
    """Fechas tipo: 'YYYY-MM-DD HH:MM:SS -0700' (incluye zona horaria con %z)."""
    return datetime.strptime(s, "%Y-%m-%d %H:%M:%S %z")

def stage_from_value(v: str) -> str:
    """Mapea valores de Apple a nombres legibles; soporta formatos viejos y nuevos."""
    mapping = {
        "HKCategoryValueSleepAnalysisInBed": "in_bed",
        "HKCategoryValueSleepAnalysisAwake": "awake",
        "HKCategoryValueSleepAnalysisAsleep": "asleep",
        "HKCategoryValueSleepAnalysisAsleepUnspecified": "asleep",
        "HKCategoryValueSleepAnalysisAsleepCore": "asleep_core",
        "HKCategoryValueSleepAnalysisAsleepDeep": "asleep_deep",
        "HKCategoryValueSleepAnalysisAsleepREM": "asleep_rem",
    }
    return mapping.get(v, v)

def anchor_night(end_dt: datetime) -> datetime.date:
    """Ancla la noche al día biológico (~3am)."""
    return (end_dt - timedelta(hours=3)).date()

# --------- Proceso principal ---------
def main(xml_path: Path, out_dir: Path, start: str | None, end: str | None, last_months: int, plot: bool):
    out_dir.mkdir(parents=True, exist_ok=True)
    reports_dir = Path("reports/figures")
    if plot:
        reports_dir.mkdir(parents=True, exist_ok=True)

    segments = []

    print(f"[INFO] Leyendo XML: {xml_path}")
    # iterparse = lee el XML en streaming (memoria eficiente)
    for _, elem in ET.iterparse(xml_path, events=("end",)):
        if elem.tag != "Record":
            continue
        if elem.attrib.get("type") != "HKCategoryTypeIdentifierSleepAnalysis":
            continue

        value = elem.attrib.get("value")
        stage = stage_from_value(value)

        start_s = elem.attrib.get("startDate")
        end_s = elem.attrib.get("endDate")
        src = elem.attrib.get("sourceName", "")

        # Parse a datetime con tz; guardamos ISO para no perder info
        sdt = parse_apple_date(start_s)
        edt = parse_apple_date(end_s)
        dur_h = (edt - sdt).total_seconds() / 3600.0

        night = anchor_night(edt)

        segments.append({
            "source": src,
            "stage": stage,
            "start": sdt.isoformat(),
            "end": edt.isoformat(),
            "duration_hours": round(dur_h, 4),
            "night_date": night.isoformat(),
        })

        elem.clear()  # libera memoria

    if not segments:
        print("[WARN] No encontré registros de sueño. ¿Es el XML correcto?")
        return

    # ---- Guardar tramos (granular) ----
    seg_df = pd.DataFrame(segments)
    seg_path = out_dir / "sleep_segments.csv"
    seg_df.to_csv(seg_path, index=False)
    print(f"[OK] Guardado: {seg_path} (filas={len(seg_df):,})")

    # ---- Agregar por noche ----
    piv = seg_df.pivot_table(
        index="night_date",
        columns="stage",
        values="duration_hours",
        aggfunc="sum",
        fill_value=0.0,
    ).reset_index()

    # Totales útiles
    stage_cols = [c for c in piv.columns if c not in ("night_date",)]
    piv["asleep_total"] = piv.filter(regex=r"^asleep").sum(axis=1)
    piv["awake_total"] = piv.get("awake", 0.0)
    piv["in_bed_total"] = piv.get("in_bed", 0.0)
    piv["total_recorded"] = piv[stage_cols].sum(axis=1)

    # ---- Conversión a fecha y filtro temporal ----
    piv["night_date"] = pd.to_datetime(piv["night_date"])

    # Determinar ventana de análisis
    if start or end:
        start_dt = pd.to_datetime(start) if start else None
        end_dt = pd.to_datetime(end) if end else None
    else:
        # últimos N meses respecto a hoy
        end_dt = pd.Timestamp.today().normalize()
        start_dt = (end_dt - pd.DateOffset(months=last_months)).replace(day=1)

    # Aplicar filtro
    mask = True
    if start_dt is not None:
        mask &= piv["night_date"] >= start_dt
    if end_dt is not None:
        # incluir todo el mes de end_dt si diste una fecha del mes
        month_end = pd.to_datetime(end_dt).to_period("M").end_time  # <-- eliminé .to_timestamp()
        mask &= piv["night_date"] <= month_end

    piv_f = piv.loc[mask].copy()

    nights_path = out_dir / "sleep_nights.csv"
    piv_f.to_csv(nights_path, index=False)
    print(f"[OK] Guardado: {nights_path} (noches={len(piv_f):,})")

    # ---- Resumen mensual en la ventana ----
    month_avg = (
        piv_f
        .assign(month=piv_f["night_date"].dt.to_period("M"))
        .groupby("month")[["asleep_total"]]
        .mean()
        .rename(columns={"asleep_total": "avg_hours_asleep"})
    )
    print("\nPromedio de horas dormidas por mes (ventana seleccionada):")
    print(month_avg.round(2))

    # ---- Gráfica opcional ----
    if plot:
        if not _HAS_MPL:
            print("[WARN] matplotlib no está instalado. Ejecuta: pip install matplotlib")
        else:
            plt.figure(figsize=(8, 4))
            x = month_avg.index.astype(str)
            y = month_avg["avg_hours_asleep"].values
            plt.bar(x, y)
            plt.ylabel("Avg hours asleep")
            plt.title("Average Sleep per Month (selected window)")
            plt.tight_layout()
            out_png = reports_dir / "avg_sleep_last_window.png"
            plt.savefig(out_png, dpi=180)
            plt.close()
            print(f"[OK] Figura: {out_png}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--xml", type=str, required=True, help="Ruta al export.xml")
    ap.add_argument("--out", type=str, default="data/processed", help="Directorio de salida")
    ap.add_argument("--start", type=str, default=None, help="YYYY-MM-DD (inicio de la ventana)")
    ap.add_argument("--end", type=str, default=None, help="YYYY-MM-DD (fin de la ventana)")
    ap.add_argument("--last-months", type=int, default=6, help="Ventana relativa en meses (si no se usan start/end)")
    ap.add_argument("--plot", action="store_true", help="Guardar gráfica de promedio mensual en la ventana")
    args = ap.parse_args()

    main(Path(args.xml), Path(args.out), args.start, args.end, args.last_months, args.plot)