
import pandas as pd
from pathlib import Path

base_dir = Path(__file__).resolve().parent

df = pd.read_csv(base_dir / "scan_results.csv")

# Claves de asociación con la precisión de los nombres de directorio
df["key"] = (
    df["Q_ini"].map(lambda x: f"{x:.4e}")
    + "_"
    + df["phi_ini"].map(lambda x: f"{x:.5f}")
)

N_infl_results = []

for folder in base_dir.glob("Qini_*_phiini_*"):

    bg_file = folder / "bg.dat"

    if not bg_file.is_file():
        continue

    name = folder.name

    key = (
        name.split("Qini_")[1]
        .replace("_phiini_", "_")
    )

    bg = pd.read_csv(bg_file)

    N_final = bg.iloc[-1, 0]

    N_infl_results.append({
        "key": key,
        "N_final": N_final
    })

df_bg = pd.DataFrame(N_infl_results)

# Asociar mediante claves formateadas
df = df.merge(
    df_bg,
    on="key",
    how="left"
)

# Duración desde el pivote
df["N_infl"] = df["N_final"] - df["Npivot"]

# Eliminar clave auxiliar
df.drop(columns=["key"], inplace=True)

# Guardar resultados
output_file = base_dir / "scan_results_with_N.csv"
df.to_csv(output_file, index=False)

# Diagnóstico
print("\n--- RESUMEN ---")
print(f"Soluciones en scan_results.csv: {len(df)}")
print(f"Directorios con bg.dat: {len(df_bg)}")
print(f"Soluciones asociadas: {df['N_final'].notna().sum()}")
print(f"Soluciones con N_infl calculado: {df['N_infl'].notna().sum()}")

print("\n--- PRIMERAS 10 SOLUCIONES ---")
print(
    df[["Q_ini", "phi_ini", "Npivot", "N_final", "N_infl"]]
    .dropna()
    .head(10).to_string(index=False)
)

print("\nCSV actualizado:", output_file)
