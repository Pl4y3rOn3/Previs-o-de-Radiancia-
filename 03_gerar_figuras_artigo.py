from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pymoo.indicators.hv import HV

# ==============================================================================
# CONFIGURAÇÕES E CAMINHOS
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent
PASTA_RESULTADOS = BASE_DIR / "resultados_holdout"
if not (PASTA_RESULTADOS / "todas_execucoes_holdout_consolidadas.csv").exists():
    PASTA_RESULTADOS = BASE_DIR

PASTA_FIGURAS = PASTA_RESULTADOS / "figuras_artigo"
PASTA_FIGURAS.mkdir(parents=True, exist_ok=True)

DPI = 300
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9,
    "figure.dpi": DPI,
    "savefig.dpi": DPI,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

FEATURE_NAMES_EN = {
    "cos_doy": "Day of Year (cos)",
    "sin_doy": "Day of Year (sin)",
    "cos_hora": "Hour of Day (cos)",
    "sin_hora": "Hour of Day (sin)",
    "sin_elevacao_solar": "Solar Elevation (sin)",
    "radiacao_extraterrestre_wm2": "Extraterrestrial Irradiance (G0)",
    "amplitude_termica_horaria": "Hourly Thermal Amplitude",
    "depressao_ponto_orvalho": "Dew-Point Depression",
    "variacao_umidade_horaria": "Hourly Humidity Variation",
    "variacao_pressao_horaria": "Hourly Pressure Variation",
    "temp_bulbo_seco_c": "Dry-Bulb Temperature",
    "temp_max_c": "Hourly Max Temperature",
    "temp_min_c": "Hourly Min Temperature",
    "temp_orvalho_c": "Dew-Point Temperature",
    "temp_orvalho_max_c": "Hourly Max Dew Point",
    "temp_orvalho_min_c": "Hourly Min Dew Point",
    "umid_rel_pct": "Relative Humidity",
    "umid_max_pct": "Hourly Max Humidity",
    "umid_min_pct": "Hourly Min Humidity",
    "pressao_mb": "Atmospheric Pressure",
    "pressao_max_mb": "Hourly Max Pressure",
    "pressao_min_mb": "Hourly Min Pressure",
    "vento_vel_ms": "Wind Speed",
    "vento_rajada_ms": "Wind Gust Speed",
    "precipitacao_mm": "Hourly Precipitation",
    "distancia_litoral_km": "Distance to Coast",
    "latitude": "Latitude",
    "longitude": "Longitude",
    "altitude": "Altitude",
    "vento_N": "Wind Direction: N",
    "vento_NE": "Wind Direction: NE",
    "vento_E": "Wind Direction: E",
    "vento_SE": "Wind Direction: SE",
    "vento_S": "Wind Direction: S",
    "vento_SW": "Wind Direction: SW",
    "vento_W": "Wind Direction: W",
    "vento_NW": "Wind Direction: NW",
    "regiao_N": "Macro-Region Flag: N",
    "regiao_NE": "Macro-Region Flag: NE",
    "regiao_CO": "Macro-Region Flag: CO",
    "regiao_SE": "Macro-Region Flag: SE",
    "regiao_S": "Macro-Region Flag: S",
}


def ler_csv(nome: str) -> pd.DataFrame:
    return pd.read_csv(PASTA_RESULTADOS / nome, sep=";", decimal=",")


def filtrar_nao_dominados(F: np.ndarray) -> np.ndarray:
    n = len(F)
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        if not keep[i]:
            continue
        if np.any(np.all(F <= F[i], axis=1) & np.any(F < F[i], axis=1)):
            keep[i] = False
    return keep


# ==============================================================================
# FIGURA 1: BOX-PLOTS COMPARATIVOS DOS BASELINES POR ESTAÇÃO (ITEM 8)
# ==============================================================================
def gerar_fig1_baselines_boxplot():
    df_dev = ler_csv("baselines_dev_5fold_estacoes.csv")
    df_blind = ler_csv("baselines_blind_test_estacoes.csv")

    ordem = ["Random Forest", "LightGBM", "MLP"]
    cores = ["#1f77b4", "#2ca02c", "#d95f02"]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.2), sharey=True)
    paineis = [
        (axes[0], df_dev, "(a) 5-Fold Spatial CV — Development Set (N = 119 stations)"),
        (axes[1], df_blind, "(b) Blind Spatial Hold-Out Test (N = 30 unseen stations)"),
    ]

    for ax, df_p, titulo in paineis:
        dados_box = [df_p[df_p["modelo"] == m]["rmse_wm2"].to_numpy() for m in ordem]
        bp = ax.boxplot(
            dados_box,
            patch_artist=True,
            showmeans=True,
            widths=0.52,
            medianprops=dict(color="#111111", linewidth=1.8),
            meanprops=dict(marker="D", markerfacecolor="white", markeredgecolor="#111111", markersize=6),
            flierprops=dict(marker="o", markersize=4.5, alpha=0.65, markeredgecolor="#444444"),
            whiskerprops=dict(linewidth=1.2, color="#444444"),
            capprops=dict(linewidth=1.2, color="#444444"),
        )
        ax.set_xticks(range(1, len(ordem) + 1))
        ax.set_xticklabels(ordem)

        for patch, cor in zip(bp["boxes"], cores):
            patch.set_facecolor(cor)
            patch.set_alpha(0.70)
            patch.set_edgecolor("#222222")
            patch.set_linewidth(1.1)

        for i, vals in enumerate(dados_box, start=1):
            med = np.median(vals)
            mean = np.mean(vals)
            sd = np.std(vals, ddof=1)
            ax.text(
                i,
                vals.min() - 11.5,
                f"Mean: {mean:.1f} ± {sd:.1f}\nMed: {med:.1f}",
                ha="center",
                va="top",
                fontsize=8.2,
                color="#222222",
            )

        ax.set_title(titulo, pad=10)
        ax.grid(axis="y", linestyle="--", alpha=0.45)
        ax.set_ylim(45, 305)

    axes[0].set_ylabel("Station-Level RMSE (W/m²)")
    fig.suptitle(
        "Station-Level Spatial Error Distribution of Baseline Models (Northeast Brazil)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = PASTA_FIGURAS / "fig1_baselines_boxplot.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Salva: {out}")


# ==============================================================================
# FIGURA 2: CONVERGÊNCIA DO HIPERVOLUME EM 100 GERAÇÕES (ITEM 9)
# ==============================================================================
def gerar_fig2_hypervolume():
    df_all = ler_csv("todas_execucoes_holdout_consolidadas.csv")
    cols_obj = ["rmse_wm2", "total_folhas", "memoria_mb", "inferencia_ms_100k"]

    F_global = df_all[cols_obj].to_numpy(dtype=np.float64)
    f_min = F_global.min(axis=0)
    f_max = F_global.max(axis=0)

    ref = np.array([1.1, 1.1, 1.1, 1.1])
    hv_calc = HV(ref_point=ref)
    hv_max = float(np.prod(ref))  # 1.4641 -> normaliza HV para escala [0, 1]

    geracoes = sorted(df_all["geracao"].unique())
    runs = sorted(df_all["run_id"].unique())
    matriz_hv = np.zeros((len(runs), len(geracoes)), dtype=np.float64)

    print("Calculando trajetória exata de hipervolume por geração (5 runs x 100 gerações)...")
    for i_r, rid in enumerate(runs):
        grp = df_all[df_all["run_id"] == rid].sort_values("nfe")
        F_r = (grp[cols_obj].to_numpy(dtype=np.float64) - f_min) / np.maximum(f_max - f_min, 1e-9)
        gens_r = grp["geracao"].to_numpy()
        pts_acum = np.empty((0, 4), dtype=np.float64)
        for i_g, g in enumerate(geracoes):
            novos = F_r[gens_r == g]
            if len(novos) > 0:
                cand = np.vstack([pts_acum, novos])
                pts_acum = cand[filtrar_nao_dominados(cand)]
            matriz_hv[i_r, i_g] = float(hv_calc(pts_acum)) / hv_max

    nfes = (np.array(geracoes) + 1) * 20
    media_hv = matriz_hv.mean(axis=0)
    sd_hv = matriz_hv.std(axis=0, ddof=1)
    mediana_hv = np.median(matriz_hv, axis=0)

    fig, ax = plt.subplots(figsize=(9.5, 5.0))
    ax.fill_between(
        nfes,
        media_hv - sd_hv,
        media_hv + sd_hv,
        color="#1f77b4",
        alpha=0.18,
        label="±1 Standard Deviation (n = 5 runs)",
    )
    ax.plot(nfes, media_hv, color="#1f77b4", linewidth=2.2, label="Mean Normalized Hypervolume")
    ax.plot(nfes, mediana_hv, color="#d62728", linestyle="--", linewidth=1.7, label="Median Normalized Hypervolume")

    ax.axvline(100, color="#666666", linestyle=":", linewidth=1.3)
    ax.text(
        130,
        0.74,
        f"5 generations (100 NFE)\nHV = {media_hv[4]:.3f}",
        fontsize=8.8,
        color="#444444",
    )

    ax.annotate(
        f"Asymptotic plateau (Gen 100)\nMean: {media_hv[-1]:.4f} ± {sd_hv[-1]:.4f}",
        xy=(2000, media_hv[-1]),
        xytext=(1380, 0.82),
        arrowprops=dict(arrowstyle="->", color="#222222", lw=1.1),
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cccccc"),
    )

    ax.set_title("NSGA-III Convergence: Normalized 4D Hypervolume Evolution (100 Generations)")
    ax.set_xlabel("Number of Fitness Evaluations (NFE)")
    ax.set_ylabel("Normalized 4D Hypervolume (HV / HV_max)")
    ax.set_xlim(20, 2020)
    ax.set_ylim(0.68, 0.99)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", frameon=True)

    plt.tight_layout()
    out = PASTA_FIGURAS / "fig2_hypervolume_convergence.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Salva: {out}")


# ==============================================================================
# FIGURA 3: PROJEÇÕES 2D DA FRONTEIRA DE PARETO DA RUN MEDIANA (ITEM 15)
# ==============================================================================
def gerar_fig3_pareto_2d():
    df_med = (
        ler_csv("fronteira_pareto_run_mediana.csv")
        .drop_duplicates(
            subset=["n_estimators", "max_depth", "min_samples_leaf", "max_features", "max_samples", "n_features_ativas"]
        )
        .reset_index(drop=True)
    )
    df_global = ler_csv("fronteira_pareto_holdout_4obj.csv")

    cols_obj = ["rmse_wm2", "total_folhas", "memoria_mb", "inferencia_ms_100k"]

    # Joelho da Run Mediana (Run 01)
    F_m = df_med[cols_obj].to_numpy(dtype=np.float64)
    F_m_norm = (F_m - F_m.min(axis=0)) / np.maximum(F_m.max(axis=0) - F_m.min(axis=0), 1e-9)
    knee_med = df_med.iloc[int(np.argmin(np.linalg.norm(F_m_norm, axis=1)))]

    # Compromisso Global Eleito (Run 02, nfe 1691)
    F_g = df_global[cols_obj].to_numpy(dtype=np.float64)
    F_g_norm = (F_g - F_g.min(axis=0)) / np.maximum(F_g.max(axis=0) - F_g.min(axis=0), 1e-9)
    knee_glob = df_global.iloc[int(np.argmin(np.linalg.norm(F_g_norm, axis=1)))]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.2), sharey=True)
    paineis = [
        (axes[0], "total_folhas", "Total Leaf Nodes (log scale)", "(a) Spatial RMSE vs. Total Leaf Nodes"),
        (axes[1], "memoria_mb", "Serialized Model Memory in MB (log scale)", "(b) Spatial RMSE vs. Serialized Memory"),
    ]

    vmin = df_med["inferencia_ms_100k"].min()
    vmax = df_med["inferencia_ms_100k"].max()

    sc = None
    for ax, col_x, xlabel, titulo in paineis:
        ax.scatter(
            df_global[col_x],
            df_global["rmse_wm2"],
            s=22,
            color="#cccccc",
            alpha=0.55,
            label="Global Pareto Front (n = 283)" if ax is axes[0] else None,
            zorder=1,
        )
        sc = ax.scatter(
            df_med[col_x],
            df_med["rmse_wm2"],
            c=df_med["inferencia_ms_100k"],
            cmap="viridis_r",
            vmin=vmin,
            vmax=vmax,
            s=38,
            edgecolors="#222222",
            linewidths=0.4,
            alpha=0.90,
            label=f"Median-HV Run (Run {int(df_med['run_id'].iloc[0]):02d}, n = {len(df_med)})" if ax is axes[0] else None,
            zorder=2,
        )
        ax.scatter(
            knee_med[col_x],
            knee_med["rmse_wm2"],
            marker="*",
            s=230,
            color="#ff7f0e",
            edgecolors="#111111",
            linewidths=1.0,
            label="Median-Run 4D Knee" if ax is axes[0] else None,
            zorder=4,
        )
        ax.scatter(
            knee_glob[col_x],
            knee_glob["rmse_wm2"],
            marker="D",
            s=95,
            color="#d62728",
            edgecolors="#111111",
            linewidths=1.0,
            label="Selected Global 4D Compromise" if ax is axes[0] else None,
            zorder=5,
        )

        ax.set_xscale("log")
        ax.set_xlabel(xlabel)
        ax.set_title(titulo, pad=10)
        ax.grid(True, which="both", linestyle="--", alpha=0.35)

    axes[0].set_ylabel("3-Fold Search Spatial RMSE (W/m²)")
    axes[0].legend(loc="upper right", frameon=True)

    cbar = fig.colorbar(sc, ax=axes.ravel().tolist(), pad=0.02, aspect=28)
    cbar.set_label("Inference Latency (ms / 100k samples)")

    fig.suptitle(
        "2D Projections of the 4-Objective Pareto Front (Median-HV Run vs. Global Compromise)",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    out = PASTA_FIGURAS / "fig3_pareto_2d_projections.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Salva: {out}")


# ==============================================================================
# FIGURA 4: PERSISTÊNCIA DAS VARIÁVEIS EM ALTA RESOLUÇÃO (ITEM 11)
# ==============================================================================
def gerar_fig4_feature_persistence():
    df_pareto = ler_csv("fronteira_pareto_holdout_4obj.csv")
    n_sol = len(df_pareto)

    contagem = Counter()
    for row in df_pareto["features_selecionadas"]:
        for f in str(row).split(","):
            contagem[f.strip()] += 1

    itens = sorted(contagem.items(), key=lambda kv: kv[1])
    nomes = [FEATURE_NAMES_EN.get(k, k) for k, _ in itens]
    pcts = [v / n_sol * 100.0 for _, v in itens]
    cores = ["#1b4f72" if p >= 75.0 else ("#2e86c1" if p >= 50.0 else "#aeb6bf") for p in pcts]

    fig, ax = plt.subplots(figsize=(11.0, 12.8))
    y_pos = np.arange(len(nomes))
    ax.barh(y_pos, pcts, color=cores, height=0.72, edgecolor="none")

    ax.axvline(
        50.0,
        color="#c0392b",
        linestyle="--",
        linewidth=1.4,
        label=f"50% Selection Threshold ({n_sol // 2}/{n_sol} solutions)",
    )

    for y, p in zip(y_pos, pcts):
        ax.text(p + 0.9, y, f"{p:.1f}%", va="center", ha="left", fontsize=8.8, color="#222222")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(nomes, fontsize=10.0)
    ax.set_xlim(0, 111)
    ax.set_xlabel("Selection Frequency Across Non-Dominated Pareto Solutions (%)", fontsize=11)
    ax.set_title(
        f"Feature Persistence Across the Consolidated 4-Objective Global Pareto Front (n = {n_sol} Solutions)",
        fontsize=12.5,
        pad=12,
    )
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", frameon=True, fontsize=10)

    plt.tight_layout()
    out = PASTA_FIGURAS / "fig4_feature_persistence.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Salva: {out}")


if __name__ == "__main__":
    gerar_fig1_baselines_boxplot()
    gerar_fig2_hypervolume()
    gerar_fig3_pareto_2d()
    gerar_fig4_feature_persistence()
    print(f"\nTodas as figuras foram geradas em: {PASTA_FIGURAS}")