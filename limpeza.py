import gc
import re
import time
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

# ==============================================================================
# CONFIGURAÇÕES GERAIS
# ==============================================================================
PASTA_RAIZ_INMET = Path(r"C:\Users\Desktop\Desktop\Teste-radiancia\INMET-Dados-Central")
ARQUIVO_SAIDA_PARQUET = Path("inmet_brasil_definitivo.parquet")
ARQUIVO_RELATORIO_QC = Path("auditoria_blocos_removidos.csv")

# Linha de costa simplificada do Brasil (Norte -> Nordeste -> Sudeste -> Sul)
COSTA_BRASIL_PONTOS = np.array([
    [4.43, -51.55],    # Oiapoque (AP)
    [0.03, -51.05],    # Macapá / Foz do Amazonas (AP)
    [-0.60, -47.35],   # Salinópolis (PA)
    [-2.53, -44.30],   # São Luís (MA)
    [-2.90, -41.77],   # Parnaíba (PI)
    [-3.72, -38.52],   # Fortaleza (CE)
    [-5.10, -35.63],   # Touros (RN)
    [-7.15, -34.80],   # João Pessoa / Cabo Branco (PB)
    [-8.06, -34.87],   # Recife (PE)
    [-9.66, -35.70],   # Maceió (AL)
    [-10.91, -37.05],  # Aracaju (SE)
    [-13.00, -38.52],  # Salvador (BA)
    [-14.79, -39.03],  # Ilhéus (BA)
    [-17.73, -39.26],  # Caravelas (BA)
    [-20.32, -40.29],  # Vitória (ES)
    [-22.02, -41.05],  # Cabo de São Tomé (RJ)
    [-23.01, -43.36],  # Rio de Janeiro (RJ)
    [-23.96, -46.33],  # Santos (SP)
    [-25.52, -48.51],  # Paranaguá (PR)
    [-27.59, -48.55],  # Florianópolis (SC)
    [-29.33, -49.73],  # Torres (RS)
    [-32.18, -52.10],  # Rio Grande (RS)
    [-33.74, -53.37],  # Chuí (RS)
], dtype=np.float64)

MAPA_COLUNAS_CANONICAS = [
    ("TEMPERATURA DO AR - BULBO SECO", "temp_bulbo_seco_c"),
    ("TEMPERATURA MAXIMA NA HORA ANT", "temp_max_c"),
    ("TEMPERATURA MINIMA NA HORA ANT", "temp_min_c"),
    ("TEMPERATURA DO PONTO DE ORVALHO", "temp_orvalho_c"),
    ("TEMPERATURA ORVALHO MAX", "temp_orvalho_max_c"),
    ("TEMPERATURA ORVALHO MIN", "temp_orvalho_min_c"),
    ("UMIDADE RELATIVA DO AR", "umid_rel_pct"),
    ("UMIDADE REL. MAX", "umid_max_pct"),
    ("UMIDADE REL. MIN", "umid_min_pct"),
    ("PRESSAO ATMOSFERICA AO NIVEL", "pressao_mb"),
    ("PRESSAO ATMOSFERICA MAX", "pressao_max_mb"),
    ("PRESSAO ATMOSFERICA MIN", "pressao_min_mb"),
    ("VENTO, VELOCIDADE HORARIA", "vento_vel_ms"),
    ("VENTO, RAJADA MAXIMA", "vento_rajada_ms"),
    ("VENTO, DIRECAO HORARIA", "vento_dir_gr"),
    ("PRECIPITACAO TOTAL", "precipitacao_mm"),
]

LIMITES_FISICOS_SENSORES = {
    "temp_bulbo_seco_c": (-15.0, 52.0),
    "temp_max_c": (-15.0, 55.0),
    "temp_min_c": (-20.0, 50.0),
    "temp_orvalho_c": (-30.0, 40.0),
    "temp_orvalho_max_c": (-30.0, 42.0),
    "temp_orvalho_min_c": (-35.0, 40.0),
    "umid_rel_pct": (1.0, 100.0),
    "umid_max_pct": (1.0, 100.0),
    "umid_min_pct": (1.0, 100.0),
    "pressao_mb": (750.0, 1060.0),
    "pressao_max_mb": (750.0, 1060.0),
    "pressao_min_mb": (750.0, 1060.0),
    "vento_vel_ms": (0.0, 60.0),
    "vento_rajada_ms": (0.0, 85.0),
    "vento_dir_gr": (0.0, 360.0),
    "precipitacao_mm": (0.0, 250.0),
}

REGIOES_OFICIAIS = ["N", "NE", "CO", "SE", "S"]
MAPA_REGIAO_SIGLA = {
    "N": "N", "NORTE": "N",
    "NE": "NE", "NORDESTE": "NE",
    "CO": "CO", "CENTRO-OESTE": "CO", "CENTRO OESTE": "CO",
    "SE": "SE", "SUDESTE": "SE",
    "S": "S", "SUL": "S",
}

# Schema explícito para o ParquetWriter evitar conflitos de tipo entre estações
SCHEMA_PARQUET = pa.schema([
    ("datetime_utc", pa.timestamp("us")),
    ("regiao", pa.string()),
    ("uf", pa.string()),
    ("estacao", pa.string()),
    ("codigo_estacao", pa.string()),
    ("latitude", pa.float32()),
    ("longitude", pa.float32()),
    ("altitude", pa.float32()),
    ("distancia_litoral_km", pa.float32()),
    ("temp_bulbo_seco_c", pa.float32()),
    ("temp_max_c", pa.float32()),
    ("temp_min_c", pa.float32()),
    ("temp_orvalho_c", pa.float32()),
    ("temp_orvalho_max_c", pa.float32()),
    ("temp_orvalho_min_c", pa.float32()),
    ("umid_rel_pct", pa.float32()),
    ("umid_max_pct", pa.float32()),
    ("umid_min_pct", pa.float32()),
    ("pressao_mb", pa.float32()),
    ("pressao_max_mb", pa.float32()),
    ("pressao_min_mb", pa.float32()),
    ("vento_vel_ms", pa.float32()),
    ("vento_rajada_ms", pa.float32()),
    ("vento_dir_gr", pa.float32()),
    ("precipitacao_mm", pa.float32()),
    ("radiacao_wm2", pa.float32()),
    ("kt", pa.float32()),
    ("sin_elevacao_solar", pa.float32()),
    ("radiacao_extraterrestre_wm2", pa.float32()),
    ("sin_doy", pa.float32()),
    ("cos_doy", pa.float32()),
    ("sin_hora", pa.float32()),
    ("cos_hora", pa.float32()),
    ("amplitude_termica_horaria", pa.float32()),
    ("depressao_ponto_orvalho", pa.float32()),
    ("variacao_umidade_horaria", pa.float32()),
    ("variacao_pressao_horaria", pa.float32()),
    ("vento_N", pa.uint8()),
    ("vento_NE", pa.uint8()),
    ("vento_E", pa.uint8()),
    ("vento_SE", pa.uint8()),
    ("vento_S", pa.uint8()),
    ("vento_SW", pa.uint8()),
    ("vento_W", pa.uint8()),
    ("vento_NW", pa.uint8()),
    ("regiao_N", pa.uint8()),
    ("regiao_NE", pa.uint8()),
    ("regiao_CO", pa.uint8()),
    ("regiao_SE", pa.uint8()),
    ("regiao_S", pa.uint8()),
])


def normalizar_texto(texto: str) -> str:
    texto = unicodedata.normalize("NFKD", str(texto)).encode("ASCII", "ignore").decode("ASCII")
    return re.sub(r"\s+", " ", texto).strip().upper()


def ler_metadados_cabecalho(caminho_csv: Path) -> dict | None:
    meta = {}
    try:
        with open(caminho_csv, mode="r", encoding="latin-1", errors="replace") as f:
            for _ in range(8):
                linha = f.readline()
                if not linha:
                    break
                partes = [p.strip() for p in linha.split(";")]
                if len(partes) >= 2:
                    chave = normalizar_texto(partes[0]).rstrip(":")
                    meta[chave] = partes[1]
    except OSError:
        return None

    def parse_float_br(val: str) -> float:
        return float(val.replace(",", "."))

    nome_estacao = meta.get("ESTACAO") or meta.get("NOME") or "DESCONHECIDA"
    codigo_wmo = meta.get("CODIGO (WMO)") or meta.get("CODIGO") or caminho_csv.stem
    uf = normalizar_texto(meta.get("UF", "XX"))
    regiao_raw = normalizar_texto(meta.get("REGIAO", "XX"))
    regiao = MAPA_REGIAO_SIGLA.get(regiao_raw, regiao_raw)

    try:
        return {
            "regiao": regiao,
            "uf": uf,
            "estacao_bruta": normalizar_texto(nome_estacao),
            "codigo_estacao": normalizar_texto(codigo_wmo),
            "latitude": parse_float_br(meta["LATITUDE"]),
            "longitude": parse_float_br(meta["LONGITUDE"]),
            "altitude": parse_float_br(meta["ALTITUDE"]),
        }
    except (KeyError, ValueError):
        return None


def calcular_distancia_litoral_brasil_km(lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    lat_rad_media = np.radians(np.clip(lats, -35.0, 5.0))
    km_por_grau_lat = 110.57
    km_por_grau_lon = 111.32 * np.cos(lat_rad_media)

    px = lons * km_por_grau_lon
    py = lats * km_por_grau_lat

    dist_min = np.full(len(lats), np.inf, dtype=np.float64)

    for i in range(len(COSTA_BRASIL_PONTOS) - 1):
        ax = COSTA_BRASIL_PONTOS[i, 1] * km_por_grau_lon
        ay = COSTA_BRASIL_PONTOS[i, 0] * km_por_grau_lat
        bx = COSTA_BRASIL_PONTOS[i + 1, 1] * km_por_grau_lon
        by = COSTA_BRASIL_PONTOS[i + 1, 0] * km_por_grau_lat

        abx, aby = bx - ax, by - ay
        ab_len_sq = np.maximum(abx**2 + aby**2, 1e-9)

        t = np.clip(((px - ax) * abx + (py - ay) * aby) / ab_len_sq, 0.0, 1.0)
        proj_x = ax + t * abx
        proj_y = ay + t * aby

        dist = np.hypot(px - proj_x, py - proj_y)
        dist_min = np.minimum(dist_min, dist)

    return dist_min.astype(np.float32)


def adicionar_features_solares(df: pd.DataFrame) -> pd.DataFrame:
    doy = df["datetime_utc"].dt.day_of_year.to_numpy(dtype=np.float64)
    hora_utc = (
        df["datetime_utc"].dt.hour.to_numpy(dtype=np.float64)
        + df["datetime_utc"].dt.minute.to_numpy(dtype=np.float64) / 60.0
        - 0.5
    )

    lat_rad = np.radians(df["latitude"].to_numpy(dtype=np.float64))
    lon_deg = df["longitude"].to_numpy(dtype=np.float64)

    b_rad = np.radians((360.0 / 365.0) * (doy - 81.0))
    declinacao = np.radians(23.45 * np.sin(b_rad))
    eot_min = 9.87 * np.sin(2 * b_rad) - 7.53 * np.cos(b_rad) - 1.5 * np.sin(b_rad)

    hora_solar = hora_utc + (lon_deg / 15.0) + (eot_min / 60.0)
    angulo_horario = np.radians(15.0 * (hora_solar - 12.0))

    sin_elevacao = (
        np.sin(lat_rad) * np.sin(declinacao)
        + np.cos(lat_rad) * np.cos(declinacao) * np.cos(angulo_horario)
    )

    fator_excentricidade = 1.0 + 0.033 * np.cos(np.radians((360.0 * doy) / 365.0))
    g0 = 1361.0 * fator_excentricidade * np.maximum(0.0, sin_elevacao)

    df["sin_elevacao_solar"] = sin_elevacao.astype(np.float32)
    df["radiacao_extraterrestre_wm2"] = g0.astype(np.float32)
    df["sin_doy"] = np.sin(2 * np.pi * doy / 365.25).astype(np.float32)
    df["cos_doy"] = np.cos(2 * np.pi * doy / 365.25).astype(np.float32)
    df["sin_hora"] = np.sin(2 * np.pi * hora_utc / 24.0).astype(np.float32)
    df["cos_hora"] = np.cos(2 * np.pi * hora_utc / 24.0).astype(np.float32)
    return df


def adicionar_onehot_pontos_cardeais(df: pd.DataFrame) -> pd.DataFrame:
    d = df["vento_dir_gr"].to_numpy(dtype=np.float32)
    valido = (~np.isnan(d)) & (d > 0.0) & (d <= 360.0)

    setores = {
        "vento_N": valido & ((d >= 337.5) | (d < 22.5)),
        "vento_NE": valido & (d >= 22.5) & (d < 67.5),
        "vento_E": valido & (d >= 67.5) & (d < 112.5),
        "vento_SE": valido & (d >= 112.5) & (d < 157.5),
        "vento_S": valido & (d >= 157.5) & (d < 202.5),
        "vento_SW": valido & (d >= 202.5) & (d < 247.5),
        "vento_W": valido & (d >= 247.5) & (d < 292.5),
        "vento_NW": valido & (d >= 292.5) & (d < 337.5),
    }

    for nome_col, mascara in setores.items():
        df[nome_col] = mascara.astype(np.uint8)

    return df


def ler_e_padronizar_csv(caminho: Path, meta: dict) -> pd.DataFrame | None:
    try:
        df_bruto = pd.read_csv(
            caminho,
            sep=";",
            skiprows=8,
            decimal=",",
            encoding="latin-1",
            na_values=["-9999", "-9999.0", "-9999,0", ""],
            low_memory=False,
        )
    except Exception:
        return None

    df_bruto = df_bruto.loc[:, ~df_bruto.columns.str.contains("^Unnamed", case=False)]
    df_bruto.columns = [normalizar_texto(c) for c in df_bruto.columns]

    col_data = next((c for c in df_bruto.columns if c.startswith("DATA")), None)
    col_hora = next((c for c in df_bruto.columns if c.startswith("HORA")), None)
    col_rad = next((c for c in df_bruto.columns if "RADIACAO GLOBAL" in c), None)

    if not (col_data and col_hora and col_rad):
        return None

    hora_limpa = (
        df_bruto[col_hora]
        .astype(str)
        .str.replace("UTC", "", case=False)
        .str.replace(":", "")
        .str.strip()
        .str.zfill(4)
    )
    hora_formatada = hora_limpa.str[:2] + ":" + hora_limpa.str[2:4]
    data_limpa = df_bruto[col_data].astype(str).str.replace("/", "-").str.strip()

    dt = pd.to_datetime(data_limpa + " " + hora_formatada, format="%Y-%m-%d %H:%M", errors="coerce")
    valido_dt = dt.notna()
    if not valido_dt.any():
        return None

    df_out = pd.DataFrame({"datetime_utc": dt[valido_dt].astype("datetime64[us]").values})
    df_out["regiao"] = meta["regiao"]
    df_out["uf"] = meta["uf"]
    df_out["estacao_bruta"] = meta["estacao_bruta"]
    df_out["codigo_estacao"] = meta["codigo_estacao"]
    df_out["latitude"] = np.float32(meta["latitude"])
    df_out["longitude"] = np.float32(meta["longitude"])
    df_out["altitude"] = np.float32(meta["altitude"])

    for prefixo_bruto, nome_canonico in MAPA_COLUNAS_CANONICAS:
        col_encontrada = next((c for c in df_bruto.columns if prefixo_bruto in c), None)
        if col_encontrada:
            serie = pd.to_numeric(df_bruto.loc[valido_dt, col_encontrada].values, errors="coerce")
            lim_inf, lim_sup = LIMITES_FISICOS_SENSORES[nome_canonico]
            serie = np.where((serie >= lim_inf) & (serie <= lim_sup), serie, np.nan)
            df_out[nome_canonico] = serie.astype(np.float32)
        else:
            df_out[nome_canonico] = np.full(len(df_out), np.nan, dtype=np.float32)

    rad_wm2 = pd.to_numeric(df_bruto.loc[valido_dt, col_rad].values, errors="coerce") / 3.6
    df_out["radiacao_wm2"] = rad_wm2.astype(np.float32)

    df_out = adicionar_features_solares(df_out)

    # Filtro pontual físico (Passagem 1)
    cond_diurna = (df_out["sin_elevacao_solar"] > 0.05) & (df_out["radiacao_wm2"].notna())
    cond_teto_fisico = (df_out["radiacao_wm2"] >= 0.0) & (
        df_out["radiacao_wm2"] <= 1.15 * df_out["radiacao_extraterrestre_wm2"]
    )
    cond_sensor_ativo = ~((df_out["sin_elevacao_solar"] > 0.25) & (df_out["radiacao_wm2"] < 5.0))

    df_out = df_out[cond_diurna & cond_teto_fisico & cond_sensor_ativo].copy()
    if df_out.empty:
        return None

    df_out["kt"] = np.clip(
        df_out["radiacao_wm2"] / df_out["radiacao_extraterrestre_wm2"], 0.0, 1.0
    ).astype(np.float32)

    df_out["amplitude_termica_horaria"] = (df_out["temp_max_c"] - df_out["temp_min_c"]).astype(np.float32)
    df_out["depressao_ponto_orvalho"] = (df_out["temp_bulbo_seco_c"] - df_out["temp_orvalho_c"]).astype(np.float32)
    df_out["variacao_umidade_horaria"] = (df_out["umid_max_pct"] - df_out["umid_min_pct"]).astype(np.float32)
    df_out["variacao_pressao_horaria"] = (df_out["pressao_max_mb"] - df_out["pressao_min_mb"]).astype(np.float32)

    df_out = adicionar_onehot_pontos_cardeais(df_out)
    return df_out


def auditar_estacao(df_est: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """
    Passagem 2: Detecta e remove anos e meses em que o piranômetro perdeu calibração,
    degradou (como Palmares 2019-2021) ou ficou parcialmente obstruído.
    """
    cod = df_est["codigo_estacao"].iloc[0]
    nome = df_est["estacao"].iloc[0]
    uf = df_est["uf"].iloc[0]

    df_est["ano"] = df_est["datetime_utc"].dt.year.astype(np.int16)
    df_est["mes"] = df_est["datetime_utc"].dt.month.astype(np.int8)

    sol_alto = df_est["sin_elevacao_solar"] > 0.35
    df_est["_sol_alto"] = sol_alto
    df_est["_kt_sol_alto"] = np.where(sol_alto, df_est["kt"], np.nan)
    df_est["_baixo_sol_alto"] = np.where(sol_alto, (df_est["kt"] < 0.15).astype(np.float32), np.nan)

    stats_anuais = (
        df_est.groupby("ano", as_index=False)
        .agg(
            registros=("kt", "count"),
            registros_sol_alto=("_sol_alto", "sum"),
            kt_p90=("_kt_sol_alto", lambda s: np.nanpercentile(s, 90) if s.notna().sum() >= 30 else np.nan),
            pct_baixo=("_baixo_sol_alto", lambda s: np.nanmean(s) * 100 if s.notna().sum() >= 30 else np.nan),
            pct_saturado=("kt", lambda s: (s > 0.98).mean() * 100),
        )
    )

    anos_saudaveis = stats_anuais[
        (stats_anuais["registros_sol_alto"] >= 300)
        & (stats_anuais["kt_p90"] >= 0.62)
        & (stats_anuais["kt_p90"] <= 0.88)
    ]
    kt_ref = float(anos_saudaveis["kt_p90"].median()) if not anos_saudaveis.empty else 0.73

    remocoes = []
    anos_invalidos = set()

    for _, row in stats_anuais.iterrows():
        ano = int(row["ano"])
        kt_p90 = row["kt_p90"]
        motivos = []

        if row["registros_sol_alto"] < 100:
            motivos.append(f"Amostra insuficiente ({int(row['registros_sol_alto'])}h sol alto)")
        elif not np.isnan(kt_p90):
            if kt_p90 < 0.56:
                motivos.append(f"Sensor degradado/subestimando (kt_p90={kt_p90:.2f} < 0.56)")
            elif (kt_ref - kt_p90) > 0.12:
                motivos.append(f"Deriva negativa severa vs histórico (kt_p90={kt_p90:.2f} vs ref={kt_ref:.2f})")
            if kt_p90 > 0.92 or row["pct_saturado"] > 10.0:
                motivos.append(f"Sensor superestimando/descalibrado (kt_p90={kt_p90:.2f})")
            if row["pct_baixo"] > 35.0:
                motivos.append(f"Excesso de leituras baixas sob sol alto ({row['pct_baixo']:.1f}%)")

        if motivos:
            anos_invalidos.add(ano)
            remocoes.append({
                "granularidade": "ANO",
                "codigo_estacao": cod,
                "estacao": nome,
                "uf": uf,
                "periodo": f"{ano}",
                "registros_removidos": int(row["registros"]),
                "kt_p90_observado": round(float(kt_p90), 3) if not np.isnan(kt_p90) else np.nan,
                "kt_p90_referencia": round(kt_ref, 3),
                "motivo": " | ".join(motivos),
            })

    df_filtrado = df_est[~df_est["ano"].isin(anos_invalidos)].copy()

    if not df_filtrado.empty:
        stats_mensais = (
            df_filtrado.groupby(["ano", "mes"], as_index=False)
            .agg(
                registros=("kt", "count"),
                registros_sol_alto=("_sol_alto", "sum"),
                kt_p90=("_kt_sol_alto", lambda s: np.nanpercentile(s, 90) if s.notna().sum() >= 25 else np.nan),
            )
        )

        meses_invalidos = set()
        for _, row in stats_mensais.iterrows():
            ano = int(row["ano"])
            mes = int(row["mes"])
            kt_p90 = row["kt_p90"]

            if row["registros_sol_alto"] >= 40 and not np.isnan(kt_p90):
                if kt_p90 < 0.48 or (kt_ref - kt_p90) > 0.20 or kt_p90 > 0.94:
                    meses_invalidos.add((ano, mes))
                    remocoes.append({
                        "granularidade": "MES",
                        "codigo_estacao": cod,
                        "estacao": nome,
                        "uf": uf,
                        "periodo": f"{ano}-{mes:02d}",
                        "registros_removidos": int(row["registros"]),
                        "kt_p90_observado": round(float(kt_p90), 3),
                        "kt_p90_referencia": round(kt_ref, 3),
                        "motivo": f"Falha mensal de calibração (kt_p90={kt_p90:.2f} vs ref={kt_ref:.2f})",
                    })

        if meses_invalidos:
            pares = list(zip(df_filtrado["ano"], df_filtrado["mes"]))
            mask_mes = np.array([p not in meses_invalidos for p in pares], dtype=bool)
            df_filtrado = df_filtrado[mask_mes].copy()

    df_filtrado = df_filtrado.drop(columns=["_sol_alto", "_kt_sol_alto", "_baixo_sol_alto", "ano", "mes"])
    return df_filtrado, remocoes


if __name__ == "__main__":
    t_inicio = time.perf_counter()
    arquivos_csv = [p for p in PASTA_RAIZ_INMET.rglob("*") if p.suffix.lower() == ".csv"]
    print(f"Total de arquivos CSV encontrados: {len(arquivos_csv):,}")

    # 1. Indexa cabeçalhos leves e agrupa arquivos por código WMO da estação
    arquivos_por_estacao = defaultdict(list)
    total_indexados = 0
    for caminho in arquivos_csv:
        meta = ler_metadados_cabecalho(caminho)
        if meta is not None:
            arquivos_por_estacao[meta["codigo_estacao"]].append((caminho, meta))
            total_indexados += 1

    estacoes_ordenadas = sorted(arquivos_por_estacao.keys())
    print(f"Arquivos válidos indexados: {total_indexados:,} em {len(estacoes_ordenadas):,} estações físicas.\n")

    if not estacoes_ordenadas:
        raise RuntimeError("Nenhum arquivo válido do INMET foi encontrado.")

    if ARQUIVO_SAIDA_PARQUET.exists():
        ARQUIVO_SAIDA_PARQUET.unlink()

    writer = pq.ParquetWriter(ARQUIVO_SAIDA_PARQUET, SCHEMA_PARQUET, compression="snappy")

    todas_remocoes = []
    ufs_cobertas = set()
    estacoes_salvas = 0
    total_antes_qc = 0
    total_final_limpo = 0

    try:
        for idx_est, cod_est in enumerate(estacoes_ordenadas, start=1):
            lista_arquivos = arquivos_por_estacao[cod_est]
            dfs_estacao = []

            for caminho, meta in lista_arquivos:
                df_parcial = ler_e_padronizar_csv(caminho, meta)
                if df_parcial is not None:
                    dfs_estacao.append(df_parcial)

            if not dfs_estacao:
                continue

            df_est = pd.concat(dfs_estacao, ignore_index=True)
            del dfs_estacao

            # Unifica nome canônico, UF e Região dentro da estação
            for col_meta, col_bruta in [("estacao", "estacao_bruta"), ("uf", "uf"), ("regiao", "regiao")]:
                validos = df_est.loc[~df_est[col_bruta].isin(["DESCONHECIDA", "XX", ""]), col_bruta]
                valor_canonico = validos.mode().iloc[0] if not validos.empty else cod_est
                df_est[col_meta] = valor_canonico
            df_est = df_est.drop(columns=["estacao_bruta"])

            # Remove eventuais duplicatas temporais da estação
            df_est = df_est.drop_duplicates(subset=["datetime_utc"]).reset_index(drop=True)
            total_antes_qc += len(df_est)

            # Distância ao litoral brasileiro e One-Hot das 5 regiões oficiais
            df_est["distancia_litoral_km"] = calcular_distancia_litoral_brasil_km(
                df_est["latitude"].to_numpy(dtype=np.float64),
                df_est["longitude"].to_numpy(dtype=np.float64),
            )
            reg_atual = df_est["regiao"].iloc[0]
            for reg_sigla in REGIOES_OFICIAIS:
                df_est[f"regiao_{reg_sigla}"] = np.uint8(1 if reg_atual == reg_sigla else 0)

            # Passagem 2: Auditoria e remoção de blocos degradados da estação
            df_est_limpo, remocoes_est = auditar_estacao(df_est)
            todas_remocoes.extend(remocoes_est)
            del df_est

            if not df_est_limpo.empty:
                # Reordena colunas exatamente conforme SCHEMA_PARQUET e grava em fluxo
                colunas_schema = [campo.name for campo in SCHEMA_PARQUET]
                df_est_limpo = df_est_limpo[colunas_schema]
                tabela_arrow = pa.Table.from_pandas(df_est_limpo, schema=SCHEMA_PARQUET, preserve_index=False)
                writer.write_table(tabela_arrow)

                estacoes_salvas += 1
                total_final_limpo += len(df_est_limpo)
                ufs_cobertas.add(df_est_limpo["uf"].iloc[0])

            del df_est_limpo
            if idx_est % 50 == 0 or idx_est == len(estacoes_ordenadas):
                gc.collect()
                print(
                    f"Processadas {idx_est:,}/{len(estacoes_ordenadas):,} estações | "
                    f"Registros limpos acumulados: {total_final_limpo:,}"
                )
    finally:
        writer.close()

    df_relatorio = pd.DataFrame(todas_remocoes)

    print("\n" + "=" * 90)
    print("RELATÓRIO DE BLOCOS DEGRADADOS / SUSPEITOS REMOVIDOS")
    print("=" * 90)
    if df_relatorio.empty:
        print("Nenhum bloco anual ou mensal precisou ser removido.")
    else:
        print(f"Total de blocos anuais/mensais removidos no Brasil: {len(df_relatorio):,}")
        df_relatorio.to_csv(ARQUIVO_RELATORIO_QC, index=False, sep=";", decimal=",")
        print(f"Relatório completo salvo em: {ARQUIVO_RELATORIO_QC.resolve()}")

        rel_pe = df_relatorio[df_relatorio["uf"] == "PE"]
        if not rel_pe.empty:
            print("\n--- Conferência dos blocos removidos em Pernambuco (PE) ---")
            print(rel_pe.to_string(index=False))

    print("\n" + "=" * 90)
    print("RESUMO DO DATASET DEFINITIVO (BRASIL)")
    print("=" * 90)
    print(f"Estações físicas válidas : {estacoes_salvas:,}")
    print(f"Estados (UFs) cobertos    : {sorted(ufs_cobertas)}")
    print(f"Registros antes da aud.   : {total_antes_qc:,}")
    print(f"Registros removidos aud.  : {total_antes_qc - total_final_limpo:,}")
    print(f"Registros finais limpos   : {total_final_limpo:,}")
    print(f"Colunas totais ({len(SCHEMA_PARQUET)}): {[f.name for f in SCHEMA_PARQUET]}")

    duracao = time.perf_counter() - t_inicio
    print(f"\nDataset definitivo salvo com sucesso em '{ARQUIVO_SAIDA_PARQUET}' ({duracao:.1f}s).")