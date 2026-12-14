import gc
from pathlib import Path
import pickle
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from pymoo.algorithms.moo.nsga3 import NSGA3
from pymoo.core.problem import ElementwiseProblem
from pymoo.core.sampling import Sampling
from pymoo.indicators.hv import HV
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.sampling.rnd import FloatRandomSampling
from pymoo.termination import get_termination
from pymoo.util.ref_dirs import get_reference_directions
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, StratifiedShuffleSplit

# ==============================================================================
# CONFIGURAÇÕES EXPERIMENTAIS (HOLD-OUT ESPACIAL 80/20 + 100 GERAÇÕES)
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent
ARQUIVO_PARQUET = BASE_DIR / "inmet_brasil_definitivo.parquet"
PASTA_SAIDA = BASE_DIR / "resultados_holdout"
ARQUIVO_SPLIT = PASTA_SAIDA / "split_espacial_holdout_80_20.csv"

FILTRO_REGIAO = "NE"
TAMANHO_LOTE = 500_000
TEST_SIZE_ESTACOES = 0.20
SEED_SPLIT = 42

# NSGA-III: 5 runs x 2.000 NFE (100 gerações de população 20)
NUM_EXECUCOES = 5
PARTICOES_DAS_DENNIS = 3       # M=4, p=3 -> C(6,3) = 20 direções de referência
TAMANHO_POPULACAO = 20         # Igual ao número de direções de referência
MAX_NFE = 2000                 # 100 gerações x 20 indivíduos
N_SPLITS_BUSCA = 3             # GroupKFold interno (apenas nas estações DEV)
SEED_BASE = 100


# ==============================================================================
# 1. CARREGAMENTO E DIVISÃO ESPACIAL ESTRATIFICADA 80/20
# ==============================================================================
def carregar_e_dividir_dados(caminho: Path, filtro_regiao: str | None):
    PASTA_SAIDA.mkdir(exist_ok=True)
    pf = pq.ParquetFile(caminho)
    todas_colunas = pf.schema_arrow.names

    colunas_excluir = {
        "datetime_utc",
        "estacao",
        "codigo_estacao",
        "uf",
        "regiao",
        "radiacao_wm2",
        "kt",
        "vento_dir_gr",
    }
    features = [c for c in todas_colunas if c not in colunas_excluir]
    colunas_leitura = [
        "codigo_estacao",
        "regiao",
        "kt",
        "radiacao_wm2",
        "radiacao_extraterrestre_wm2",
    ] + features

    print(f"Indexando metadados das estações em {caminho}...")
    meta_lotes = []
    for batch in pf.iter_batches(
        batch_size=TAMANHO_LOTE,
        columns=["codigo_estacao", "estacao", "uf", "regiao", "altitude", "distancia_litoral_km"],
        use_threads=False,
    ):
        df_b = batch.to_pandas()
        if filtro_regiao:
            df_b = df_b[df_b["regiao"] == filtro_regiao]
        if not df_b.empty:
            meta_lotes.append(df_b)

    df_meta = pd.concat(meta_lotes, ignore_index=True)
    del meta_lotes
    gc.collect()

    info_estacoes = (
        df_meta.groupby("codigo_estacao", as_index=False)
        .agg(
            estacao=("estacao", "first"),
            uf=("uf", "first"),
            regiao=("regiao", "first"),
            altitude_m=("altitude", "mean"),
            dist_litoral_km=("distancia_litoral_km", "mean"),
            n_registros=("codigo_estacao", "count"),
        )
        .sort_values("codigo_estacao")
        .reset_index(drop=True)
    )

    if ARQUIVO_SPLIT.exists():
        print(f"Reutilizando split espacial existente em '{ARQUIVO_SPLIT}'...")
        df_split = pd.read_csv(ARQUIVO_SPLIT, sep=";", decimal=",")
        mapa_split = dict(zip(df_split["codigo_estacao"], df_split["split"]))
    else:
        sss = StratifiedShuffleSplit(
            n_splits=1, test_size=TEST_SIZE_ESTACOES, random_state=SEED_SPLIT
        )
        idx_dev_est, idx_test_est = next(sss.split(info_estacoes, info_estacoes["uf"]))
        info_estacoes["split"] = "DEV"
        info_estacoes.loc[idx_test_est, "split"] = "BLIND_TEST"
        info_estacoes.to_csv(ARQUIVO_SPLIT, index=False, sep=";", decimal=",")
        mapa_split = dict(zip(info_estacoes["codigo_estacao"], info_estacoes["split"]))
        print(f"Novo split espacial salvo em '{ARQUIVO_SPLIT}'.")

    est_dev = sorted([c for c, s in mapa_split.items() if s == "DEV"])
    est_blind = sorted([c for c, s in mapa_split.items() if s == "BLIND_TEST"])

    is_dev_row = df_meta["codigo_estacao"].map(mapa_split).eq("DEV").to_numpy()
    n_dev = int(is_dev_row.sum())
    n_blind = int((~is_dev_row).sum())

    mapa_dev = {c: i for i, c in enumerate(est_dev)}
    mapa_blind = {c: i for i, c in enumerate(est_blind)}

    grupos_dev = df_meta.loc[is_dev_row, "codigo_estacao"].map(mapa_dev).to_numpy(dtype=np.int16)
    grupos_blind = df_meta.loc[~is_dev_row, "codigo_estacao"].map(mapa_blind).to_numpy(dtype=np.int16)

    del df_meta
    gc.collect()

    print(
        f"Divisão Espacial 80/20 -> DEV: {len(est_dev)} estações ({n_dev:,} reg.) | "
        f"BLIND_TEST: {len(est_blind)} estações ({n_blind:,} reg.)"
    )

    X_dev = np.empty((n_dev, len(features)), dtype=np.float32)
    y_kt_dev = np.empty(n_dev, dtype=np.float32)
    y_wm2_dev = np.empty(n_dev, dtype=np.float32)
    g0_dev = np.empty(n_dev, dtype=np.float32)

    X_blind = np.empty((n_blind, len(features)), dtype=np.float32)
    y_kt_blind = np.empty(n_blind, dtype=np.float32)
    y_wm2_blind = np.empty(n_blind, dtype=np.float32)
    g0_blind = np.empty(n_blind, dtype=np.float32)

    cur_dev = 0
    cur_blind = 0
    for batch in pf.iter_batches(batch_size=TAMANHO_LOTE, columns=colunas_leitura, use_threads=False):
        df_b = batch.to_pandas()
        if filtro_regiao:
            df_b = df_b[df_b["regiao"] == filtro_regiao]
        if df_b.empty:
            continue

        mask_d = df_b["codigo_estacao"].map(mapa_split).eq("DEV").to_numpy()
        df_d = df_b[mask_d]
        df_t = df_b[~mask_d]

        if not df_d.empty:
            fim = cur_dev + len(df_d)
            X_dev[cur_dev:fim] = df_d[features].to_numpy(dtype=np.float32)
            y_kt_dev[cur_dev:fim] = df_d["kt"].to_numpy(dtype=np.float32)
            y_wm2_dev[cur_dev:fim] = df_d["radiacao_wm2"].to_numpy(dtype=np.float32)
            g0_dev[cur_dev:fim] = df_d["radiacao_extraterrestre_wm2"].to_numpy(dtype=np.float32)
            cur_dev = fim

        if not df_t.empty:
            fim = cur_blind + len(df_t)
            X_blind[cur_blind:fim] = df_t[features].to_numpy(dtype=np.float32)
            y_kt_blind[cur_blind:fim] = df_t["kt"].to_numpy(dtype=np.float32)
            y_wm2_blind[cur_blind:fim] = df_t["radiacao_wm2"].to_numpy(dtype=np.float32)
            g0_blind[cur_blind:fim] = df_t["radiacao_extraterrestre_wm2"].to_numpy(dtype=np.float32)
            cur_blind = fim

    gc.collect()
    return {
        "X_dev": X_dev,
        "y_kt_dev": y_kt_dev,
        "y_wm2_dev": y_wm2_dev,
        "g0_dev": g0_dev,
        "grupos_dev": grupos_dev,
        "est_dev": est_dev,
        "X_blind": X_blind,
        "y_kt_blind": y_kt_blind,
        "y_wm2_blind": y_wm2_blind,
        "g0_blind": g0_blind,
        "grupos_blind": grupos_blind,
        "est_blind": est_blind,
        "features": features,
        "info_estacoes": info_estacoes.set_index("codigo_estacao"),
    }


# ==============================================================================
# 2. AVALIADOR DOS 4 OBJETIVOS (BUSCA INTERNA 3-FOLD NAS ESTAÇÕES DEV)
# ==============================================================================
def avaliar_modelo_4obj(params: dict, dados: dict, n_splits: int, seed: int) -> dict:
    t_inicio_total = time.perf_counter()
    gkf = GroupKFold(n_splits=n_splits)

    X_sub = dados["X_dev"][:, params["idx_features"]]
    y_kt = dados["y_kt_dev"]
    y_wm2 = dados["y_wm2_dev"]
    g0 = dados["g0_dev"]
    grupos_id = dados["grupos_dev"]

    rmses, maes, r2s = [], [], []
    folhas_folds, memoria_mb_folds, inferencia_ms_100k_folds = [], [], []

    for idx_treino, idx_teste in gkf.split(X_sub, y_kt, grupos_id):
        rf = RandomForestRegressor(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            min_samples_leaf=params["min_samples_leaf"],
            max_features=params["max_features"],
            max_samples=params["max_samples"],
            n_jobs=-1,
            random_state=seed,
        )
        rf.fit(X_sub[idx_treino], y_kt[idx_treino])

        total_folhas = sum(arvore.get_n_leaves() for arvore in rf.estimators_)
        folhas_folds.append(total_folhas)

        bytes_modelo = len(pickle.dumps(rf, protocol=pickle.HIGHEST_PROTOCOL))
        memoria_mb_folds.append(bytes_modelo / (1024.0 * 1024.0))

        kt_pred = np.empty(len(idx_teste), dtype=np.float32)
        tempo_pred_s = 0.0
        for ini in range(0, len(idx_teste), TAMANHO_LOTE):
            fatia = idx_teste[ini : ini + TAMANHO_LOTE]
            X_lote = X_sub[fatia]
            t0_pred = time.perf_counter()
            pred_lote = rf.predict(X_lote)
            tempo_pred_s += time.perf_counter() - t0_pred
            kt_pred[ini : ini + len(fatia)] = np.clip(pred_lote, 0.0, 1.0)

        ms_por_100k = (tempo_pred_s * 1000.0) * (100_000.0 / len(idx_teste))
        inferencia_ms_100k_folds.append(ms_por_100k)

        y_real = y_wm2[idx_teste].astype(np.float64)
        y_pred = kt_pred.astype(np.float64) * g0[idx_teste].astype(np.float64)

        rmses.append(np.sqrt(mean_squared_error(y_real, y_pred)))
        maes.append(mean_absolute_error(y_real, y_pred))
        r2s.append(r2_score(y_real, y_pred))

        del rf
        gc.collect()

    return {
        "rmse_wm2": float(np.mean(rmses)),
        "mae_wm2": float(np.mean(maes)),
        "r2": float(np.mean(r2s)),
        "total_folhas": float(np.mean(folhas_folds)),
        "memoria_mb": float(np.mean(memoria_mb_folds)),
        "inferencia_ms_100k": float(np.mean(inferencia_ms_100k_folds)),
        "tempo_total_s": round(time.perf_counter() - t_inicio_total, 1),
    }


# ==============================================================================
# 3. DEFINIÇÃO DO PROBLEMA E CHECKPOINT INDEPENDENTE DO PYMOO
# ==============================================================================
class PopulacaoInicialFixa(Sampling):
    def __init__(self, X_init: np.ndarray):
        super().__init__()
        self.X_init = X_init

    def _do(self, problem, n_samples, **kwargs):
        return self.X_init.copy()


class ProblemaOtimizacaoRF4Obj(ElementwiseProblem):
    def __init__(
        self,
        dados: dict,
        run_id: int,
        seed_run: int,
        nfe_inicial: int = 0,
        cache_inicial: dict | None = None,
        historico_inicial: list | None = None,
        pular_registro: int = 0,
    ):
        self.dados = dados
        self.features = dados["features"]
        self.n_feat = len(self.features)
        self.run_id = run_id
        self.seed_run = seed_run

        self.nfe = nfe_inicial
        self.cache = cache_inicial if cache_inicial is not None else {}
        self.historico = historico_inicial if historico_inicial is not None else []
        self._pular_registro = pular_registro

        xl = np.array([15.0, 6.0, 20.0, 0.15, 0.01] + [0.0] * self.n_feat, dtype=np.float64)
        xu = np.array([100.0, 18.0, 150.0, 0.70, 0.08] + [1.0] * self.n_feat, dtype=np.float64)
        super().__init__(n_var=5 + self.n_feat, n_obj=4, n_ieq_constr=0, xl=xl, xu=xu)

    def decodificar_genes(self, x: np.ndarray) -> dict:
        n_est = int(np.round(x[0]))
        depth = int(np.round(x[1]))
        min_leaf = int(np.round(x[2]))
        max_feat = round(float(x[3]), 3)
        max_samp = round(float(x[4]), 4)

        bits = (x[5:] >= 0.5).astype(int)
        if bits.sum() < 6:
            top6 = np.argsort(-x[5:])[:6]
            bits[top6] = 1

        idx_features = np.where(bits == 1)[0]
        return {
            "n_estimators": n_est,
            "max_depth": depth,
            "min_samples_leaf": min_leaf,
            "max_features": max_feat,
            "max_samples": max_samp,
            "idx_features": idx_features,
            "n_features_ativas": len(idx_features),
            "features_nomes": [self.features[i] for i in idx_features],
            "chave_cache": (n_est, depth, min_leaf, max_feat, max_samp, tuple(bits.tolist())),
        }

    def _evaluate(self, x, out, *args, **kwargs):
        params = self.decodificar_genes(x)
        chave = params["chave_cache"]

        if chave in self.cache:
            res = self.cache[chave].copy()
            cache_hit = 1
        else:
            res = avaliar_modelo_4obj(
                params,
                self.dados,
                n_splits=N_SPLITS_BUSCA,
                seed=self.seed_run,
            )
            self.cache[chave] = res.copy()
            cache_hit = 0

        out["F"] = np.array([
            res["rmse_wm2"],
            res["total_folhas"],
            res["memoria_mb"],
            res["inferencia_ms_100k"],
        ], dtype=np.float64)

        # Na retomada, a população inicial já foi contabilizada no checkpoint anterior
        if self._pular_registro > 0:
            self._pular_registro -= 1
            return

        self.nfe += 1
        geracao = (self.nfe - 1) // TAMANHO_POPULACAO
        registro = {
            "run_id": self.run_id,
            "nfe": self.nfe,
            "geracao": geracao,
            "cache_hit": cache_hit,
            "rmse_wm2": res["rmse_wm2"],
            "mae_wm2": res["mae_wm2"],
            "r2": res["r2"],
            "total_folhas": res["total_folhas"],
            "memoria_mb": res["memoria_mb"],
            "inferencia_ms_100k": res["inferencia_ms_100k"],
            "n_estimators": params["n_estimators"],
            "max_depth": params["max_depth"],
            "min_samples_leaf": params["min_samples_leaf"],
            "max_features": params["max_features"],
            "max_samples": params["max_samples"],
            "n_features_ativas": params["n_features_ativas"],
            "tempo_total_s": res["tempo_total_s"],
            "features_selecionadas": ",".join(params["features_nomes"]),
        }
        self.historico.append(registro)

        tag_cache = " [CACHE]" if cache_hit else ""
        print(
            f"[Run {self.run_id:02d}/{NUM_EXECUCOES:02d} | Gen {geracao:03d} | NFE {self.nfe:04d}/{MAX_NFE:04d}]{tag_cache} "
            f"RMSE: {res['rmse_wm2']:6.2f} W/m² | Folhas: {int(res['total_folhas']):7,d} | "
            f"Mem: {res['memoria_mb']:5.2f} MB | Inf: {res['inferencia_ms_100k']:6.1f} ms | "
            f"({res['tempo_total_s']:4.1f}s)"
        )


def salvar_checkpoint_run(algoritmo, arquivo_ckpt: Path, arquivo_csv: Path):
    df_run = pd.DataFrame(algoritmo.problem.historico)
    df_run.to_csv(arquivo_csv, index=False, sep=";", decimal=",")

    estado_ckpt = {
        "X_pop": algoritmo.pop.get("X").copy(),
        "nfe_done": algoritmo.problem.nfe,
        "cache": algoritmo.problem.cache,
        "historico": algoritmo.problem.historico,
    }
    tmp_ckpt = arquivo_ckpt.with_suffix(".pkl.tmp")
    with open(tmp_ckpt, "wb") as f:
        pickle.dump(estado_ckpt, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp_ckpt.replace(arquivo_ckpt)


def filtrar_nao_dominados(F: np.ndarray) -> np.ndarray:
    n = len(F)
    is_pareto = np.ones(n, dtype=bool)
    for i in range(n):
        if not is_pareto[i]:
            continue
        dominado = np.all(F <= F[i], axis=1) & np.any(F < F[i], axis=1)
        if np.any(dominado):
            is_pareto[i] = False
    return is_pareto


# ==============================================================================
# 4. AVALIAÇÃO FINAL CEGA (TREINO EM 100% DEV -> TESTE NAS 30 ESTAÇÕES BLIND)
# ==============================================================================
def avaliar_modelo_cego(nome_modelo: str, params: dict, dados: dict, seed: int = 100):
    print(f"Treinando '{nome_modelo}' em 100% DEV e avaliando no Blind Test (30 estações)...")
    t0 = time.perf_counter()

    idx_f = params["idx_features"]
    X_tr = dados["X_dev"][:, idx_f]
    y_tr = dados["y_kt_dev"]
    X_te = dados["X_blind"][:, idx_f]
    y_te_wm2 = dados["y_wm2_blind"].astype(np.float64)
    g0_te = dados["g0_blind"].astype(np.float64)

    rf = RandomForestRegressor(
        n_estimators=params["n_estimators"],
        max_depth=params["max_depth"],
        min_samples_leaf=params["min_samples_leaf"],
        max_features=params["max_features"],
        max_samples=params["max_samples"],
        n_jobs=-1,
        random_state=seed,
    )
    rf.fit(X_tr, y_tr)

    total_folhas = int(sum(arvore.get_n_leaves() for arvore in rf.estimators_))
    memoria_mb = len(pickle.dumps(rf, protocol=pickle.HIGHEST_PROTOCOL)) / (1024.0 * 1024.0)

    kt_pred = np.empty(len(X_te), dtype=np.float32)
    tempo_pred_s = 0.0
    for ini in range(0, len(X_te), TAMANHO_LOTE):
        X_lote = X_te[ini : ini + TAMANHO_LOTE]
        t0_p = time.perf_counter()
        pred_lote = rf.predict(X_lote)
        tempo_pred_s += time.perf_counter() - t0_p
        kt_pred[ini : ini + len(X_lote)] = np.clip(pred_lote, 0.0, 1.0)

    ms_100k = (tempo_pred_s * 1000.0) * (100_000.0 / len(X_te))
    y_pred_wm2 = kt_pred.astype(np.float64) * g0_te

    rmse_global = float(np.sqrt(mean_squared_error(y_te_wm2, y_pred_wm2)))
    mae_global = float(mean_absolute_error(y_te_wm2, y_pred_wm2))
    r2_global = float(r2_score(y_te_wm2, y_pred_wm2))

    df_est = pd.DataFrame({
        "est_id": dados["grupos_blind"],
        "y_real": y_te_wm2,
        "y_pred": y_pred_wm2,
    })

    linhas_est = []
    for est_id, grp in df_est.groupby("est_id"):
        cod = dados["est_blind"][est_id]
        meta = dados["info_estacoes"].loc[cod]
        linhas_est.append({
            "modelo": nome_modelo,
            "codigo_estacao": cod,
            "estacao": meta["estacao"],
            "uf": meta["uf"],
            "n_registros": len(grp),
            "rmse_wm2": float(np.sqrt(mean_squared_error(grp["y_real"], grp["y_pred"]))),
            "mae_wm2": float(mean_absolute_error(grp["y_real"], grp["y_pred"])),
            "r2": float(r2_score(grp["y_real"], grp["y_pred"])),
        })

    df_est_res = pd.DataFrame(linhas_est)
    tempo_total = time.perf_counter() - t0

    del rf
    gc.collect()

    resumo = {
        "modelo": nome_modelo,
        "n_estimators": params["n_estimators"],
        "max_depth": params["max_depth"],
        "min_samples_leaf": params["min_samples_leaf"],
        "max_features": params["max_features"],
        "max_samples": params["max_samples"],
        "n_features": len(idx_f),
        "global_rmse_wm2": round(rmse_global, 2),
        "global_mae_wm2": round(mae_global, 2),
        "global_r2": round(r2_global, 4),
        "est_rmse_wm2": f"{df_est_res['rmse_wm2'].mean():.2f} ± {df_est_res['rmse_wm2'].std():.2f}",
        "est_mae_wm2": f"{df_est_res['mae_wm2'].mean():.2f} ± {df_est_res['mae_wm2'].std():.2f}",
        "est_r2": f"{df_est_res['r2'].mean():.4f} ± {df_est_res['r2'].std():.4f}",
        "total_folhas": total_folhas,
        "memoria_mb": round(memoria_mb, 2),
        "inferencia_ms_100k": round(ms_100k, 1),
        "tempo_treino_teste_s": round(tempo_total, 1),
    }
    return resumo, df_est_res


# ==============================================================================
# 5. PIPELINE PRINCIPAL
# ==============================================================================
if __name__ == "__main__":
    if not ARQUIVO_PARQUET.exists():
        raise FileNotFoundError(f"Arquivo '{ARQUIVO_PARQUET}' não encontrado.")

    dados = carregar_e_dividir_dados(ARQUIVO_PARQUET, FILTRO_REGIAO)
    features = dados["features"]

    ref_dirs = get_reference_directions("das-dennis", 4, n_partitions=PARTICOES_DAS_DENNIS)
    print(
        f"\nNSGA-III: {len(ref_dirs)} direções de referência | "
        f"{NUM_EXECUCOES} runs x {MAX_NFE} NFE ({MAX_NFE // TAMANHO_POPULACAO} gerações)\n"
    )

    todos_dfs = []
    for run_id in range(1, NUM_EXECUCOES + 1):
        arquivo_csv = PASTA_SAIDA / f"run_{run_id:02d}_avaliacoes.csv"
        arquivo_ckpt = PASTA_SAIDA / f"run_{run_id:02d}_checkpoint.pkl"
        seed_run = SEED_BASE + run_id * 17

        if arquivo_csv.exists():
            df_ex = pd.read_csv(arquivo_csv, sep=";", decimal=",")
            if len(df_ex) >= MAX_NFE:
                print(f"[Run {run_id:02d}/{NUM_EXECUCOES:02d}] Já concluída ({len(df_ex)} NFE). Carregando...")
                todos_dfs.append(df_ex)
                continue

        if arquivo_ckpt.exists():
            with open(arquivo_ckpt, "rb") as f:
                ckpt = pickle.load(f)
            X_pop = ckpt["X_pop"]
            nfe_done = int(ckpt["nfe_done"])
            nfe_restantes = MAX_NFE - nfe_done
            print(
                f"\n>>> RETOMANDO Run {run_id:02d}/{NUM_EXECUCOES:02d} a partir da NFE {nfe_done}/{MAX_NFE} <<<"
            )
            problema = ProblemaOtimizacaoRF4Obj(
                dados,
                run_id,
                seed_run,
                nfe_inicial=nfe_done,
                cache_inicial=ckpt["cache"],
                historico_inicial=ckpt["historico"],
                pular_registro=len(X_pop),
            )
            sampling_inicial = PopulacaoInicialFixa(X_pop)
            limite_eval = len(X_pop) + nfe_restantes
            seed_exec = seed_run + nfe_done
        else:
            print(f"\n=== INICIANDO Run {run_id:02d}/{NUM_EXECUCOES:02d} (Seed={seed_run}) ===")
            problema = ProblemaOtimizacaoRF4Obj(dados, run_id, seed_run)
            sampling_inicial = FloatRandomSampling()
            limite_eval = MAX_NFE
            seed_exec = seed_run

        algoritmo = NSGA3(
            ref_dirs=ref_dirs,
            pop_size=TAMANHO_POPULACAO,
            sampling=sampling_inicial,
            crossover=SBX(prob=0.9, eta=15),
            mutation=PM(eta=20),
            eliminate_duplicates=True,
        )
        algoritmo.setup(
            problema,
            termination=get_termination("n_eval", limite_eval),
            seed=seed_exec,
            verbose=False,
        )

        while algoritmo.has_next():
            algoritmo.next()
            salvar_checkpoint_run(algoritmo, arquivo_ckpt, arquivo_csv)

        df_run = pd.read_csv(arquivo_csv, sep=";", decimal=",")
        todos_dfs.append(df_run)

    # Consolidação global das runs
    df_global = pd.concat(todos_dfs, ignore_index=True)
    df_global.to_csv(PASTA_SAIDA / "todas_execucoes_holdout_consolidadas.csv", index=False, sep=";", decimal=",")

    cols_obj = ["rmse_wm2", "total_folhas", "memoria_mb", "inferencia_ms_100k"]
    F_global = df_global[cols_obj].to_numpy(dtype=np.float64)
    f_min = F_global.min(axis=0)
    f_max = F_global.max(axis=0)

    # Calcula HV final por run para identificar a run mediana (Item 15 da revisão)
    hv_calc = HV(ref_point=np.array([1.1, 1.1, 1.1, 1.1]))
    resumo_hv = []
    for run_id, grp in df_global.groupby("run_id"):
        F_r = grp[cols_obj].to_numpy(dtype=np.float64)
        mask_r = filtrar_nao_dominados(F_r)
        F_r_norm = (F_r[mask_r] - f_min) / np.maximum(f_max - f_min, 1e-9)
        hv_val = float(hv_calc(F_r_norm))
        resumo_hv.append({"run_id": int(run_id), "hv_final": hv_val, "n_pareto_run": int(mask_r.sum())})

    df_hv = pd.DataFrame(resumo_hv).sort_values("hv_final")
    df_hv.to_csv(PASTA_SAIDA / "resumo_hv_por_run.csv", index=False, sep=";", decimal=",")
    run_mediana_id = int(df_hv.iloc[len(df_hv) // 2]["run_id"])

    # Salva fronteira da run mediana (Item 15)
    df_med = df_global[df_global["run_id"] == run_mediana_id].copy()
    mask_med = filtrar_nao_dominados(df_med[cols_obj].to_numpy(dtype=np.float64))
    df_med[mask_med].sort_values("rmse_wm2").to_csv(
        PASTA_SAIDA / "fronteira_pareto_run_mediana.csv", index=False, sep=";", decimal=","
    )

    # Fronteira de Pareto Global consolidada
    mask_pareto = filtrar_nao_dominados(F_global)
    df_pareto_global = (
        df_global[mask_pareto]
        .drop_duplicates(
            subset=["n_estimators", "max_depth", "min_samples_leaf", "max_features", "max_samples", "n_features_ativas"]
        )
        .sort_values("rmse_wm2")
        .reset_index(drop=True)
    )
    df_pareto_global.to_csv(PASTA_SAIDA / "fronteira_pareto_holdout_4obj.csv", index=False, sep=";", decimal=",")

    # Seleção objetiva do ponto de compromisso 4D (menor distância euclidiana normalizada ao Ideal)
    F_p = df_pareto_global[cols_obj].to_numpy(dtype=np.float64)
    F_p_norm = (F_p - F_p.min(axis=0)) / np.maximum(F_p.max(axis=0) - F_p.min(axis=0), 1e-9)
    idx_joelho = int(np.argmin(np.linalg.norm(F_p_norm, axis=1)))
    eleito = df_pareto_global.iloc[idx_joelho]
    extremo_prec = df_pareto_global.iloc[0]
    extremo_leve = df_pareto_global.iloc[int(np.argmin(df_pareto_global["memoria_mb"]))]

    print("\n" + "=" * 95)
    print(f"FRONTEIRA GLOBAL: {len(df_pareto_global)} SOLUÇÕES | RUN MEDIANA DE HV: Run {run_mediana_id:02d}")
    print("=" * 95)

    def montar_params(linha):
        feats = str(linha["features_selecionadas"]).split(",")
        return {
            "n_estimators": int(linha["n_estimators"]),
            "max_depth": int(linha["max_depth"]),
            "min_samples_leaf": int(linha["min_samples_leaf"]),
            "max_features": float(linha["max_features"]),
            "max_samples": float(linha["max_samples"]),
            "idx_features": np.array([features.index(f) for f in feats]),
        }

    params_baseline = {
        "n_estimators": 100,
        "max_depth": 18,
        "min_samples_leaf": 10,
        "max_features": 0.33,
        "max_samples": 0.15,
        "idx_features": np.arange(len(features)),
    }

    modelos_avaliar = [
        ("RF Baseline (100 arv, 42 vars)", params_baseline),
        ("NSGA-III Max Precisao", montar_params(extremo_prec)),
        ("NSGA-III Compromisso 4D (Eleito)", montar_params(eleito)),
        ("NSGA-III Ultraleve", montar_params(extremo_leve)),
    ]

    resumos_cegos = []
    estacoes_cegas = []
    for nome, prm in modelos_avaliar:
        res_m, df_est_m = avaliar_modelo_cego(nome, prm, dados, seed=SEED_BASE)
        resumos_cegos.append(res_m)
        estacoes_cegas.append(df_est_m)

    df_res_cego = pd.DataFrame(resumos_cegos)
    df_est_cego = pd.concat(estacoes_cegas, ignore_index=True)
    df_res_cego.to_csv(PASTA_SAIDA / "comparacao_final_blind_test.csv", index=False, sep=";", decimal=",")
    df_est_cego.to_csv(PASTA_SAIDA / "erros_por_estacao_blind_test.csv", index=False, sep=";", decimal=",")

    print("\n" + "=" * 95)
    print("AVALIAÇÃO FINAL CEGA NAS 30 ESTAÇÕES INÉDITAS (TREINO EM 119 ESTAÇÕES DEV)")
    print("=" * 95)
    print(df_res_cego.to_string(index=False))