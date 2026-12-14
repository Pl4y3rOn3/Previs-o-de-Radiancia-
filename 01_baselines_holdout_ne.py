import gc
from pathlib import Path
import pickle
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import RobustScaler

# Reutiliza o carregador e o split exato do script NSGA-III
from importlib.util import module_from_spec, spec_from_file_location

PASTA_SAIDA = Path("resultados_holdout")
TAMANHO_LOTE = 500_000
SEED = 42


def carregar_modulo_nsga3():
    caminho = Path("02_nsga3_holdout_100gen.py")
    spec = spec_from_file_location("mod_nsga3", caminho)
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def preparar_matriz_mlp(X_tr: np.ndarray, X_te: np.ndarray, idx_chuva: int | None):
    """Imputa e escala em float32 por blocos para evitar pico de RAM em 16 GB."""
    X_tr_mlp = X_tr.copy()
    X_te_mlp = X_te.copy()

    if idx_chuva is not None:
        X_tr_mlp[:, idx_chuva] = np.log1p(np.maximum(0.0, X_tr_mlp[:, idx_chuva]))
        X_te_mlp[:, idx_chuva] = np.log1p(np.maximum(0.0, X_te_mlp[:, idx_chuva]))

    # Ajuste em amostra de até 1.5M linhas para estatísticas estáveis sem estourar memória
    n_fit = min(len(X_tr_mlp), 1_500_000)
    rng = np.random.default_rng(SEED)
    idx_fit = rng.choice(len(X_tr_mlp), size=n_fit, replace=False) if len(X_tr_mlp) > n_fit else slice(None)

    imputer = SimpleImputer(strategy="median")
    imputer.fit(X_tr_mlp[idx_fit])
    for ini in range(0, len(X_tr_mlp), TAMANHO_LOTE):
        X_tr_mlp[ini : ini + TAMANHO_LOTE] = imputer.transform(X_tr_mlp[ini : ini + TAMANHO_LOTE]).astype(np.float32)
    for ini in range(0, len(X_te_mlp), TAMANHO_LOTE):
        X_te_mlp[ini : ini + TAMANHO_LOTE] = imputer.transform(X_te_mlp[ini : ini + TAMANHO_LOTE]).astype(np.float32)

    scaler = RobustScaler()
    scaler.fit(X_tr_mlp[idx_fit])
    for ini in range(0, len(X_tr_mlp), TAMANHO_LOTE):
        X_tr_mlp[ini : ini + TAMANHO_LOTE] = scaler.transform(X_tr_mlp[ini : ini + TAMANHO_LOTE]).astype(np.float32)
    for ini in range(0, len(X_te_mlp), TAMANHO_LOTE):
        X_te_mlp[ini : ini + TAMANHO_LOTE] = scaler.transform(X_te_mlp[ini : ini + TAMANHO_LOTE]).astype(np.float32)

    return X_tr_mlp, X_te_mlp


def calcular_pesos_mlp(grupos_tr: np.ndarray) -> np.ndarray:
    vals, counts = np.unique(grupos_tr, return_counts=True)
    mapa_cnt = dict(zip(vals, counts))
    cnt_por_linha = np.vectorize(mapa_cnt.get)(grupos_tr).astype(np.float64)
    pesos = 1.0 / np.sqrt(cnt_por_linha)
    pesos /= pesos.mean()
    return pesos.astype(np.float32)


def predizer_em_lotes(modelo, X_te: np.ndarray):
    kt_pred = np.empty(len(X_te), dtype=np.float32)
    tempo_pred_s = 0.0
    for ini in range(0, len(X_te), TAMANHO_LOTE):
        X_lote = X_te[ini : ini + TAMANHO_LOTE]
        t0 = time.perf_counter()
        pred = modelo.predict(X_lote)
        tempo_pred_s += time.perf_counter() - t0
        kt_pred[ini : ini + len(X_lote)] = np.clip(pred, 0.0, 1.0)
    ms_100k = (tempo_pred_s * 1000.0) * (100_000.0 / len(X_te))
    return kt_pred, ms_100k


def instanciar_modelo(nome: str):
    if nome == "Random Forest":
        return RandomForestRegressor(
            n_estimators=100,
            max_depth=18,
            min_samples_leaf=10,
            max_features=0.33,
            max_samples=0.15,
            n_jobs=-1,
            random_state=SEED,
        )
    if nome == "LightGBM":
        return lgb.LGBMRegressor(
            objective="regression",
            metric="rmse",
            n_estimators=600,
            learning_rate=0.05,
            num_leaves=63,
            max_depth=10,
            min_child_samples=200,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.7,
            reg_alpha=1.0,
            reg_lambda=5.0,
            n_jobs=-1,
            random_state=SEED,
            verbose=-1,
        )
    if nome == "MLP":
        return MLPRegressor(
            hidden_layer_sizes=(128, 64, 32),
            activation="relu",
            solver="adam",
            alpha=0.25,
            batch_size=2048,
            learning_rate_init=1e-3,
            max_iter=45,
            early_stopping=False,
            random_state=SEED,
            verbose=False,
        )
    raise ValueError(f"Modelo desconhecido: {nome}")


if __name__ == "__main__":
    mod = carregar_modulo_nsga3()
    dados = mod.carregar_e_dividir_dados(mod.ARQUIVO_PARQUET, mod.FILTRO_REGIAO)
    features = dados["features"]
    idx_chuva = features.index("precipitacao_mm") if "precipitacao_mm" in features else None

    modelos_lista = ["Random Forest", "LightGBM", "MLP"]

    # ==========================================================================
    # PARTE A: 5-FOLD ESPACIAL NAS 119 ESTAÇÕES DEV (BOXPLOT DE 119 ESTAÇÕES)
    # ==========================================================================
    gkf = GroupKFold(n_splits=5)
    folds_res, estacoes_dev_res = [], []

    for nome_m in modelos_lista:
        print(f"\n=== [PARTE A - 5-Fold DEV] Avaliando {nome_m} ===")
        for fold, (idx_tr, idx_te) in enumerate(gkf.split(dados["X_dev"], dados["y_kt_dev"], dados["grupos_dev"]), start=1):
            t0 = time.perf_counter()
            modelo = instanciar_modelo(nome_m)

            if nome_m == "MLP":
                X_tr_m, X_te_m = preparar_matriz_mlp(dados["X_dev"][idx_tr], dados["X_dev"][idx_te], idx_chuva)
                pesos = calcular_pesos_mlp(dados["grupos_dev"][idx_tr])
                try:
                    modelo.fit(X_tr_m, dados["y_kt_dev"][idx_tr], sample_weight=pesos)
                except TypeError:
                    modelo.fit(X_tr_m, dados["y_kt_dev"][idx_tr])
                kt_pred, ms_100k = predizer_em_lotes(modelo, X_te_m)
                del X_tr_m, X_te_m, pesos
            else:
                modelo.fit(dados["X_dev"][idx_tr], dados["y_kt_dev"][idx_tr])
                kt_pred, ms_100k = predizer_em_lotes(modelo, dados["X_dev"][idx_te])

            mem_mb = len(pickle.dumps(modelo, protocol=pickle.HIGHEST_PROTOCOL)) / (1024.0 * 1024.0)
            y_real = dados["y_wm2_dev"][idx_te].astype(np.float64)
            y_pred = kt_pred.astype(np.float64) * dados["g0_dev"][idx_te].astype(np.float64)

            rmse_f = float(np.sqrt(mean_squared_error(y_real, y_pred)))
            mae_f = float(mean_absolute_error(y_real, y_pred))
            r2_f = float(r2_score(y_real, y_pred))
            dur = time.perf_counter() - t0

            folds_res.append({
                "modelo": nome_m,
                "fold": fold,
                "rmse_wm2": rmse_f,
                "mae_wm2": mae_f,
                "r2": r2_f,
                "memoria_mb": round(mem_mb, 2),
                "inferencia_ms_100k": round(ms_100k, 1),
                "tempo_s": round(dur, 1),
            })
            print(f"[{nome_m} | Fold {fold}/5] RMSE: {rmse_f:.2f} | MAE: {mae_f:.2f} | R²: {r2_f:.4f} ({dur:.1f}s)")

            df_f = pd.DataFrame({"est_id": dados["grupos_dev"][idx_te], "y_real": y_real, "y_pred": y_pred})
            for est_id, grp in df_f.groupby("est_id"):
                cod = dados["est_dev"][est_id]
                meta = dados["info_estacoes"].loc[cod]
                estacoes_dev_res.append({
                    "modelo": nome_m,
                    "codigo_estacao": cod,
                    "estacao": meta["estacao"],
                    "uf": meta["uf"],
                    "n_registros": len(grp),
                    "rmse_wm2": float(np.sqrt(mean_squared_error(grp["y_real"], grp["y_pred"]))),
                    "mae_wm2": float(mean_absolute_error(grp["y_real"], grp["y_pred"])),
                    "r2": float(r2_score(grp["y_real"], grp["y_pred"])),
                })

            del modelo
            gc.collect()

    df_folds = pd.DataFrame(folds_res)
    df_est_dev = pd.DataFrame(estacoes_dev_res)
    df_folds.to_csv(PASTA_SAIDA / "baselines_dev_5fold_folds.csv", index=False, sep=";", decimal=",")
    df_est_dev.to_csv(PASTA_SAIDA / "baselines_dev_5fold_estacoes.csv", index=False, sep=";", decimal=",")

    # ==========================================================================
    # PARTE B: TREINO EM 100% DEV -> TESTE CEGO NAS 30 ESTAÇÕES BLIND_TEST
    # ==========================================================================
    blind_resumos, blind_estacoes = [], []
    for nome_m in modelos_lista:
        print(f"\n=== [PARTE B - Blind Test] Treinando {nome_m} em 119 DEV -> 30 BLIND ===")
        t0 = time.perf_counter()
        modelo = instanciar_modelo(nome_m)

        if nome_m == "MLP":
            X_tr_m, X_te_m = preparar_matriz_mlp(dados["X_dev"], dados["X_blind"], idx_chuva)
            pesos = calcular_pesos_mlp(dados["grupos_dev"])
            try:
                modelo.fit(X_tr_m, dados["y_kt_dev"], sample_weight=pesos)
            except TypeError:
                modelo.fit(X_tr_m, dados["y_kt_dev"])
            kt_pred, ms_100k = predizer_em_lotes(modelo, X_te_m)
            del X_tr_m, X_te_m, pesos
        else:
            modelo.fit(dados["X_dev"], dados["y_kt_dev"])
            kt_pred, ms_100k = predizer_em_lotes(modelo, dados["X_blind"])

        mem_mb = len(pickle.dumps(modelo, protocol=pickle.HIGHEST_PROTOCOL)) / (1024.0 * 1024.0)
        y_real = dados["y_wm2_blind"].astype(np.float64)
        y_pred = kt_pred.astype(np.float64) * dados["g0_blind"].astype(np.float64)
        dur = time.perf_counter() - t0

        df_b = pd.DataFrame({"est_id": dados["grupos_blind"], "y_real": y_real, "y_pred": y_pred})
        est_list = []
        for est_id, grp in df_b.groupby("est_id"):
            cod = dados["est_blind"][est_id]
            meta = dados["info_estacoes"].loc[cod]
            est_list.append({
                "modelo": nome_m,
                "codigo_estacao": cod,
                "estacao": meta["estacao"],
                "uf": meta["uf"],
                "n_registros": len(grp),
                "rmse_wm2": float(np.sqrt(mean_squared_error(grp["y_real"], grp["y_pred"]))),
                "mae_wm2": float(mean_absolute_error(grp["y_real"], grp["y_pred"])),
                "r2": float(r2_score(grp["y_real"], grp["y_pred"])),
            })
        df_est_b = pd.DataFrame(est_list)
        blind_estacoes.append(df_est_b)

        blind_resumos.append({
            "modelo": nome_m,
            "global_rmse_wm2": round(float(np.sqrt(mean_squared_error(y_real, y_pred))), 2),
            "global_mae_wm2": round(float(mean_absolute_error(y_real, y_pred)), 2),
            "global_r2": round(float(r2_score(y_real, y_pred)), 4),
            "est_rmse_wm2": f"{df_est_b['rmse_wm2'].mean():.2f} ± {df_est_b['rmse_wm2'].std():.2f}",
            "est_mae_wm2": f"{df_est_b['mae_wm2'].mean():.2f} ± {df_est_b['mae_wm2'].std():.2f}",
            "est_r2": f"{df_est_b['r2'].mean():.4f} ± {df_est_b['r2'].std():.4f}",
            "memoria_mb": round(mem_mb, 2),
            "inferencia_ms_100k": round(ms_100k, 1),
            "tempo_treino_teste_s": round(dur, 1),
        })

        del modelo
        gc.collect()

    df_blind_res = pd.DataFrame(blind_resumos)
    df_blind_est = pd.concat(blind_estacoes, ignore_index=True)
    df_blind_res.to_csv(PASTA_SAIDA / "baselines_blind_test_resumo.csv", index=False, sep=";", decimal=",")
    df_blind_est.to_csv(PASTA_SAIDA / "baselines_blind_test_estacoes.csv", index=False, sep=";", decimal=",")

    print("\n=== RESUMO BLIND TEST DOS 3 BASELINES (30 ESTAÇÕES INÉDITAS) ===")
    print(df_blind_res.to_string(index=False))