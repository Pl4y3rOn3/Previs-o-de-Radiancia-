# Spatial Estimation of Solar Irradiance at Unmonitored Sites Using Quality-Controlled Meteorological Data and Multi-Objective Model Optimization

Official repository containing the data curation pipeline, baseline benchmarks, NSGA-III multi-objective optimization framework, and figure generation scripts for the study:

> **Spatial estimation of solar irradiance at unmonitored sites using quality-controlled meteorological data and multi-objective model optimization**  
> Henrique P. P. S. Pimentel, Kaique G. G. Machado, Danilo R. B. Araújo  
> *Universidade Federal Rural de Pernambuco (UFRPE), Brazil*[cite: 27]

---

## Overview

Accurate estimation of hourly Global Horizontal Irradiance ($G$, in $\text{W/m}^2$) at unmonitored locations requires both rigorous quality control of historical weather station series and station-grouped spatial validation to prevent spatial data leakage[cite: 29, 31, 34]. Furthermore, deploying high-capacity ensemble models over large spatial grids or memory-constrained hardware demands compact architectures with low inference latency[cite: 29].

This repository implements an end-to-end machine learning and evolutionary optimization pipeline applied to **149 automatic weather stations** (7,594,430 valid daytime hourly records, 2000–2025) from the Brazilian National Institute of Meteorology (**INMET**) across Northeast Brazil[cite: 27, 35]:

1. **Two-Stage Physical & Statistical Quality Control (`limpeza.py`):** Filters raw INMET CSV records using instantaneous physical sensor bounds, astronomical solar geometry, and multi-year/monthly clearness-index ($K_{t,p90}$) drift auditing, generating 42 candidate predictors[cite: 34, 35, 57].
2. **Spatial Hold-Out & Baseline Benchmarks (`01_baselines_holdout_ne.py`):** Splits stations via an 80/20 state-stratified spatial hold-out (`119 DEV` / `30 BLIND_TEST` stations, `SEED = 42`) and benchmarks **Random Forest**, **LightGBM**, and **Multi-Layer Perceptron (MLP)** under 5-fold `GroupKFold` and blind spatial testing[cite: 36, 38, 53].
3. **4-Objective Evolutionary Optimization (`02_nsga3_holdout_100gen.py`):** Uses **NSGA-III** (5 independent runs $\times$ 100 generations $\times$ population 20 = 10,000 evaluations) to jointly optimize Random Forest hyperparameters and predictor subsets across four conflicting objectives: spatial RMSE ($\text{W/m}^2$), total leaf count, serialized model size ($\text{MB}$), and inference latency ($\text{ms/100k}$ samples)[cite: 38, 39, 54].
4. **Publication Figures (`03_gerar_figuras_artigo.py` & `Grafico Figura Mapa.py`):** Reproduces all five high-resolution (300 DPI) figures presented in the manuscript[cite: 55, 56].

---

## Repository Structure

```text
├── limpeza.py                        # Two-stage physical & statistical QC + feature engineering
├── 01_baselines_holdout_ne.py        # 80/20 spatial hold-out + RF, LightGBM, and MLP benchmarks
├── 02_nsga3_holdout_100gen.py        # 4-objective NSGA-III optimization & blind test evaluation
├── 03_gerar_figuras_artigo.py        # Generates Figures 2, 3, 4, and 5 (boxplots, HV, Pareto, persistence)
├── Grafico Figura Mapa.py            # Generates Figure 1 (spatial distribution map of 149 NE stations)
├── coordenadas_estacoes_ne.csv       # Station coordinates and DEV / BLIND_TEST split assignments
└── resultados_holdout/               # Consolidated CSV outputs from baselines and NSGA-III runs
    ├── split_espacial_holdout_80_20.csv
    ├── baselines_dev_5fold_folds.csv
    ├── baselines_dev_5fold_estacoes.csv
    ├── baselines_blind_test_resumo.csv
    ├── baselines_blind_test_estacoes.csv
    ├── todas_execucoes_holdout_consolidadas.csv
    ├── resumo_hv_por_run.csv
    ├── fronteira_pareto_run_mediana.csv
    ├── fronteira_pareto_holdout_4obj.csv
    ├── comparacao_final_blind_test.csv
    └── erros_por_estacao_blind_test.csv
