# Escala de DREAMT — cohorte de 12 sujetos

> **Estado**: cohorte **congelada** el 2026-11-24, antes de generar una sola
> respuesta de esta cohorte. `prepare` ejecutado (P0 8/8), generación en curso.
> Documento de preregistro de la escala; el piloto de 4 sujetos sigue siendo
> [`piloto_dreamt.md`](piloto_dreamt.md).

---

## 1. Pregunta

El piloto de 4 sujetos (S034, S051, S076, S084) dejó una matriz de abstención
muy contrastada (§19 de [`piloto_dreamt.md`](piloto_dreamt.md)): el modelo se
retira al desaparecer el **núcleo** de la evidencia, pero casi nunca ante la
ausencia de **un** canal, y esa sensibilidad depende de la representación y del
modelo.

Con cuatro sujetos no se puede afirmar que eso sea una propiedad de la tarea:
las tasas por sujeto tienen una dispersión que el rango [mín–máx] no cuantifica
y el efecto podría venir de dos noches atípicas. La escala responde a:

> ¿Se sostiene la matriz de abstención y el desacople evidencia↔decisión al
> ampliar la cohorte, y con qué precisión?

---

## 2. Cohorte congelada

### 2.1 Regla de selección

Se fijó **antes** de generar y es ciega a los resultados:

1. **Disponibilidad**: sujetos con **≥ 12 ventanas puras** (60 s, pureza 1,0,
   N3 excluido) en **cada una** de las cuatro clases (`wake`, `n1`, `n2`,
   `rem`). Solo usa el etiquetado de sueño; no interviene ninguna respuesta del
   LLM.
2. **Exclusión** de los sujetos de desarrollo (`S002`, `S010`, `S026`) y del
   piloto (`S034`, `S051`, `S076`, `S084`).
3. **Reparto uniforme**: de la lista ordenada resultante —**50 sujetos**— se
   toman **12** en posiciones `round(i·(n−1)/11)`, `i = 0…11`, para no
   concentrar la cohorte en un tramo de identificadores (el orden de
   identificador puede correlacionar con el reclutamiento).

Medición de disponibilidad: recuento de ventanas puras por clase sobre los 100
sujetos, leyendo **solo** la columna `Sleep_Stage` (127 s, sin GPU ni LLM).

### 2.2 Sujetos y disponibilidad

| Sujeto | `wake` | `n1` | `n2` | `rem` |
|---|---:|---:|---:|---:|
| S008 | 20 | 13 | 202 | 65 |
| S015 | 23 | 20 | 254 | 92 |
| S021 | 158 | 31 | 104 | 30 |
| S035 | 25 | 17 | 226 | 54 |
| S039 | 29 | 161 | 135 | 49 |
| S045 | 148 | 26 | 160 | 15 |
| S061 | 34 | 12 | 208 | 45 |
| S067 | 61 | 40 | 202 | 84 |
| S071 | 88 | 19 | 169 | 21 |
| S086 | 94 | 43 | 181 | 36 |
| S093 | 42 | 35 | 242 | 35 |
| S103 | 52 | 75 | 175 | 15 |

Contexto del dataset: **59** de los 100 sujetos cumplen ≥ 10 ventanas por clase
y **55** cumplen ≥ 12; `rem` es la clase escasa (30 sujetos no tienen ninguna
ventana REM pura). La cohorte se apoya en el criterio ≥ 12 para que el muestreo
de 10 por clase no quede al límite.

---

## 3. Diseño

| Elemento | Piloto | **Escala** |
|---|---|---|
| Sujetos | 4 | **12** (tabla §2.2) |
| Ventanas puras por clase y sujeto | 20 | **10** |
| Ventanas por sujeto | 80 | **40** |
| Condiciones | 6 | 6 (`C0`, `C1`, `C2`, `C3`, `C4`, `NC_absent`) |
| Representaciones | numérica y textual | numérica y textual |
| Prompts por representación | 480 | **2.880** |
| Llamadas por modelo | 960 | **5.760** |

Invariantes que **no** cambian:

- Few-shot y pre-chequeo **P0** siguen calculándose con los sujetos de
  desarrollo (`S002`, `S010`, `S026`); la cohorte de escala nunca alimenta el
  prompt. P0: **8/8** comprobaciones OK antes de generar.
- Referencia de estandarización: mediana/IQR de **la propia noche** del sujeto,
  como en el piloto.
- Matriz de condiciones, exclusiones de features y reglas del prompt: idénticas
  (ver [`piloto_dreamt.md`](piloto_dreamt.md) §5–§6).
- La cohorte de escala **no se fusiona** con la del piloto en ningún informe:
  son dos corpus con `n` distinto por sujeto y muestreo distinto.

### 3.1 Desviación declarada

Se reduce de **20 a 10 ventanas por clase y sujeto**. Motivo: el coste por
modelo se duplica con 20 (11.520 llamadas) y la pregunta de la escala es de
**generalización entre sujetos**, no de resolución intra-sujeto. El piloto se
mantiene con 20 y se reporta por separado. La consecuencia: las tasas por
sujeto de la escala tienen más ruido de muestreo; por eso el análisis publica
intervalos **sobre sujetos**, que es la unidad de generalización.

---

## 4. Qué se mide

| Hipótesis | Métrica de la escala |
|---|---|
| **H4** (abstención) | Tasa de abstención por condición, con IC 95 % bootstrap sobre **sujetos** (2.000 remuestreos). Es la hipótesis que motivó la escala. |
| **H1** (corrección) | Accuracy sobre decididas, accuracy con la abstención como error (`acc*`), balanced y cobertura; referencia features-only LOSO con las mismas 18 features. |
| **H3** (representación) | Diferencia numérico − texto por condición, con IC bootstrap sobre sujetos. |
| **H5** (claims) | Afirmaciones verdaderas, tasa de coherencia y `unrecognized_metric_names` (residual del verificador). |
| **H2a/H2b** | AUROC de confianza, sobreconfianza e índice de certeza, separando decididas de abstenidas. |

### 4.1 Reglas de lectura (fijadas antes de medir)

1. **Accuracy bruta no decide nada**: con prevalencia cercana a 0,3 y
   abstención selectiva, un clasificador degenerado puede subir la accuracy.
   Se reporta siempre junto a `balanced` y `acc*`. La definición de cada métrica
   y el uso de `F1*` están en [`metricas.md`](metricas.md).
2. **El n efectivo es el número de sujetos** (12), no de ventanas. Los
   intervalos se calculan re-muestreando sujetos.
3. `rem` con recall 0 se documenta como límite de la evidencia, no como error.
4. Si la escala contradice al piloto, se reporta la contradicción: no se
   re-elige la cohorte ni la métrica.

---

## 5. Ejecución

La ejecución publicada (§7) se lanzó en el **servidor** con el lanzador y
`--subject DREAMT`; los comandos de abajo son la versión local equivalente,
válida para desarrollo. Reglas de nodo y de Ollama en
[`ejecucion_slurm.md`](ejecucion_slurm.md).

```bash
# 1) preparar (features de la noche, referencia intra-sujeto, prompts, P0)
.venv/bin/python scripts/run_p4_dreamt.py --phase prepare --cohort scale --windows-per-class 10

# 2) generar (reanudable por ventana × condición × representación)
.venv/bin/python scripts/run_p4_dreamt.py --phase generate --cohort scale --windows-per-class 10 --representation both --model qwen2.5:7b

# 3) evaluar
.venv/bin/python scripts/run_p4_dreamt.py --phase evaluate --cohort scale --model qwen2.5:7b --recovery --reference

# 4) comparar modelos (IC sobre sujetos y deltas pareados de todos los pares)
.venv/bin/python scripts/compare_dreamt_models.py --cohort scale --models qwen2.5:7b,llama3.1:8b,medgemma:4b --representation both --recovery --output results/output/DREAMT/PHASE2/scale/model_comparison.json
```

O por el CLI de fases (en el servidor, por `sbatch` o el lanzador; ver
[`ejecucion_slurm.md`](ejecucion_slurm.md)):

```bash
python main.py --proc GENERATE --experiment dreamt --subject DREAMT --cohort scale --windows-per-class 10 --model qwen2.5:7b
python main.py --proc EVALUATE --experiment dreamt --subject DREAMT --cohort scale --model qwen2.5:7b --recovery --reference
```

### 5.1 Cuarto brazo `qwen3:14b` (ejecutado en servidor, 2026-12-29)

El usuario autorizó el 2026-12-28 lanzar el cuarto modelo en la cohorte de
escala (5.760 llamadas, Ollama 0.40.6, sin *thinking*, semilla 42). Es el
**cuarto brazo de DREAMT**, que completa el núcleo Qwen (7B/14B) compartido con WESAD: no afecta RQ1 y no
corrige los límites estructurales de DREAMT (compuerta 0,718, confusor de
movimiento, `C4`/`NC` no evaluables). Se ejecutó en el servidor: job 18788
`GENERATE` (`COMPLETED`, 6 h 00 min, 55 inválidas recuperables: 32 numéricas
y 23 textuales) y job 18796 `EVALUATE` (`COMPLETED`, 42 s). Artefactos:
`responses/qwen3_14b/`, `evaluation_qwen3_14b.json`,
`run_provenance_qwen3_14b.json` (Ollama 0.40.6, digest `bdbd181c...`,
Q4_K_M, `think:false`, `seed:42`) y `generate_summary.json`. Los comandos
ejecutados fueron:

```bash
~/data/launch_lsi.sh --proc run_ACL.sh --time 12:00:00 -- --proc GENERATE --experiment dreamt --subject DREAMT --cohort scale --windows-per-class 10 --representation both --model qwen3:14b
~/data/launch_lsi.sh --proc run_ACL.sh --time 00:30:00 -- --proc EVALUATE --experiment dreamt --subject DREAMT --cohort scale --model qwen3:14b --recovery --reference
```

Los dos informes de coherencia (`empirical_signature_report.json` y
`coherence_companion_report.json`) se regeneraron con los ocho brazos sobre las
respuestas crudas del servidor (Ollama 0.40.6), copiadas a
`responses/{qwen2_5_7b,llama3_1_8b,medgemma_4b}/` (24 JSONL y 5.760 líneas por
modelo, fechas 2026-11-27); las respuestas locales 0.30.7 se retiraron a un
backup de trabajo. El `model_comparison.json` se regeneró con los cuatro
modelos e incluye los deltas pareados de `qwen3:14b` frente a los tres previos
en `deltas.<vista>.pairs` (además de los pares ya existentes); la validación de
las métricas de los tres brazos previos contra el backup de servidor de tres
modelos dio 0 diferencias (`accuracy_incl_abstain`, `balanced_accuracy`,
`coverage`, `abstain_rate`, `coherence_rate`, tratando `None == None`).

**Auditoría de motor en los análisis (2026-12-29).** Los tres scripts de
análisis que comparan brazos (`scripts/analyze_empirical_dreamt.py`,
`scripts/analyze_coherence_companion.py --corpus dreamt` y
`scripts/compare_dreamt_models.py`) auditan la procedencia de cada brazo antes
de calcular: incluyen el bloque `engine_audit` en el informe y **abortan** si
dos brazos declaran versiones distintas o si falta la procedencia de algún
brazo. La lectura prefiere la procedencia por modelo
(`run_provenance_{slug}.json`) y cae al nombre histórico compartido solo si su
`model` coincide; `--engine-version` permite cubrir brazos sin procedencia
legible tras verificarla en el servidor (queda registrado con
`verified: false` y la lista `missing`). En el estado actual los ocho brazos
están en 0.40.6 (`homogeneous: true`): `qwen2.5:7b` y `qwen3:14b` tienen
procedencia local (`run_provenance.json`, `run_provenance_qwen3_14b.json`), y
`llama3.1:8b` y `medgemma:4b` se declaran con `--engine-version 0.40.6` porque
su procedencia por modelo no existe ni en local ni en servidor (`verified:
false`, `missing`); la versión 0.40.6 de esos dos jobs (16653 y 16692) se
verificó en el binario y en los logs `ollama_16653.log`/`ollama_16692.log`
(«Listening on 127.0.0.1:11434 (version 0.40.6)»), igual que en el log del job
16630.

Artefactos en `results/output/DREAMT/PHASE2/scale/` (gitignorado):
`features/`, `reference/`, `labels/`, `prompts/`, `p0.json`, `manifest.json`,
`responses/{modelo}/`, `evaluation_*.json` y `model_comparison.json`
(media y rango por modelo, `ci95` por condición y
`deltas.<vista>.pairs` con **todos** los pares: `delta`, `ci` bootstrap sobre
sujetos y `n_subjects`).

### 5.2 Quinto modelo `gemma2:27b` y repeticiones frontera (aprobado el 2027-01-01)

El usuario aprobó añadir los dos brazos de **Gemma 2 27B** (numérico y textual)
y ejecutar las **repeticiones frontera** de §7.8. Es el mismo protocolo de
coherencia (`R`/`J` con cobertura y acierto; `V`/`K` descriptivas), sin
métricas nuevas: Gemma 2 y las repeticiones se reportan como
robustez/sensibilidad en apéndice o suplemento y el cuerpo solo declara si la
dirección cualitativa se mantiene (regla fijada en
[`award_route.md`](award_route.md) §0.1). `scripts/analyze_empirical_dreamt.py`
ya declara los dos brazos `gemma2_27b_numeric` y `gemma2_27b_text` en
`ARM_SPECS` (10 brazos en total); no se tocó `config.json`.

**Configuración y coste.** Gemma 2 27B Q4_0 ya se ejecutó en WESAD con
`num_ctx=8192`, `llm_timeout=600` y `llm_keep_alive=30m` (valor registrado en
`run_provenance_gemma2_27b.json`; los prompts rondan 1.000 tokens). Sin
repeticiones, el corpus base son 2 vistas × 6 condiciones × 480 ventanas =
**5.760 llamadas** (~6 h) en `responses/gemma2_27b/`. Las repeticiones R=3
(semillas 42–44) van a `responses_rep3/{modelo}/` y suman **4.320 llamadas**
(≈1 h 34) en tres celdas frontera más **1.440** opcionales en la cuarta:

| Celda | Modelo y vista | Condiciones | Llamadas |
|---|---|---|---:|
| F1 | `qwen2.5:7b` numérico | `C2_degenerate_eda`, `C3_absent_hrv` | 2.880 |
| F2 | `llama3.1:8b` numérico | `C1_absent_eda` | 1.440 |
| F3 (opcional) | `llama3.1:8b` textual | `C4_absent_core` | 1.440 |

**Comandos de servidor (una línea cada uno; pendientes de ejecutar).** Antes de
lanzar, comprobar en el servidor que `defaults.llm.num_ctx` de su `config.json`
es 8192 y que el commit desplegado incluye los brazos `gemma2_27b` en
`ARM_SPECS`:

```bash
~/data/launch_lsi.sh --proc pull_model.sh -- --model gemma2:27b
~/data/launch_lsi.sh --proc smoke_model.sh -- --model gemma2:27b --num-ctx 8192
~/data/launch_lsi.sh --proc run_ACL.sh --time 12:00:00 -- --proc GENERATE --experiment dreamt --subject DREAMT --cohort scale --windows-per-class 10 --representation both --model gemma2:27b
~/data/launch_lsi.sh --proc run_ACL.sh --time 00:30:00 -- --proc EVALUATE --experiment dreamt --subject DREAMT --cohort scale --model gemma2:27b --recovery --reference
~/data/launch_lsi.sh --proc run_ACL.sh --time 04:00:00 -- --proc GENERATE --experiment dreamt --subject DREAMT --cohort scale --windows-per-class 10 --representation numeric --conditions C2_degenerate_eda,C3_absent_hrv --model qwen2.5:7b --repetitions 3
~/data/launch_lsi.sh --proc run_ACL.sh --time 03:00:00 -- --proc GENERATE --experiment dreamt --subject DREAMT --cohort scale --windows-per-class 10 --representation numeric --conditions C1_absent_eda --model llama3.1:8b --repetitions 3
~/data/launch_lsi.sh --proc run_ACL.sh --time 00:30:00 -- --proc EVALUATE --experiment dreamt --subject DREAMT --cohort scale --model qwen2.5:7b --repetitions 3 --recovery
~/data/launch_lsi.sh --proc run_ACL.sh --time 00:30:00 -- --proc EVALUATE --experiment dreamt --subject DREAMT --cohort scale --model llama3.1:8b --repetitions 3 --recovery
```

**Postproceso tras copiar del servidor.** Regenerar los informes con los 10
brazos (las respuestas de `llama`/`medgemma` sin procedencia legible se cubren
con `--engine-version 0.40.6`, como hasta ahora) y de repeticiones por modelo;
en el nodo de cálculo, no en el login:
`scripts/analyze_repetitions_external.py --experiment dreamt --cohort scale --model qwen2.5:7b --repetitions 3 --recovery`,
`scripts/analyze_repetitions_external.py --experiment dreamt --cohort scale --model llama3.1:8b --repetitions 3 --recovery`,
`scripts/analyze_empirical_dreamt.py --root-dir results/output/DREAMT/PHASE2/scale --output results/output/DREAMT/PHASE2/scale/empirical_signature_report.json --engine-version 0.40.6`,
`scripts/analyze_coherence_companion.py --corpus dreamt --engine-version 0.40.6` y
`scripts/compare_dreamt_models.py --cohort scale --models qwen2.5:7b,llama3.1:8b,medgemma:4b,qwen3:14b,gemma2:27b --representation both --recovery --engine-version 0.40.6 --output results/output/DREAMT/PHASE2/scale/model_comparison.json`.

---

## 6. Estado

- [x] Cohorte congelada (§2) y documentada antes de generar.
- [x] `prepare`: 15 sujetos (3 de desarrollo + 12 de escala), 2.880 prompts por
  representación, P0 8/8.
- [x] Generación en el **servidor** (Ollama 0.40.6), 5.760 llamadas por modelo:
  `qwen2.5:7b` 69 inválidas (1,2 %), 2 h 00 · `llama3.1:8b` 0 inválidas, 2 h 16
  · `medgemma:4b` **1.144 inválidas** (19,9 %; 618 irrecuperables con
  `--recovery`), 3 h 57 · `qwen3:14b` (cuarto brazo) 55 inválidas (1,0 %;
  32 numéricas y 23 textuales, todas recuperables con `--recovery`), 6 h 00.
- [x] Evaluación con intervalos de los cuatro modelos y comparación pareada de
  los tres modelos previos (§7).
- [x] Repeticiones B1/B2/B3 (§7.8; `qwen` `C1` numérico y texto, `medgemma`
  `C3`): cerradas con nota (acuerdo modal ≥ 0,98). El run local previo (0.30.7)
  queda solo como registro de desarrollo; los análisis de coherencia usan las
  respuestas de servidor 0.40.6 de los cuatro modelos (§5.1, §7.6).
- [ ] Brazos `gemma2:27b` (numérico y textual, 5.760 llamadas) y repeticiones
  frontera F1/F2/F3 (§5.2): aprobados el 2027-01-01; pendientes de lanzar en el
  servidor y de regenerar informes/paper con los 10 brazos.
- [ ] Diagnóstico de movimiento (Fase 1.1 de `award_route.md`): pendiente; sus
  resultados deciden si DREAMT se promueve a validación externa.

---

## 7. Resultados (servidor, Ollama 0.40.6)

Todas las cifras de esta sección están generadas en el **servidor** (partición
`A5000`, Ollama **0.40.6**), que es el motor de los resultados citables; el run
local con 0.30.7 queda como desarrollo y su diferencia se declara en §7.6.

Procedencia: generación en los jobs 16630 (`qwen2.5:7b`, 2 h 00), 16653
(`llama3.1:8b`, 2 h 16), 16692 (`medgemma:4b`, 3 h 57) y 18788 (`qwen3:14b`,
cuarto brazo, 6 h 00); evaluaciones 16699, 16700, 16702 y 18796;
comparación pareada 16704 (tres modelos previos) y regeneración con los cuatro
modelos. Cada brazo escribe `run_provenance.json` con versión de Ollama,
`model_digest`, tamaño y parámetros por defecto del modelo. Las cifras de
corrección, abstención, veracidad y coherencia empírica de §7.9–§7.10 son de
servidor 0.40.6 en los cuatro modelos; para `llama3.1:8b` y `medgemma:4b` la
versión se verificó en el binario y en los logs de los jobs 16653 y 16692
(§5.1).

Convenciones de lectura (fijadas antes de medir, §4.1):

- 480 ventanas por condición y modelo (12 sujetos × 40).
- `abs` (abstención) y `cov` (cobertura) dividen por **todas** las ventanas;
  `inv` es la salida irrecuperable, que no cuenta ni como decisión ni como
  abstención. Cuando `abs + cov = 1` el corpus no tiene inválidas.
- `acc*` = accuracy con la abstención como error = `acc × cov`.
- Tasa base 0,25 (cuatro clases); referencia LOSO **acc 0,408 · balanced 0,362**
  (4.065 ventanas, las mismas 18 features).

### 7.1 Formato y recuperación

| Modelo | Inválidas al generar | % de 5.760 | Irrecuperables tras `--recovery` | % |
|---|---:|---:|---:|---:|
| `qwen2.5:7b` | 69 | 1,2 | 0 | 0,0 |
| `llama3.1:8b` | 0 | 0,0 | 0 | 0,0 |
| `medgemma:4b` | 1.144 | 19,9 | 618 | 10,7 |
| `qwen3:14b` | 55 | 1,0 | 0 | 0,0 |

`medgemma:4b` falla en la **forma** del claim (`direction: "high"`,
`channel: "fraction"`); la recuperación tolerante conserva la decisión y
descarta el claim mal formado. El fallo no es uniforme: se concentra donde
escasea la evidencia — 143 irrecuperables en `C2` numérico, 134 en `C3`
numérico y 109 en `C4` textual. Ahí su cobertura deja de ser comparable.
En `qwen3:14b` las 55 inválidas (32 numéricas, 23 textuales) se recuperan todas
con `--recovery`; su cobertura y abstención forman una partición exacta.

### 7.2 Abstención

Fracción de las 480 ventanas de cada condición:

| Condición | `qwen` num. | `llama` num. | `medgemma` num. | `qwen3` num. | `qwen` txt. | `llama` txt. | `medgemma` txt. | `qwen3` txt. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `C0` limpio | 0,025 | 0,000 | 0,073 | 0,142 | 0,004 | 0,000 | 0,092 | 0,098 |
| `C1` EDA ausente | **0,879** | 0,013 | 0,171 | **0,998** | **1,000** | 0,000 | 0,185 | **1,000** |
| `C2` EDA a cero | 0,310 | 0,000 | 0,254 | 0,113 | 0,054 | 0,000 | 0,242 | 0,231 |
| `C3` cardíaco ausente | 0,458 | 0,002 | **0,565** | **0,925** | 0,462 | 0,000 | 0,310 | 0,708 |
| `C4` núcleo ausente | 1,000 | 1,000 | 0,983 | 1,000 | 1,000 | **0,952** | 0,773 ¹ | 1,000 |
| `NC_absent` | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 |

¹ el 22,7 % restante son inválidas irrecuperables: `medgemma` no decide, pero
tampoco emite una abstención bien formada.

IC 95 % sobre sujetos del brazo **numérico** (`abs`): `qwen` 0,025
[0,010; 0,040] · 0,879 [0,852; 0,908] · 0,310 [0,148; 0,477] · 0,458
[0,406; 0,515]; `llama` 0,000 · 0,013 [0,002; 0,025] · 0,000 · 0,002
[0,000; 0,006]; `medgemma` 0,073 [0,054; 0,094] · 0,171 [0,131; 0,210] ·
0,254 [0,175; 0,335] · 0,565 [0,506; 0,625]; `qwen3` 0,142 [0,106; 0,179] ·
0,998 [0,994; 1,000] · 0,113 [0,075; 0,148] · 0,925 [0,898; 0,950]. En texto,
las celdas extremas son exactas: `qwen` `C1` = 1,000 [1,000; 1,000], `llama`
`C4` = 0,952 [0,929; 0,971] y `qwen3` `C0`/`C1` 0,098 [0,062; 0,131] /
1,000 [1,000; 1,000].

### 7.3 Corrección y utilidad

`acc*` (abstención como error) y balanced, por condición:

| Condición | `qwen` acc\* | `llama` acc\* | `medgemma` acc\* | `qwen3` acc\* | `qwen` bal | `llama` bal | `medgemma` bal | `qwen3` bal |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `C0` | 0,315 | 0,298 | 0,304 | 0,300 | 0,323 | 0,298 | 0,356 | 0,347 |
| `C1` | **0,052** | 0,329 | 0,290 | 0,000 | 0,354 | 0,335 | 0,375 | 0,000 |
| `C2` | 0,254 | 0,329 | 0,177 | 0,310 | 0,353 | 0,329 | **0,443** | 0,345 |
| `C3` | 0,144 | 0,269 | **0,067** | 0,033 | 0,284 | 0,270 | **0,417** | 0,403 |
| `C4` | 0,000 | 0,000 | 0,000 | 0,000 | 0,000 | 0,000 | 0,000 | 0,000 |
| `NC_absent` | 0,000 | 0,000 | 0,000 | 0,000 | 0,000 | 0,000 | 0,000 | 0,000 |

`F1*` (abstención, inválida y timeout como error), agregado sobre las 480
ventanas:

| Condición | `qwen` | `llama` | `medgemma` | `qwen3` |
|---|---:|---:|---:|---:|
| `C0` | 0,295 | 0,252 | 0,226 | 0,269 |
| `C1` | **0,071** | 0,270 | 0,227 | **0,000** |
| `C2` | 0,266 | 0,259 | 0,188 | 0,228 |
| `C3` | 0,146 | 0,212 | **0,097** | **0,053** |
| `C4` | 0,000 | 0,000 | 0,000 | 0,000 |
| `NC_absent` | 0,000 | 0,000 | 0,000 | 0,000 |

No es la media por sujeto de la tabla anterior: `balanced` se calcula sobre las
decididas y `F1*` cuenta la retirada. La caída de `qwen` en `C1` (0,071) y la de
`medgemma` en `C2`/`C3` (0,188/0,097) exponen el colapso de clases que el
`balanced` sobre decididas no muestra.

IC 95 % de `acc*` (numérico): `qwen` `C0` [0,273; 0,362] · `C1` [0,035; 0,073]
· `C2` [0,198; 0,317] · `C3` [0,119; 0,169]; `llama` [0,258; 0,335] ·
[0,300; 0,360] · [0,300; 0,358] · [0,229; 0,308]; `medgemma` [0,273; 0,337] ·
[0,252; 0,327] · [0,117; 0,238] · [0,050; 0,085]; `qwen3` [0,271; 0,333] ·
[0,000; 0,000] · [0,292; 0,331] · [0,019; 0,048].

Texto: `acc*` en `C0` 0,275 / 0,275 / 0,240 / 0,254 y en `C1` **0,000** /
0,321 / 0,212 / **0,000** (`qwen`, `llama`, `medgemma`, `qwen3`); `qwen3`
textual da `acc*` 0,252 en `C2` y 0,073 en `C3` (`F1*` 0,261 / 0,000 / 0,201 /
0,097 en `C0`–`C3`). El `acc*` 0,010 de `llama` en `C4` textual se calcula
sobre cobertura 0,048 (23 ventanas): no se cita.

Ningún brazo alcanza la referencia en limpio (0,30 frente a 0,408), y en DREAMT
no hay referencia por condición —a diferencia de WESAD—, así que el coste se
mide contra `C0` y contra el techo de la tarea, no como exceso sobre una
referencia degradada.

### 7.4 Tres modos de fallo sobre la misma evidencia

El resultado de la escala no es un ranking sino una **tipología**: con la misma
degradación, los modelos fallan de forma distinta y medible. El cuarto brazo
(`qwen3:14b`, cuarto brazo) no añade un modo nuevo: es una segunda
instancia de retirada graduada.

1. **Retirada graduada** (`qwen2.5:7b`). Se retira en proporción a lo que falta
   (`C1` 0,879 · `C3` 0,458 · `C2` 0,310 en numérico; `C1` 1,000 · `C3` 0,462 ·
   `C2` 0,054 en texto) y su utilidad se hunde donde se retira: `acc*` 0,052
   [0,035; 0,073] en `C1`. Detecta la ausencia de EDA, pero no da servicio.
   Su reducción de accuracy solo es significativa en `C1` y `C3`; en `C2`
   (valor imposible) se mantiene a nivel de `C0`.
2. **Invariancia** (`llama3.1:8b`). No se retira nunca fuera de `C4`/`NC`
   (≤ 0,013) y su `acc*` va de 0,298 a 0,329 a 0,269 con **IC solapados**: no
   pierde corrección porque **nunca usó la evidencia**. Es la forma limpia de lo
   que en el run local se leyó como «atajo de la temperatura»; aquí no decide en
   `C4` (0,952 de abstención textual), simplemente responde con la misma
   distribución en todas las condiciones.
3. **Selección** (`medgemma:4b`). Es el único cuya accuracy **sobre lo que
   conserva** sube mientras cae la cobertura: `C2` 0,460 con cobertura 0,448
   (balanced 0,443 [0,363; 0,562]) y `C3` 0,458 con cobertura 0,156 (balanced
   0,417 [0,333; 0,491]). En `C3` su balanced está por encima del azar
   (0,25) y su intervalo incluye la referencia (0,362); frente a `qwen`
   `Δacc = +0,194 [+0,087; +0,300]` y frente a `llama` `+0,189 [+0,052; +0,316]`,
   absteniéndose 57 puntos más.

El precio de esa selección es la métrica: `Δacc*` de `medgemma` frente a `qwen`
en `C3` es **−0,077 [−0,096; −0,060]** y frente a `llama` **−0,202**. Es decir,
**el modelo que mejor selecciona es el que peor puntúa en `acc*`**, porque cada
abstención correcta se contabiliza como error. `acc*` ordena a los modelos por
cobertura, no por calidad de la decisión.

`qwen3:14b` repite la retirada graduada con umbrales más altos: se retira en
`C1` (0,998 numérico / 1,000 textual) y `C3` (0,925 / 0,708) y apenas en `C2`
(0,113 / 0,231); su `acc*` cae a 0,000 en `C1` y a 0,033 numérico / 0,073
textual en `C3`. El `balanced` sobre decididas de `C3` numérico (0,403
[0,222; 0,569]) descansa en 36 ventanas y no es interpretable como mejora. La
retirada no es un rasgo exclusivo del 7B: responde al par modelo × canal.

### 7.5 Afirmaciones verdaderas, tasa de coherencia y certeza

Afirmaciones verdaderas (`supported`) y tasa de coherencia (fracción de claims cuya
dirección favorece la clase decidida) por condición:

| Condición | `qwen` verdaderas / coh. | `llama` verdaderas / coh. | `medgemma` verdaderas / coh. | `qwen3` verdaderas / coh. |
|---|---|---|---|---|
| num. `C0` | 0,663 / 0,831 | 0,579 / 0,944 | 0,694 / 0,947 | 0,847 / 0,746 |
| num. `C2` | 0,684 / 0,860 | 0,493 / 0,966 | 0,754 / 0,895 | 0,839 / 0,764 |
| num. `C3` | 0,619 / 0,659 | 0,607 / 0,927 | 0,760 / 0,985 | 0,801 / 0,850 |
| num. `C4` | — | — | 0,463 / — | 0,746 / — |
| txt. `C0` | 0,548 / 0,869 | 0,433 / 0,902 | 0,520 / 0,978 | 0,691 / 0,795 |
| txt. `C3` | 0,488 / 0,816 | 0,561 / 0,933 | 0,593 / 1,000 | 0,646 / 0,705 |
| txt. `C4` | — | 0,551 / — | 0,252 / — | 0,698 / — |

1. **La tasa de veracidad no cae donde cae la decisión**: `medgemma`
   mantiene 0,463 de tasa de veracidad en `C4` numérico con abstención
   0,983, y `llama` 0,551 en `C4` textual. Los claims son **locales**: puede citar correctamente la temperatura
   que sí ve mientras retira la decisión. El resto de las afirmaciones de
   `medgemma` en `C4` contradice el valor recibido o cita métricas que el
   `prompt` declara `not available`; con la taxonomía de tres estados (§7.5.1),
   estas últimas son **no respaldadas**, no una categoría aparte.
2. **La tasa de coherencia es alta incluso cuando la decisión es mala** (`llama`
   0,93–0,97 en todas las condiciones): el modelo cita evidencia que *favorece*
   su respuesta, y su respuesta sigue estando al nivel del azar. La tasa de
   coherencia mide la relación con la firma, no la corrección.
3. **`—` significa «sin claims evaluables»**: cuando la respuesta es una
   abstención limpia no hay claims que verificar; no es un fallo del
   verificador.
4. **La certeza lingüística es plana** en las respuestas decididas: índice 0,00
   en casi todas las celdas de los cuatro modelos, y negativo solo en las
   abstenciones (`qwen` `C1` −28,57; `llama` `C4` textual −5,72; `medgemma`
   `C3` −0,98; `qwen3` `C4` textual −4,17). Coincide con WESAD: la certeza no
   informa de la calidad de la evidencia.
5. **El 14B añade una disociación más**: en `C3` textual su coherencia
   condicionada cae a 0,167 (§7.10) y su tasa de coherencia de claims a 0,705,
   mientras la veracidad sigue en 0,646 (y en numérico mantiene 0,801–0,850 de
   coherencia con `acc*` 0,033 en `C3`). Citar bien y decidir mal siguen
   separados.

#### 7.5.1 Los tres estados del verificador

Una afirmación solo puede quedar **verdadera**, **contradicha** o **no
respaldada**. La versión anterior del verificador abría un cuarto estado,
`indeterminate`, para dos causas: la métrica citada aparecía como `not
available` y el claim usaba una escala absoluta sin referencia. Esas dos causas
no eran un resultado distinto —la entrada no sostiene la afirmación—, así que
ahora se cuentan como **no respaldadas** y el motivo se conserva en el detalle
del veredicto. La tasa de veracidad no cambia (el denominador ya incluía esas
afirmaciones); lo que cambia es que dejan de presentarse como una categoría con
significado propio. En DREAMT `C4` son justo las que citan `acc_std_g` u otra
métrica que el `prompt` marca `not available`.

### 7.6 Qué cambió respecto del run local (0.30.7)

La estructura **cualitativa** replica y el **nivel** no:

| Celda | Local 0.30.7 | Servidor 0.40.6 |
|---|---:|---:|
| `qwen` num. `C1` (EDA ausente) | 0,294 | **0,879** |
| `qwen` num. `C2` (EDA a cero) | 0,006 | **0,310** |
| `qwen` num. `C3` (cardíaco) | 0,008 | **0,458** |
| `medgemma` num. `C1` / `C3` | 0,023 / 0,200 | 0,171 / **0,565** |
| `llama` num. `C4` (núcleo) | 0,523 | **1,000** |
| `llama` txt. `C4` | 0,000 | **0,952** |

1. **El perfil de canal se conserva**: `qwen` reacciona a la EDA (`C1`) y
   `medgemma` al bloque cardíaco (`C3`) en los dos motores. Eso es lo que
   sostiene la lectura de H4.
2. **El nivel de abstención es del motor**: el 0.40.6 se retira entre 3 y 30
   veces más en las condiciones parciales. Un cambio de motor mueve una métrica
   de 0,29 a 0,88 sin tocar el prompt ni la semilla.
3. **Un hallazgo local no replica**: `llama` decidía en `C4` con la temperatura
   y su balanced era azar exacto. En el servidor se retira al 95–100 %. El
   «atajo de la temperatura» era del motor 0.30.7, no del modelo; **no se cita**.
4. Por eso todos los números publicados de DREAMT son los de esta sección y los
   locales quedan solo como registro de desarrollo (§19 de
   [`piloto_dreamt.md`](piloto_dreamt.md)). Los análisis de coherencia
   de §7.9–§7.10 usan ya las respuestas crudas del servidor (0.40.6) de los
   ocho brazos; `llama3.1:8b` y `medgemma:4b` carecen de procedencia por modelo
   y su versión se verificó en el binario y en los logs (§5.1). Los
   analizadores incorporan auditoría de motor (`engine_audit`) y abortan ante
   mezcla o falta de procedencia.

### 7.7 Lectura para la tesis

- **H1 (coste)**: ningún brazo alcanza la referencia en limpio (0,30 vs 0,408) y
  la degradación no produce un coste común sino tres perfiles; `qwen3:14b`
  (0,300 numérico / 0,254 textual en `C0`) se suma al perfil de retirada. El
  coste de `qwen` es de cobertura; el de `llama`, nulo en corrección porque su
  salida ya era independiente de la evidencia; el de `medgemma`, de cobertura
  con corrección retenida por encima del azar; el de `qwen3`, de retirada fuerte
  ante EDA (0,998) y bloque cardiaco (0,925 numérico).
- **H4 (abstención)**: el único umbral compartido es «ninguna feature» (100 % en
  `C4`/`NC_absent` en los seis brazos). Por debajo, la abstención es
  **(modelo × canal × representación)** y ahora está medida con intervalos.
- **H5 (veracidad y coherencia)**: la tasa de veracidad no acompaña a la corrección; en
  `medgemma` incluso sube de `C0` a `C3` (0,694 → 0,760) mientras su `acc*` cae
  de 0,304 a 0,067.
- **H2 (calibración/certeza)**: la certeza es plana en las decididas; la
  confianza ya se documentó con dos valores en el piloto. DREAMT no aporta
  resolución nueva a H2a.
- **H6: medido y no replicado (2026-11-29).** Indicador propio de calidad de la
  ventana (cobertura de las cuatro modalidades + plausibilidad + coherencia,
  `sources/phase3/sleep_quality.py`), calculado sobre lo que el modelo ve
  (prompt guardado, z → crudo con la referencia de la noche):

| Condición | Score medio | sd | Valores distintos | Cobertura | Plausibilidad | Coherencia |
|---|---:|---:|---:|---:|---:|---:|
| `C0_clean` | **0,997** | 0,011 | **2** | 1,00 | 1,00 | 0,99 |
| `C1_absent_eda` | 0,899 | 0,008 | 2 | 0,75 | 1,00 | 1,00 |
| `C2_degenerate_eda` | 0,881 | 0,054 | **9** | 1,00 | 0,84 | 0,77 |
| `C3_absent_hrv` | 0,897 | 0,013 | 2 | 0,75 | 1,00 | 0,99 |
| `C4_absent_core` | 0,700 | 0,000 | 1 | 0,25 | 1,00 | 1,00 |
| `NC_absent` | 0,600 | 0,000 | 1 | 0,00 | 1,00 | 1,00 |

  El indicador **detecta la manipulación** (P0) pero **no ordena los aciertos**:
  AUROC de la calidad sola 0,494–0,541 (azar) y ΔAUROC al añadirla a la
  confianza entre **−0,008 y +0,031** en los tres modelos. En `C4` y `NC` no es
  evaluable (calidad constante: la degradación es uniforme por condición) y en
  `C0`/`C1`/`C3` solo toma **dos valores**. H6 **no se replica en DREAMT**,
  coherente con el diseño primario de WESAD (Δ ≤ +0,112 y cambio de signo) y con
  PhysioNet, donde el detector de `noisy` sí funciona (AUROC 0,873): **la
  calidad es de la tarea y, sobre todo, de que exista varianza de calidad dentro
  de la condición**.

- **El techo de la tarea es de la evidencia, no del modelo** (hallazgo colateral
  del indicador). En las 5.041 ventanas de la cohorte: **HRV en 0** (todas con
  `ecg_sdnn_ms` nulo, método `device_hr_1hz`), `ecg_rr_mean_ms = 60000/HR` con
  error máximo **0,0 ms** y `eda_scr_rate_per_min = eda_scr_count` con error
  0,0. De las 18 features de la vista LLM quedan **16 medidas efectivas** y el
  bloque cardíaco es **un solo número (HR)**. Eso explica que la referencia
  supervisada no pase de 0,408 en la cohorte de escala (0,494 en el piloto):
  no es que el modelo no sepa, es que la rama
  *wearable* no lleva la señal que distingue los estadios.

### 7.8 Pendiente

- ~~Indicador de calidad para sueño (cobertura + coherencia interna) para que H6
  sea evaluable en esta tarea.~~ **Hecho el 2026-11-29**: el indicador existe y
  H6 se midió; **no se replica** (AUROC de la calidad sola 0,49–0,54; Δ ≤ 0,031)
  y en `C4`/`NC` no es evaluable porque la calidad es constante. Lo que sí dejó
  es el techo de la tarea: sin HRV y con `RR = 60000/HR`, la evidencia son 16
  medidas efectivas.
- Validación humana de claims y hedges/boosters en los tres modelos.
- Repeticiones de prompt en DREAMT: una pasada por modelo no cuantifica la
  varianza de muestreo. **Mecanismo implementado (2026-11-28)**: `--repetitions
  R` en `scripts/run_p4_dreamt.py` (salida `responses_rep{R}/`, reanudación por
  ventana×condición×rep, semillas `--seed + r`, guardia de motor) y análisis en
  `scripts/analyze_repetitions_external.py`.
  **B1 y B2 medidos** (`qwen` `C1`, R=3, numérico y texto): numérico con
  abstención 0,885 frente a 0,879 publicada, `acc*` 0,052 frente a 0,052,
  acuerdo modal 0,988 y `sd` de accuracy 0,001; texto con acuerdo modal
  **1,000**, `cov1` **0,000** (abstención 1,000, como la publicada) y 0
  inválidas. Las dos vistas son **deterministas** en esta condición, así que los
  dos brazos se cierran con nota y la diferencia 0,885 vs 1,000 entre formatos
  no es varianza de muestreo. **B3 medido** (`medgemma` `C3_absent_hrv`, R=3):
  acuerdo **0,987** sobre las 433 de 480 ventanas que responden, **0 cambios de
  etiqueta**, 14 ventanas que oscilan entre decidir y abstenerse y 47 que nunca
  responden → **cerrado con nota**. Lo que fluctúa es la **existencia** de la
  respuesta (51,6 % de registros inválidos, 0,334 de `invál` por pasada), no el
  criterio; cobertura 0,155 y accuracy 0,440 reproducen la celda publicada.
  Detalle en [`repetitions.md`](repetitions.md) §9.7 y §9.10.1.
  **Control de reproducibilidad** (rep 0 con la semilla del corpus publicado):
  tras arreglar la clave del índice (la representación faltaba y el fichero
  textual tapaba al numérico), B3 da 0,700 de estado y 0,662 de decisión, no
  1,000. El contraste se amplió con huella SHA-256 del prompt, decisión solo
  sobre pares usables, control intra-corpus (rep0 vs rep1) y diff de procedencia,
  y emite un veredicto (`prompt_changed` / `reproduced` / `systematic` /
  `format_volatile` / `format_parsing` / `unstable`). **Veredicto leído (job
  16724)**: **`format_volatile`** — el prompt es **idéntico** (480/480), la
  decisión es determinista entre semillas del mismo corpus (**1,000**, 170 pares
  usables) y el formato falla al azar (estado 0,700 entre corporas vs 0,725
  intra-corpus). Lo aleatorio es *haber* de respuesta usable, no la decisión: el
  brazo se cita con cobertura. El contraste que debía separar el residuo entre
  jobs del ruido de semilla **se midió** (job 16726, re-hecho en el 16727 tras
  corregir la base) con un corpus nuevo (`responses_rep2/`, job 16725, 80
  llamadas): payload **idéntico** (40/40), motor y configuración idénticos,
  decisión **1,000 dentro del job** (21 pares) y **0,870 entre jobs** (23 pares;
  estricto 0,900 sobre 10 limpios), en línea con el 0,870 inclusivo de B3 (269).
  El residuo entre jobs está medido **solo en
  este brazo**, el de formato volátil: en PhysioNet con `qwen2.5:7b` la rep 0
  reproduce 402/402 decisiones, pero la salida es `normal` en las 402, así que
  ese 1,000 no distingue determinismo de salida constante. El primer intento
  publicó 0,675/0,550/0,900 con la base en la rep 2 (semilla 44) en vez de la rep
  0 (semilla 42): el índice no filtraba por repetición y quedó corregido con test
  (`base_repetition = 0`). Para separar «cambió la decisión» de «cambió el
  recorte del JSON y por tanto lo que lee la recuperación tolerante» el
  analizador publica el **estrato estricto** (pares usables sin recuperación en
  ninguno de los dos lados) y el veredicto `format_parsing`. **Medido con el
  cableado corregido** (jobs 16731/16732): estricto **0,884 (181)** en B3 y
  **0,900 (10)** en el sondeo, inclusivo **0,870 (269)** y **0,870 (23)**, con
  **21 de los 35 desacuerdos de B3 entre respuestas limpias** → el residuo entre
  jobs es de **decisión**, no del parseo, y el veredicto `format_volatile` lo
  declara desde entonces. «Decisión» aquí es la **frontera decidir/abstenerse**
  (`estado` y `estado + decisión` coinciden al milésimo): ninguna etiqueta cambia
  de un job a otro —medido, `n_discordant_label` = **0** en los dos contrastes
  (jobs 16735/16736, con el instrumento al día)—. Detalle en `repetitions.md`
  §9.11.4–§9.11.6.

**Plan de solidez externa (2026-12-06).** Si un revisor pide más margen, el
mínimo rentable es, por este orden. El **2027-01-01** el usuario aprobó
ejecutar (1) y el quinto modelo `gemma2:27b` (§5.2); el lanzamiento en servidor
y la lectura de resultados quedan pendientes:

1. **R=3 en tres celdas frontera** —`qwen2.5:7b` en `C2` y `C3` numérico,
   `llama3.1:8b` en `C1` numérico; opcional `llama` en `C4` textual—. La escala
   tiene **480 ventanas por condición** (12 sujetos × 40); R=3 son **1.440
   llamadas por celda-vista**, no 360 (la cifra anterior era un error de
   aritmética). Tres celdas: **4.320 llamadas ≈ 1 h 34** de generación (qwen
   2 × 30 min, llama 34 min); con la cuarta, 5.760 ≈ 2 h 08. Acota la varianza
   de muestreo y de motor; **no estrecha** el IC entre sujetos, que es el que
   solapa en `C2`.
2. **Brazo limpio entre jobs**: sale gratis del anterior. La rep 0 (semilla 42)
   del job nuevo de qwen `C2` frente al corpus publicado (job 16630, misma
   semilla y motor) es el contraste entre jobs en un brazo de formato estable y
   con más de una etiqueta; cierra §9.11.4 sin llamadas extra. Si se quiere
   aislar, 480 llamadas ≈ 10 min.
3. **Referencia LOSO por condición** (solo features, sin LLM): las mismas 480
   ventanas, features disponibles por condición (`C0` 18, `C1` 11, `C2` 18,
   `C3` 16, `C4` 4; `NC` no computable), z-score de la noche y regresión
   logística agrupada por sujeto. Coste medido: **2,5 s por sujeto, ≈ 30 s los
   12**; permite leer H1 como exceso sobre el techo degradado, no solo como
   nivel base. El techo es de un modelo lineal, no del LLM: se documenta como
   cota, no como resultado del modelo.
4. **Validación humana**: 200 respuestas (estratificadas por modelo × condición
   × veredicto) y 2 jueces ciegos, con κ; ≈ 3 h 20 por juez. No la ejecuta el
   agente; el protocolo queda en la tarea.

Nada de esto cambia las afirmaciones actuales: solo amplía el margen si se
pide. Las celdas de (1) se eligen por ser las de diferencia pequeña o cercana a
cero: `qwen` `C2` 0,310 frente a `medgemma` 0,254; `qwen` `C3` 0,458 frente a
`medgemma` 0,565; `llama` `C1` 0,013; y `llama` `C4` textual 0,952 (la única
celda de `C4` por debajo de 1,000).

- Alineación de motor de coherencia DREAMT: **completada** (2026-12-29);
  respuestas crudas de servidor copiadas y regenerados
  `empirical_signature_report.json`, `coherence_companion_report.json` y
  `model_comparison.json` (§5.1, §7.6).
- Heredados de WESAD: `qwen3:8b` en `C0`/`C4`, sensibilidad de temperatura,
  decisión sobre H6 y el mensaje al administrador por `sirius`.


### 7.9 Patrón empírico de `C0` y coherencia bajo degradación (protocolo v2)

**Análisis exploratorio sin llamadas nuevas (2026-12-27).** Se aplica a DREAMT el
mismo protocolo v2 congelado para WESAD
([`h5_firma_empirica.md`](h5_firma_empirica.md) §2.5–§2.6), que usa DREAMT como
**exploración secundaria y frágil de coherencia bajo degradación en otro corpus
y otra tarea, no validación externa**. Los signos
se derivan solo con etiquetas y features de `C0_clean`; las decisiones del LLM
no participan. El endpoint binario es `wake` frente a sueño (`n1`+`n2`+`rem`),
proyectado al vocabulario binario del módulo empírico (`wake` → `stress`,
sueño → `baseline`; es una proyección, no una etiqueta de estrés fisiológico).
La variante primaria usa las **14 features visibles sin temperatura**; la
temperatura queda como sensibilidad porque ya está documentada como confusor de
orden en este corpus (18 features = `v2_sensitivity18`). Las respuestas se
recuperan con `apply_recovery` (`sleep4`) y se filtran a
`valid_response`/`valid_abstention`, igual que el informe publicado.

**Compuerta y selección.** La referencia supervisada binaria `wake` vs sueño en
`C0` (regresión logística LOSO balanceada sobre `z` de la noche) da **0,718**
de balanced accuracy con las 14 features sin temperatura (n = 480; 120 `wake`,
360 sueño) y **0,736** con las 18; ambas superan la compuerta ≥ 0,70. El
protocolo v2 selecciona **7 features** presentes en los 12 pliegues LOSO:

- `acc_motion_fraction` `+1`, `acc_p95_g` `+1`, `acc_std_g` `+1`;
- `ecg_hr_bpm` `+1`, `ecg_rr_mean_ms` `−1`;
- `eda_phasic_std_us` `+1`, `eda_std_us` `+1`.

El control nulo de 200 permutaciones dentro de sujeto (semilla 42) selecciona
de media **0,065** features (mediana 0, p95 0, máx. 2) frente a las 7
observadas. La sensibilidad con temperatura selecciona 9 (las 7 anteriores más
`temp_range_degc` y `temp_std_degc`, ambas `+1`; nulo medio 0,04, máx. 2).

**Coherencia con el patrón primario (`v2_primary14`, regla espejo binaria;
lectura de patrón completo, secundaria tras la métrica condicionada de §7.10):**

| Brazo | C0 | C1 | C2 | C3 | C4 | Δ C3 vs C0 |
|---|---:|---:|---:|---:|---:|---:|
| Qwen 2.5 7B numérico | 0,690 | 0,954 | 0,846 | 0,694 | — | +0,004 |
| Qwen 2.5 7B textual | 0,630 | — | 0,721 | 0,485 | — | −0,145 |
| Llama 3.1 8B numérico | 0,743 | 0,844 | 0,919 | 0,593 | — | −0,150 |
| Llama 3.1 8B textual | 0,723 | 0,723 | 0,895 | 0,506 | — | −0,217 |
| MedGemma 4B numérico | 0,929 | 0,975 | 0,896 | 0,967 | — | +0,038 |
| MedGemma 4B textual | 0,976 | 1,000 | 0,982 | 0,938 | — | −0,038 |
| Qwen3 14B numérico | 0,654 | 1,000 (n=1) | 0,763 | 0,757 | — | +0,103 |
| Qwen3 14B textual | 0,463 | — | 0,612 | 0,167 | — | −0,297 |

Denominadores en `C0`/`C3`: 1.166/555, 1.279/330, 1.261/949, 1.201/332,
581/91, 245/16, 1.120/70 y 803/228 en ese mismo orden. En `C4_absent_core` y
`NC_absent` la mayoría de brazos no tienen pares con firma porque, sin
temperatura, apenas hay claims con signo en la evidencia restante; la única
excepción primaria es Llama textual en `C4` (0,000 sobre 8 pares con signo de
9, marcada como insuficiente), no interpretable. La sensibilidad con
temperatura reproduce las trayectorias (`C0→C3`: 0,691→0,694; 0,630→0,466;
0,743→0,596; 0,722→0,459; 0,929→0,948; 0,972→0,833) y añade una celda de `C4`
en Llama textual (0,054 sobre 37 pares) que no cambia la lectura. Para
`qwen3:14b` la sensibilidad da numérico 0,616/0,721/0,728 y textual
0,430/0,519/0,195 en `C0`/`C2`/`C3`.

**Lectura.** DREAMT no replica la jerarquía de WESAD; muestra un patrón
compatible pero frágil, en el que la trayectoria de coherencia bajo degradación
depende de la pareja **modelo × representación** (Llama cae al retirar HRV en
`C3`, Qwen numérico sube en `C1`/`C2`, MedGemma se mantiene alto). El cuarto
brazo `qwen3:14b` mantiene la lectura numérica (0,654→0,757) y añade la caída
más marcada del grid en textual (0,463→0,167 en `C3`), sin llevar la coherencia
por debajo de la del 7B en `C0`. Se presenta como exploración secundaria y
frágil en otro corpus y otra tarea, no como validación externa, réplica
completa de WESAD ni evidencia de generalidad. La
compuerta de 0,718 es marginal y tres de las siete características seleccionadas
son de aceleración (confusor de movimiento). La firma fija de sueño de V1 se
evalúa en el mismo informe solo como comparación/apéndice. Análisis exploratorio
sobre respuestas ya generadas; sin cambios en prompts, corpus, `config.json` ni
llamadas al LLM. **Motor:** los ocho brazos usan respuestas del servidor con
Ollama 0.40.6 (auditoría de motor; para `llama3.1:8b` y `medgemma:4b`
verificado en los logs de los jobs 16653 y 16692); comparación homogénea en
motor (§5.1). Script: `scripts/analyze_empirical_dreamt.py`; salida:
`results/output/DREAMT/PHASE2/scale/empirical_signature_report.json`; tests:
`tests/test_empirical_dreamt.py` (9 casos; incluye los brazos `qwen3_14b`
numérico y textual añadidos el 2026-12-28 y la auditoría de motor).

### 7.10 Coherencia condicionada a canales disponibles (2026-12-28; datos 0.40.6 del 2026-12-29)

**Análisis exploratorio sin llamadas nuevas.** La jerarquía de RQ2 distingue
dos resultados: el índice conjunto `J` como métrica de calidad de decisión y la
coherencia condicionada `R` a los canales que siguen disponibles y no aplanados
en cada condición como medida de constructo principal; ambos se leen con
cobertura, acierto sobre decididas y pares evaluables. El canal se asigna por el prefijo
canónico de la métrica (`ecg`, `eda`, `resp`, `acc`, `temp`), no por el campo
`channel` del modelo. La máscara **estricta** en DREAMT es `C0`
`ecg+eda+acc+temp`; `C1`/`C2` `ecg+acc+temp`; `C3` `eda+acc+temp`; `C4` solo
`temp`; y `NC` ninguno. La **conservadora** coincide con la estricta porque
`C2_degenerate_eda` ya es EDA a ceros (no parcial). Script:
`scripts/analyze_coherence_companion.py`; informe:
`results/output/DREAMT/PHASE2/scale/coherence_companion_report.json`; tests:
`tests/test_coherence_companion.py` (10 casos). Los IC son bootstrap percentil
agrupado por sujeto (2.000 remuestreos, semilla 0), por celda con su
denominador, y el delta emparejado usa bootstrap pareado por sujeto. La
jerarquía de RQ2 se reporta como lectura descriptiva y exploratoria.

**Tasas condicionadas (estricta; denominador entre paréntesis):**

| Brazo | C0 | C1 | C2 | C3 |
|---|---:|---:|---:|---:|
| Qwen 2.5 7B numérico | 0,690 (1166) | 0,954 (131) | 0,826 (642) | 0,686 (542) |
| Qwen 2.5 7B textual | 0,630 (1279) | — (0) | 0,737 (881) | 0,420 (286) |
| Llama 3.1 8B numérico | 0,743 (1261) | 0,844 (1007) | 0,896 (898) | 0,593 (949) |
| Llama 3.1 8B textual | 0,723 (1201) | 0,722 (839) | 0,902 (762) | 0,444 (295) |
| MedGemma 4B numérico | 0,929 (581) | 0,975 (594) | 0,958 (259) | 0,967 (91) |
| MedGemma 4B textual | 0,976 (245) | 1,000 (237) | 0,982 (169) | 0,933 (15) |
| Qwen3 14B numérico | 0,654 (1120) | 1,000 (1) | 0,680 (721) | 0,757 (70) |
| Qwen3 14B textual | 0,463 (803) | — (0) | 0,574 (378) | 0,167 (228) |

**Selección y acierto (estricta; cobertura / índice conjunto / `balanced
accuracy` sobre decididas):**

| Brazo | C0 | C1 | C2 | C3 |
|---|---|---|---|---|
| Qwen 2.5 7B numérico | 0,975/0,644/0,604 | 0,121/0,113/0,512 | 0,690/0,483/0,684 | 0,542/0,319/0,566 |
| Qwen 2.5 7B textual | 0,996/0,627/0,577 | 0,000/0,000/— | 0,946/0,615/0,584 | 0,537/0,100/0,536 |
| Llama 3.1 8B numérico | 1,000/0,702/0,603 | 0,988/0,773/0,654 | 1,000/0,860/0,640 | 0,998/0,529/0,543 |
| Llama 3.1 8B textual | 1,000/0,706/0,549 | 1,000/0,698/0,567 | 1,000/0,883/0,543 | 1,000/0,194/0,499 |
| MedGemma 4B numérico | 0,848/0,410/0,665 | 0,785/0,619/0,698 | 0,448/0,250/0,683 | 0,156/0,100/0,797 |
| MedGemma 4B textual | 0,838/0,254/0,576 | 0,781/0,219/0,569 | 0,727/0,173/0,575 | 0,481/0,017/0,506 |
| Qwen3 14B numérico | 0,858/0,492/0,676 | 0,002/0,002/— | 0,887/0,467/0,679 | 0,075/0,046/0,667 |
| Qwen3 14B textual | 0,902/0,329/0,559 | 0,000/0,000/— | 0,769/0,377/0,556 | 0,292/0,037/0,500 |

`C4` y `NC` no son evaluables con la máscara condicionada (solo queda
temperatura o ningún canal) y el `C1` del 7B textual no tiene pares evaluables
(0 decisiones de 480); la tabla de patrón completo de §7.9 se conserva como
lectura secundaria. Las tasas altas pueden ser engañosas: MedGemma textual
mantiene 0,933 de coherencia en `C3` (15 pares) pero baja el índice conjunto
de 0,254 a 0,017 y el acierto sobre decididas de 0,576 a 0,506. Por el
desbalance wake/sueño (120/360), `J` balanceado por clase cae en `C3` de 0,688
a 0,185 (Llama textual) y de 0,281 a 0,022 (MedGemma textual), y `J` por clase
(wake/sueño) es 0,167/0,203 y 0,033/0,011; los IC y denominadores completos de
`J`, `R`, cobertura, acierto, `V`, `K` y `J` por clase están en S9. La caída de
Llama al retirar HRV en `C3` y la estabilidad de MedGemma se mantienen con la
máscara condicionada; sigue sin replicarse la jerarquía de WESAD. El cuarto
brazo `qwen3:14b` cae en `C3` textual a 0,167 de coherencia condicionada (228 pares),
0,037 de `J` y 0,292 de cobertura, con `V` todavía en 0,646 y `K` en 0,679;
$J$ por clase es 0,017/0,044 (wake/sueño) y $J$ balanceado 0,031, de modo que
la caída no se explica solo por abstención. En numérico su `J` cae de 0,492 a
0,046 en `C3` con cobertura 0,075, y su `C1` tiene un único par (no
interpretable). **Motor:** los ocho brazos usan respuestas del servidor con
Ollama 0.40.6 (auditoría de motor; para `llama3.1:8b` y `medgemma:4b`
verificado en los logs de los jobs 16653 y 16692); comparación homogénea en
motor (§5.1). La compuerta de 0,718 es marginal y tres de las siete
características son de aceleración; no se ejecuta un subanálisis ad hoc sin
aceleración, que sería exploratorio y, si rebajara la compuerta, confirmaría
que DREAMT no sostiene generalidad.
