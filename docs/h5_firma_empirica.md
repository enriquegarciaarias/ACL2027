# H5 · Patrón empírico de `C0` para la coherencia (reformulación post-V1)

**Estado:** diseño congelado y análisis de sensibilidad ejecutado el
**2026-12-27** sobre las respuestas WESAD ya generadas. El **protocolo v2**
(§2.5) es el patrón primario candidato del manuscrito nuevo y se congeló por
diagnósticos solo-`C0` antes de leer las trayectorias de coherencia; el patrón
pooled de §2.2 se conserva como **baseline v1** reproducible. Es una
**reformulación post hoc** del eje de coherencia de H5, no un preregistro
retroactivo y no sustituye la firma fisiológica congelada de
[`h5_relevancia.md`](h5_relevancia.md) ni sus resultados publicados. El
manuscrito nuevo vive en `paper/manuscriptV2`; `paper/manuscriptV1` conserva la
versión con la firma fisiológica. **DREAMT (`scale`, 12 sujetos)** se incorpora
como **exploración secundaria y frágil de coherencia** en el eje de coherencia bajo degradación
(§2.6 y §5.6): el mismo protocolo v2 se aplica al contraste binario `wake`
frente a sueño (`n1`+`n2`+`rem`), con las 14 features visibles sin temperatura
como variante primaria.

---

## 1. Por qué se reformula

La firma primaria de H5 (12 features) fijó sus signos a partir de literatura y
mecanismo fisiológico antes de medir la coherencia. Eso permitió auditar la
decisión sin usar etiquetas, pero deja dos objeciones:

1. Es un **prior fisiológico externo** y no un patrón aprendido del propio
   corpus; su generalización a otros datasets no está garantizada.
2. SWELL-KW mostró que la firma puede fallar (P0 4/11) y que la etiqueta de
   bloque está confundida con el orden (`N` primero). Una firma ajustada a esas
   etiquetas aprendería el confusor, no fisiología del estrés.

Si el objetivo principal es la **divergencia del modelo al degradar** y no la
validación fisiológica de sus afirmaciones, se puede sustituir el prior externo
por un **patrón empírico derivado de `C0`** en el propio corpus, con su
accuracy de referencia como control de fiabilidad. La coherencia pasa a ser
«coherencia con el patrón del endpoint en `C0`», no una verdad fisiológica
universal.

---

## 2. Definición congelada

### 2.1. Corpus y endpoint

- **WESAD**, sujetos de evaluación `S5`–`S17` (12 sujetos; 424 ventanas
  primarias).
- Endpoint binario `stress` vs `non-stress` con la variante primaria
  **`schmidt`**: `non-stress` = `baseline` + `amusement`; `meditation` queda
  fuera.
- Condiciones: `C0_clean`, `C1_partial_resp`, `C2_partial_eda`,
  `C4_total_eda`, `C5_total_both`.
- Representación numérica y textual; modelos Qwen 2.5 7B, Qwen3 14B y Gemma 2
  27B. Los brazos sin datos locales se reportan como **`missing`** y no se
  imputan.
- Sin llamadas nuevas al LLM; no se tocan prompts, corpus, condiciones ni
  `config.json`.

### 2.2. Patrón empírico v1 y LOSO (baseline reproducible)

Esta es la derivación simple que se ejecutó primero y se conserva como
referencia; el protocolo v2 de §2.5 es el que se congela como variante primaria
del manuscrito nuevo.

Para cada sujeto de evaluación `j`, se derivan los signos `s_j(m)` con las
ventanas de `C0_clean` de los **otros 11 sujetos** (`train = eval \ {j}`),
usando solo las etiquetas de `C0`:

```text
d_j(m) = median_{stress, C0, train} z(m) - median_{non-stress, C0, train} z(m)
s_j(m) = +1 si d_j(m) > 0; -1 si d_j(m) < 0; 0 si d_j(m) = 0 o indefinido
```

El `z` es la misma representación que vio el LLM (mediana/IQR del sujeto en
`C0`, con el recorte de `z_scores`). No se usan las decisiones del LLM en `C0`
ni las condiciones degradadas para fijar el patrón.

Se reportan dos conjuntos de features, ambos con el mismo procedimiento:

- **`empirical_primary` (12 features):** las mismas de la firma fisiológica de
  V1. Aísla el cambio de **fuente del signo** respecto a los resultados
  publicados.
- **`empirical_extended` (19 features):** todas las features visibles en el
  prompt en `C0` (sin temperatura). Comprueba si el resultado depende de haber
  seleccionado previamente las 12 fisiológicas.

La derivación con todos los sujetos se guarda solo como tabla descriptiva
(`sign_tables.*.full`) y para medir estabilidad entre pliegues; **no** se usa
para evaluar las respuestas del propio sujeto.

**Regla de estabilidad.** Una feature es estable si su signo coincide con el de
la tabla completa en los 12 pliegues LOSO y no es cero. El análisis primario
conserva las 12 features (o las 19 extendidas) con el signo de cada pliegue
para aislar el cambio de fuente del signo; como sensibilidad se añaden
`empirical_primary_stable` (subconjunto estable de las 12) y
`empirical_extended_stable` (subconjunto estable de las 19). Las features
inestables se reportan y no se eligen signos a mano.

### 2.3. Coherencia y divergencia

La definición de coherencia es la de H5 (Sección
[`h5_relevancia.md`](h5_relevancia.md) §3), sustituyendo `s(m)` por `s_j(m)`:

- una afirmación **apoya** la decisión si su dirección coincide con el signo
  empírico de la clase predicha (para `non-stress`, el signo se invierte);
- la **contradice** si va en sentido opuesto;
- `stable` es **neutro**; una feature sin signo o fuera del conjunto es
  `no_signature`; `abstain` queda fuera de la tasa.

`R_E(c)` es la fracción de afirmaciones con signo empírico que apoyan la
decisión entre las que toman partido; `ΔR_E(c) = R_E(c) - R_E(C0)`. La
veracidad local, la abstención/cobertura y los cambios de decisión se reutilizan
sin cambios; la lectura de degradación combina esas métricas con `R_E`.

### 2.4. Compuerta de fiabilidad

El patrón empírico solo es interpretable si la **referencia supervisada en
`C0`** separa el endpoint: se exige `balanced_accuracy_binary ≥ 0,70` (mismo
umbral objetivo que SWELL-KW). En WESAD la referencia del diseño primario es
**0,894**; la compuerta pasa. Si un corpus futuro no la supera, el patrón puede
reflejar el confusor de la etiqueta y no debe usarse para leer coherencia. En
SWELL-KW la referencia `ecg_eda` de fase 0 fue 0,6995 (`minimum`) y P0 4/11;
este análisis no rehabilita ese corpus.

### 2.5. Protocolo v2 congelado (patrón primario del manuscrito nuevo)

El baseline pooled de §2.2 puede estar dominado por los sujetos con más
ventanas y no selecciona variables: conserva todas las features de un conjunto
previamente elegido a mano. El protocolo v2 formaliza la extracción con
diagnósticos solo-`C0` y LOSO anidado por sujeto:

1. **Efecto robusto por sujeto.** Para cada sujeto de entrenamiento `i` y cada
   feature `m`, en `C0_clean`:
   `e_i(m) = median_{stress, i} z(m) - median_{non-stress, i} z(m)`.
   `non-stress` = `baseline` + `amusement`; `meditation` queda fuera. Cada
   sujeto produce un único efecto y pesa igual, independientemente de su número
   de ventanas.
2. **Agregación y contraste.** El efecto agregado es `median_i e_i(m)` y se
   contrasta con un **Wilcoxon signed-rank bilateral** sobre los efectos por
   sujeto. El signo v2 es el signo de esa mediana entre sujetos.
3. **Control de multiplicidad.** Se calculan q-valores **Benjamini-Hochberg**
   sobre las features evaluadas y se seleccionan las que cumplen `q < 0,05`,
   disponibilidad ≥ 50 % de los sujetos y signo agregado no nulo. Una feature
   no seleccionada queda **sin firma** (no entra en el denominador de
   coherencia).
4. **LOSO anidado.** Para evaluar al sujeto `j`, el efecto, el contraste, el
   filtro FDR y la tabla de signos se calculan **solo con los otros 11
   sujetos**. No hay fuga de ventanas ni de sujeto.
5. **Espacio de features y sensibilidad.** La variante primaria,
   `v2_extended`, parte de las 19 features visibles en `C0` (sin temperatura) y
   no usa un subconjunto fisiológico previo. Se reportan además:
   `v2_primary12` (el mismo protocolo restringido a las 12 features de V1) y
   `v2_all_features` (sin filtro FDR, todas las features con signo no nulo).
6. **Calibración nula.** Se ejecutan 200 permutaciones de etiquetas dentro de
   cada sujeto (semilla 42), conservando el número de ventanas por clase y
   sujeto, para estimar cuántas features seleccionaría el procedimiento por
   azar.

La selección entre variantes se decide por diagnósticos de `C0` (estabilidad
entre pliegues, consistencia de signo, disponibilidad, control nulo y
compuerta de referencia), **no** por la forma de las trayectorias de coherencia.
El protocolo v2 no cambia la definición de coherencia de H5: solo sustituye el
origen de los signos y añade su filtro de selección.

Una sonda exploratoria de *stability selection* multivariante con penalización
L1 y bootstrap por sujeto (no congelada como primaria) seleccionó solo 3–7
features por pliegue, dominadas por EDA colineal y con baja recurrencia entre
pliegues; por eso el protocolo primario es el contraste univariante por sujeto
con FDR y no se usa esa variante para fijar el patrón.

### 2.6. DREAMT como exploración secundaria y frágil

DREAMT aporta una tarea adicional (estadios de sueño con wearable) como
exploración secundaria y frágil, con una
familia de modelos (`qwen2.5:7b`, `llama3.1:8b`, `medgemma:4b`; numérico y
textual) y la extensión post hoc `qwen3:14b` (mismas dos representaciones y seis
condiciones; servidor 0.40.6, sin *thinking*, semilla 42). El análisis empírico
usa la cohorte de escala ya generada (12 sujetos, 480 ventanas muestreadas por
condición) y **no hace llamadas nuevas**:

- **Endpoint binario:** `wake` frente a sueño (`n1`+`n2`+`rem`), derivado de
  las etiquetas de `C0_clean`. Para reutilizar el módulo empírico, `wake` ocupa
  el lado positivo del patrón (`stress` en el módulo) y las tres fases de
  sueño el lado negativo (`baseline`); es una proyección del endpoint, no una
  etiqueta de estrés fisiológico.
- **Variante primaria (`v2_primary14`):** las 14 features visibles en `C0` sin
  temperatura. La temperatura se excluye de la primaria porque ya está
  documentada como confusor de orden en DREAMT; las 18 features visibles
  (`v2_sensitivity18`, con `temp_range_degc` y `temp_std_degc`) se reportan
  como sensibilidad.
- **Protocolo:** idéntico a §2.5 — efecto por sujeto dentro de `C0`, mediana
  entre sujetos, Wilcoxon signed-rank bilateral, BH-FDR `q < 0,05` y
  selección/signos en LOSO anidado por sujeto; nulo de 200 permutaciones dentro
  de sujeto (semilla 42). El `z` usa la referencia de la noche completa del
  sujeto (`reference/{sujeto}.json`), la misma representación que vio el LLM.
- **Compuerta:** referencia supervisada binaria LOSO con regresión logística
  balanceada sobre las features de `C0`; mismo umbral de balanced accuracy
  ≥ 0,70 que en WESAD.
- **Coherencia:** regla espejo binaria de `coherence_signatures`: una decisión
  `wake` usa el signo del patrón y una decisión de sueño (`n1`/`n2`/`rem`) el
  signo opuesto. Las no seleccionadas quedan sin firma. Como comparación/apéndice
  se evalúa también la firma fija de sueño de V1 (`fixed_v1`, multiclase). Las
  respuestas se recuperan con `apply_recovery` (`sleep4`) y se filtran a
  `valid_response`/`valid_abstention`, igual que el informe publicado de
  DREAMT.

La lectura de DREAMT es de **coherencia bajo degradación** (condiciones del
diseño `scale`); no reabre RQ1 ni la firma fisiológica de V1 ni convierte a
DREAMT en réplica de la jerarquía de WESAD. La compuerta de 0,718 es marginal y
tres de las siete características seleccionadas son de aceleración, de modo que
el endpoint `wake`--sueño está parcialmente confundido con movimiento; es una
exploración secundaria y no evidencia de generalidad. Es un análisis post hoc
sobre respuestas ya generadas.

---

## 3. Qué se congela y qué no se afirma

- **No** se presenta este análisis como confirmatorio ni preregistrado: se
  planificó después de V1 y los resultados de V1 ya se conocían. El protocolo
  v2 se congela con diagnósticos solo-`C0` y se reporta como **análisis de
  sensibilidad post hoc**; las cifras de V1 se conservan como referencia
  histórica.
- **No** se cambian los resultados publicados, la firma fisiológica, la familia
  confirmatoria de RQ2 de V1, el corpus, los prompts ni `config.json`.
- **No** se afirma que el patrón empírico sea fisiología universal: en un corpus
  con etiqueta confundida aprenderá el confusor. La coherencia es relativa al
  endpoint del corpus.
- Se reportan todos los brazos disponibles; los ausentes se marcan como
  `missing` y no se extrapolan.
- El patrón se deriva con `C0` del mismo corpus y se evalúa con LOSO por
  sujeto: no hay fuga del sujeto evaluado, pero sí es un patrón aprendido del
  corpus. La coherencia resultante es relativa al endpoint del corpus, no una
  medida de verdad fisiológica universal; las tasas absolutas de V1 y del
  patrón empírico no son directamente comparables como si una fuera el patrón
  «verdadero».

---

## 4. Análisis y reproducción

Script: `scripts/analyze_empirical_signature.py` (sin LLM). Salida:
`results/output/WESAD/PHASE2/empirical_signature_report.json`.

```bash
python scripts/analyze_empirical_signature.py
```

La salida incluye: definición, compuerta de referencia, tablas de signos v1 y
v2 (completas, por pliegue, frecuencia de selección y control nulo), y para
cada brazo × condición las lecturas `fixed_primary`, `empirical_primary`,
`empirical_primary_stable`, `empirical_extended`,
`empirical_extended_stable`, `v2_extended`, `v2_primary12` y
`v2_all_features` con tasa, categorías, por lado, por canal, media macro y
recuentos por sujeto.

Script de DREAMT: `scripts/analyze_empirical_dreamt.py` (sin LLM). Salida:
`results/output/DREAMT/PHASE2/scale/empirical_signature_report.json`. Incorpora
`engine_audit` y aborta si los brazos mezclan motor o falta su procedencia
(§5.1 de [`escala_dreamt.md`](escala_dreamt.md)).

Tests: `tests/test_empirical_signature.py` (derivación v1, exclusión de
`meditation`, empate/ausente, LOSO sin fuga, subconjunto estable, signos
opuestos para `non-stress`, BH-FDR, efecto por sujeto, selección v2 solo con
consistencia y LOSO v2 sin fuga; 12 casos) y `tests/test_empirical_dreamt.py`
(mapeo binario de etiquetas, compuerta de referencia, regla espejo de
coherencia, recuperación y filtrado, extremo a extremo con fixture DREAMT,
brazos `qwen3_14b` numérico/textual y auditoría de motor; 9 casos).

---

## 5. Resultados ejecutados (2026-12-27)

Ejecución local sin llamadas nuevas: **6 brazos completos** (Qwen 2.5 7B y
Qwen3 14B, numérico y textual; Gemma 2 27B numérico y textual) tras
sincronizar el grid completo de Gemma 2. El informe completo está en
`results/output/WESAD/PHASE2/empirical_signature_report.json`.

### 5.1. Compuerta y estabilidad del patrón

- **Compuerta de referencia:** `balanced_accuracy_binary` de la referencia
  supervisada en `C0` **0,894** (n = 424; `amusement`, `baseline`, `stress`);
  supera el umbral 0,70. La compuerta pasa, así que el patrón es interpretable
  como patrón del endpoint de WESAD.
- **Signos primarios (12 features):** 11/12 tienen el mismo signo en los 12
  pliegues LOSO; solo `ecg_rmssd_ms` cambia en un pliegue (11/12). Todos los
  signos coinciden con la firma fisiológica de V1 salvo `resp_rate_bpm`, que
  pasa de `+1` a `−1`. En las 19 extendidas, 18/19 son estables (la misma
  `ecg_rmssd_ms`). El subconjunto primario estable tiene 11 features (sin
  `ecg_rmssd_ms`); el extendido estable, 18.

### 5.2. Coherencia con el patrón empírico (`empirical_primary`)

Tasa de coherencia de las respuestas ya generadas usando signos LOSO (12
features).

| Brazo | C0 | C1 | C2 | C4 | C5 | Δ C4 vs C0 | Δ C5 vs C0 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen 2.5 7B numérico | 0,693 | 0,701 | 0,623 | 0,533 | 0,628 | −0,161 | −0,065 |
| Qwen 2.5 7B textual | 0,740 | 0,714 | 0,682 | 0,416 | 0,386 | −0,324 | −0,353 |
| Qwen3 14B numérico | 0,687 | 0,668 | 0,585 | 0,724 | 0,746 | +0,037 | +0,059 |
| Qwen3 14B textual | 0,738 | 0,740 | 0,819 | 0,802 | 0,818 | +0,064 | +0,080 |
| Gemma 2 27B numérico | 0,861 | 0,851 | 0,757 | 0,803 | 0,812 | −0,057 | −0,048 |
| Gemma 2 27B textual | 0,774 | 0,783 | 0,756 | 0,820 | 0,746 | +0,046 | −0,029 |

La dirección de degradación de V1 se conserva: el 7B textual se hunde al
retirar la EDA (`C4`/`C5`), el 7B numérico baja moderadamente en `C4`, el 14B
sube en `C4`/`C5` (más en textual, con `C2` textual sobre solo 155 pares con
signo, por lo que esa celda es frágil), Gemma 2 numérico baja poco y Gemma 2
textual sube ligeramente en `C4` y queda justo por debajo de `C0` en `C5`, sin
colapso. Las tasas de `C0` son mayores que con la firma fisiológica
(0,631/0,691/0,631/0,688/0,782/0,751) porque el único signo que cambia es
`resp_rate_bpm` y el patrón se aprende del mismo corpus; por eso no se comparan
tasas absolutas entre patrones, sino las trayectorias de divergencia.

Las dos sensibilidades confirman la lectura: el subconjunto primario estable
(sin `ecg_rmssd_ms`) mantiene el signo de todos los cambios `C0→C4/C5`
(`C0` 0,732/0,785/0,738/0,784/0,890/0,828; `C5`
0,621/0,314/0,811/0,876/0,863/0,805) y el extendido de 19 features conserva la
misma dirección salvo el 14B numérico, que queda casi plano (`C4` −0,008;
`C5` +0,016) en vez de ligeramente positivo.

### 5.3. Lectura del baseline v1

El patrón empírico no necesita el prior fisiológico para reproducir la
divergencia por condición y por representación que el manuscrito nuevo usa como
eje. Sigue siendo un análisis **post hoc** sobre respuestas ya generadas, con
LOSO por sujeto pero con el patrón aprendido del mismo corpus: no se presenta
como confirmatorio ni reemplaza la firma congelada de V1.

### 5.4. Protocolo v2 congelado: selección y control nulo

Con las 19 features visibles, el protocolo v2 selecciona **14 features** con
signo estable en los 12 pliegues LOSO (mismo signo en todos; en el pliegue
`S16` se añaden además `resp_n_cycles` y `resp_rate_bpm`, ambos `−1`, hasta 16
features en ese pliegue):

- **ECG (3):** `ecg_hr_bpm` `+1`, `ecg_n_beats` `+1`, `ecg_rr_mean_ms` `−1`.
- **EDA (8):** `eda_mean_us`, `eda_phasic_std_us`,
  `eda_scr_amplitude_max_us`, `eda_scr_amplitude_mean_us`, `eda_scr_count`,
  `eda_scr_rate_per_min`, `eda_std_us`, `eda_tonic_mean_us`, todas `+1`.
- **Respiración (3):** `resp_amplitude_pct` `+1`, `resp_interval_cv` `+1`,
  `resp_std_pct` `+1`.

Quedan fuera por el filtro FDR: `ecg_rmssd_ms` y `ecg_sdnn_ms` (consistencia de
signo 0,50; q = 0,677), `eda_slope_us_per_s` (q = 0,261), `resp_n_cycles`
(q = 0,100) y `resp_rate_bpm` (q = 0,081). El control nulo de 200 permutaciones
dentro de sujeto selecciona de media **0,05 features** (mediana 0, p95 0, máx.
4), frente a las 14 observadas. La compuerta de referencia sigue en **0,894**
(≥ 0,70). La variante restringida a las 12 features de V1 selecciona 9
(ECG/EDA, sin respiración), lo que muestra cómo el conjunto extendido evita
depender solo de EDA.

### 5.5. Coherencia con el protocolo v2 (`v2_extended`)

Tasa de coherencia de las respuestas ya generadas usando el patrón v2 LOSO
(14 features seleccionadas por pliegue; las no seleccionadas no firman).

| Brazo | C0 | C1 | C2 | C4 | C5 | Δ C4 vs C0 | Δ C5 vs C0 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen 2.5 7B numérico | 0,775 | 0,792 | 0,706 | 0,517 | 0,657 | −0,258 | −0,118 |
| Qwen 2.5 7B textual | 0,831 | 0,793 | 0,775 | 0,495 | 0,407 | −0,337 | −0,425 |
| Qwen3 14B numérico | 0,762 | 0,765 | 0,690 | 0,781 | 0,819 | +0,020 | +0,057 |
| Qwen3 14B textual | 0,788 | 0,808 | 0,844 | 0,838 | 0,903 | +0,050 | +0,115 |
| Gemma 2 27B numérico | 0,913 | 0,909 | 0,831 | 0,845 | 0,895 | −0,067 | −0,018 |
| Gemma 2 27B textual | 0,877 | 0,887 | 0,867 | 0,857 | 0,850 | −0,020 | −0,027 |

Lectura: la divergencia principal se mantiene: el 7B textual se hunde al
retirar la EDA (`C4`/`C5`), el 7B numérico cae en `C4` y menos en `C5`, el 14B
sube en `C4`/`C5` (más en textual; `C2` textual sigue sobre 180 pares con
signo, frágil) y Gemma 2 numérico baja poco. Con el protocolo v2, Gemma 2
textual baja ligeramente en `C4` y `C5` (en el baseline v1 subía en `C4`:
+0,046), sin colapso; la heterogeneidad modelo × representación es el hallazgo,
no una jerarquía. Los denominadores de `v2_extended` son 1.403/1.257/1.817/
2.044/998/1.397 en `C0` y 1.406/1.191/1.816/1.137/841/851 en `C4`.

Las sensibilidades no cambian la lectura cualitativa: `v2_primary12` acentúa
los cambios (7B textual `C0→C4/C5` 0,819→0,344/0,247; 14B numérico
0,779→0,872/0,886; 14B textual 0,816→0,924/0,948) pero con denominadores
mucho menores porque al quitar respiración el patrón queda dominado por EDA/HR
(`C2` textual del 14B: 92 pares); `v2_all_features` (sin filtro FDR) reproduce
la misma dirección (7B textual 0,719→0,474/0,438; 14B numérico 0,685→0,716/
0,727; 14B textual 0,712→0,756/0,809; Gemma textual 0,763→0,749/0,697).

**Lectura conjunta.** El protocolo v2 formaliza la extracción con pesos
iguales por sujeto, control de multiplicidad y LOSO anidado, y conserva la
divergencia bajo degradación sin usar el prior fisiológico ni decisiones del
LLM. Sigue siendo un análisis **post hoc** sobre respuestas ya generadas; el
patrón es relativo al endpoint de WESAD y no una firma fisiológica universal.
La inclusión de features de recuento/cobertura (`ecg_n_beats`) y la exclusión
de `resp_rate_bpm` se reportan como límites del patrón, no se corrigen a mano.

### 5.6. DREAMT como exploración secundaria y frágil (`v2_primary14`)

Ejecución local sin llamadas nuevas sobre las respuestas ya generadas de
DREAMT `scale` (4 modelos × 2 representaciones × 6 condiciones; 23.040
respuestas, recuperación `--recovery` aplicada). Informe en
`results/output/DREAMT/PHASE2/scale/empirical_signature_report.json`. Los seis
brazos previos usan las respuestas locales 0.30.7 y `qwen3:14b` es servidor
0.40.6; el motor es un confusor declarado y la comparación entre brazos es
descriptiva (`docs/escala_dreamt.md` §5.1 y §7.6).

**Compuerta y selección.** La referencia supervisada binaria `wake` vs sueño
en `C0` da **0,718** de balanced accuracy con las 14 features sin temperatura
(n = 480; 120 `wake`, 360 sueño) y **0,736** con las 18 (incluida
temperatura); ambas superan la compuerta de 0,70. Con el protocolo v2, la
variante primaria sin temperatura selecciona **7 features** presentes en los
12 pliegues LOSO:

- `acc_motion_fraction` `+1`, `acc_p95_g` `+1`, `acc_std_g` `+1`;
- `ecg_hr_bpm` `+1`, `ecg_rr_mean_ms` `−1`;
- `eda_phasic_std_us` `+1`, `eda_std_us` `+1`.

El control nulo de 200 permutaciones selecciona de media **0,065** features
(mediana 0, p95 0, máx. 2) frente a las 7 observadas. La sensibilidad con las
18 features selecciona **9** (las 7 anteriores más `temp_range_degc` `+1` y
`temp_std_degc` `+1`), con nulo de media 0,04 y máx. 2.

**Coherencia con el patrón primario (`v2_primary14`).** Tasa de coherencia de
las respuestas recuperadas; las celdas sin pares con signo se marcan como no
evaluables porque en `C4`/`NC_absent` la evidencia restante produce sobre todo
claims sin firma (sin temperatura):

| Brazo | C0 | C1 | C2 | C3 | C4 | Δ C3 vs C0 |
|---|---:|---:|---:|---:|---:|---:|
| Qwen 2.5 7B numérico | 0,674 | 0,859 | 0,831 | 0,746 | — | +0,073 |
| Qwen 2.5 7B textual | 0,638 | — (n=3) | 0,715 | 0,687 | — | +0,050 |
| Llama 3.1 8B numérico | 0,756 | 0,853 | 0,871 | 0,549 | — | −0,207 |
| Llama 3.1 8B textual | 0,702 | 0,670 | 0,852 | 0,452 | — | −0,250 |
| MedGemma 4B numérico | 0,946 | 0,965 | 0,960 | 0,956 | — | +0,010 |
| MedGemma 4B textual | 0,989 | 0,999 | 0,992 | 0,953 | — | −0,036 |
| Qwen3 14B numérico (post hoc) | 0,654 | 1,000 (n=1) | 0,763 | 0,757 | — | +0,103 |
| Qwen3 14B textual (post hoc) | 0,463 | — | 0,612 | 0,167 | — | −0,297 |

Denominadores en `C0`/`C3`: 1.121/682 (7B numérico), 1.151/614 (7B textual),
893/536 (Llama numérico), 946/345 (Llama textual), 629/363 (MedGemma
numérico), 620/233 (MedGemma textual), 1.120/70 (Qwen3 14B numérico) y 803/228
(Qwen3 14B textual). En `C4_absent_core` y `NC_absent` no hay pares con firma
en la mayoría de brazos; la única excepción primaria es Llama textual en `C4`
(0,065 sobre 199 pares con signo de 265), que no se interpreta. La
sensibilidad con temperatura (`v2_sensitivity18`) reproduce las mismas
trayectorias (C0→C3: 0,670→0,735; 0,638→0,683; 0,756→0,545; 0,702→0,434;
0,942→0,923; 0,989→0,953) y añade en `C4`/`NC` celdas de Llama y MedGemma
que no cambian la lectura; para Qwen3 14B da 0,616/0,721/0,728 (numérico) y
0,430/0,519/0,195 (textual) en `C0`/`C2`/`C3`.

**Lectura.** DREAMT no replica la jerarquía de WESAD; muestra un patrón
compatible pero frágil, en el que la trayectoria de coherencia bajo degradación
depende del **modelo × representación** (Llama cae al retirar HRV en `C3`,
Qwen numérico sube en `C1`/`C2`, MedGemma se mantiene alto en todo el grid). La
extensión `qwen3:14b` mantiene la lectura numérica (0,654→0,757) y añade la
caída más marcada del grid en textual (0,463→0,167 en `C3`). Se presenta como
**exploración secundaria y frágil**, no como réplica completa de WESAD ni como
evidencia de generalidad: la compuerta de 0,718 es marginal, tres de las siete
características son de aceleración y varias celdas no son evaluables. La firma
fija de V1 (`fixed_v1`) se conserva como comparación en el informe (tasas `C0`
0,767–0,989 en el grid, con las mismas limitaciones de espectro de clase ya
documentadas en [`escala_dreamt.md`](escala_dreamt.md)). Sigue siendo un
análisis post hoc; la comparación de Qwen3 14B con los brazos previos mezcla
motores (0.40.6 frente a 0.30.7) y es descriptiva.

### 5.7. Métricas complementarias y coherencia condicionada (sin llamadas nuevas)

`scripts/analyze_coherence_companion.py` recalcula, a partir de las respuestas
ya generadas y del patrón empírico v2 con LOSO anidado, la veracidad (`V`), la
coherencia condicionada a canales disponibles (`R`, primario de constructo), la
fracción de afirmaciones veraces con firma contrarias a la decisión (`K`), la
cobertura, el acierto sobre decididas, la coherencia emparejada, el índice
conjunto (`J`, primario de calidad de decisión) y su versión balanceada y por
clase, con IC bootstrap agrupados por sujeto (2.000 remuestreos, semilla 0),
numeradores/denominadores y delta emparejado por sujeto. La coherencia de
patrón completo, sin condicionar por canal, se conserva como lectura
secundaria. Escribe `coherence_companion_report.json` junto a cada informe de
patrón empírico (`results/output/WESAD/PHASE2/` y
`results/output/DREAMT/PHASE2/scale/`) y la suite
`tests/test_coherence_companion.py` (8 casos) cubre el emparejado, el índice
conjunto, el acierto sobre decididas, la disociación veracidad--coherencia, la
exclusión por máscara de canal, el bootstrap, `J` balanceado/por clase,
cobertura y contrarias con denominador.

**Definición condicionada.** El canal de cada afirmación se asigna por el
prefijo canónico de la métrica (`ecg`, `eda`, `resp`, `acc`, `temp`), no por el
campo `channel` del modelo. En cada condición solo entran las afirmaciones con
firma cuyo canal sigue disponible y no aplanado:

- **máscara estricta** (primaria): WESAD `C0` `ecg+eda+resp`; `C1`
  `ecg+eda`; `C2_partial_eda` `ecg+eda(parcial)+resp`; `C4` `ecg+resp`; `C5`
  `ecg`. DREAMT `C0` `ecg+eda+acc+temp`; `C1`/`C2` `ecg+acc+temp`; `C3`
  `eda+acc+temp`; `C4` solo `temp`; `NC` ninguno;
- **máscara conservadora** (sensibilidad): en WESAD `C2_partial_eda` excluye
  también la EDA parcial (`ecg+resp`); en DREAMT coincide con la estricta porque
  `C2_degenerate_eda` ya es EDA a ceros en la definición estricta.

**WESAD (estricta; tasa y denominador entre paréntesis):**

| Brazo | C0 | C4 | C5 | C0→C4 Δ emparejado [IC 95 %] | C0→C5 Δ emparejado [IC 95 %] |
|---|---|---|---|---|---|
| 7B numérico | 0,775 (1403) | 0,685 (648) | 0,773 (617) | −0,090 [−0,169; −0,014] | −0,002 [−0,089; +0,079] |
| 7B textual | 0,831 (1257) | 0,758 (736) | 0,713 (841) | −0,073 [−0,126; −0,028] | −0,118 [−0,202; −0,047] |
| 14B numérico | 0,762 (1817) | 0,515 (810) | 0,391 (483) | −0,203 [−0,323; −0,070] | −0,321 [−0,455; −0,169] |
| 14B textual | 0,788 (2044) | 0,701 (595) | 0,769 (477) | −0,080 [−0,160; −0,007] | −0,005 [−0,083; +0,078] |
| Gemma 2 numérico | 0,913 (998) | 0,783 (383) | 0,813 (230) | −0,099 [−0,193; −0,025] | −0,075 [−0,190; −0,007] |
| Gemma 2 textual | 0,877 (1397) | 0,755 (428) | 0,767 (480) | −0,067 [−0,130; −0,007] | −0,062 [−0,152; +0,023] |

El delta emparejado se calcula sobre las ventanas decididas en `C0` y en la
condición degradada (no sobre la columna `C0` completa). Todas las caídas
`C0→C4` excluyen cero; en `C5` la caída es heterogénea y solo es significativa
en 7B textual, 14B numérico y Gemma 2 numérico. La
sensibilidad conservadora de `C2` da 0,688/0,768 (7B num/text), 0,653/0,783
(14B num/text) y 0,812/0,863 (Gemma num/text), sin cambiar la dirección. La
veracidad condicionada se mantiene en 0,752–0,997 y `K` condicionada en
`C0/C4/C5` va de 0,194/0,311/0,218 (7B numérico) y 0,119/0,255/0,290 (7B
textual) a 0,197/0,434/0,486 (14B numérico) o 0,088/0,192/0,185 (Gemma
textual). El índice conjunto primario `J` `C0/C4/C5` (IC 95 % y $n_J/424$ en
S6) es 0,715 [0,642; 0,793]/0,684/0,719 (7B numérico), 0,689/0,620/0,594 (7B
textual), 0,741/0,417/0,300 (14B numérico), 0,741/0,292/0,309 (14B textual;
cobertura 0,998→0,434/0,425, acierto 0,880→0,632/0,536), 0,814/0,410/0,269
(Gemma numérico) y 0,804/0,446/0,446 (Gemma textual); el delta emparejado de
`J` excluye cero en `C4`/`C5` para 14B y Gemma 2, mientras `J` balanceado
por clase y los IC completos de cobertura, acierto, `V`, `K` y `J` están en
S6. La caída de `R` en `C4` es significativa en los seis brazos y en `C5` solo
en 7B textual, 14B numérico y Gemma numérico.

**DREAMT (estricta, sin cambios respecto a la conservadora):** tasas
`C0/C1/C2/C3`: 7B numérico 0,674/0,859/0,779/0,745; 7B textual
0,638/—(3 pares)/0,736/0,548; Llama numérico 0,756/0,853/0,870/0,548; Llama
textual 0,702/0,670/0,886/0,378; MedGemma numérico 0,946/0,965/0,961/0,956;
MedGemma textual 0,989/0,999/0,992/0,936; Qwen3 14B numérico
0,654/1,000(1 par)/0,680/0,757 y Qwen3 14B textual
0,463/—(0 pares)/0,574/0,167. `C4` y `NC` no son evaluables con la máscara
condicionada (solo queda temperatura o ningún canal); el `C1` del 7B textual
tiene tres pares, el del 14B numérico uno y el textual ninguno, y no se
interpretan. Los seis brazos previos son respuestas locales 0.30.7 y Qwen3 14B
es servidor 0.40.6 (`docs/escala_dreamt.md` §5.1 y §7.6); la comparación entre
brazos es descriptiva.

**Selección y acierto en DREAMT (estricta).** Cobertura / índice conjunto
condicionado / `balanced accuracy` sobre decididas, `C0/C1/C2/C3`:

| Brazo | C0 | C1 | C2 | C3 |
|---|---|---|---|---|
| 7B numérico | 1,000/0,583/0,597 | 0,706/0,498/0,630 | 0,994/0,598/0,656 | 0,992/0,617/0,563 |
| 7B textual | 1,000/0,590/0,593 | 0,004/0,004/— | 1,000/0,650/0,586 | 0,915/0,233/0,538 |
| Llama numérico | 1,000/0,644/0,585 | 1,000/0,775/0,667 | 1,000/0,802/0,626 | 1,000/0,521/0,551 |
| Llama textual | 1,000/0,675/0,581 | 1,000/0,637/0,564 | 1,000/0,871/0,549 | 1,000/0,225/0,518 |
| MedGemma numérico | 0,996/0,615/0,640 | 0,977/0,783/0,680 | 0,875/0,635/0,673 | 0,800/0,550/0,661 |
| MedGemma textual | 0,988/0,787/0,584 | 0,956/0,931/0,558 | 0,967/0,800/0,583 | 0,892/0,308/0,493 |
| Qwen3 14B numérico (post hoc) | 0,858/0,492/0,676 | 0,002/0,002/— | 0,887/0,467/0,679 | 0,075/0,046/0,667 |
| Qwen3 14B textual (post hoc) | 0,902/0,329/0,559 | 0,000/0,000/— | 0,769/0,377/0,556 | 0,292/0,037/0,500 |

Las tasas altas pueden ser engañosas: el 7B textual en `C1` solo decide 2 de
480 ventanas; Llama textual en `C3` cae de 0,675 a 0,225 en índice conjunto y
MedGemma textual mantiene 0,936 de coherencia en `C3` pero baja el índice
conjunto de 0,787 a 0,308 y el acierto de 0,584 a 0,493. Qwen3 14B cae en `C3`
textual a 0,167 de coherencia condicionada, 0,037 de índice conjunto y 0,292
de cobertura, con veracidad `V` 0,646 y contrarias `K` 0,679; $J$ por clase es
0,017/0,044 y $J$ balanceado 0,031. Por el desbalance wake/sueño (120/360), `J`
balanceado por clase cae en `C3` de 0,661 a 0,242 (Llama textual) y de 0,800 a
0,278 (MedGemma textual), y por clase (wake/sueño) es 0,275/0,208 y
0,217/0,339; los IC y $n_J/480$ están en S9. La compuerta de 0,718 es marginal,
tres de las siete características son de aceleración y no se intenta rescatar
DREAMT con un subanálisis ad hoc sin aceleración (sería exploratorio y, si la
compuerta cae, confirmaría que no sostiene generalidad).

**Lectura secundaria de patrón completo (definición sin condicionar).** En
WESAD (`C0`→`C4`/`C5`) la veracidad se mantiene en 0,752–0,997 mientras la
coherencia del 7b textual cae 0,831→0,407 y sus contrarias suben 0,119→0,659;
el 14b textual sube a 0,903 pero decide solo el 42,5 % de las ventanas (índice
conjunto 0,741→0,410) y Gemma 2 mantiene cambios pequeños. En DREAMT, Qwen 7b
numérico `C1` baja el índice conjunto 0,583→0,498 con cobertura 0,706; Llama
textual `C3` cae 0,675→0,263; MedGemma textual `C3` mantiene la coherencia
emparejada (0,987→0,952) pero baja el índice conjunto 0,787→0,365. Esa lectura
no condiciona por canal y se reporta como secundaria en el suplemento. El
análisis sigue siendo post hoc y sin familia confirmatoria adicional para RQ2.
