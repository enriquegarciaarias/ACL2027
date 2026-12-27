# H5 · Patrón empírico de `C0` para la coherencia (reformulación post-V1)

**Estado:** diseño congelado y análisis de sensibilidad ejecutado el
**2026-12-27** sobre las respuestas WESAD ya generadas. Es una **reformulación
post hoc** del eje de coherencia de H5, no un preregistro retroactivo y no
sustituye la firma fisiológica congelada de
[`h5_relevancia.md`](h5_relevancia.md) ni sus resultados publicados. El
manuscrito nuevo vive en `paper/manuscript`; `paper/manuscriptV1` conserva la
versión con la firma fisiológica.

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

### 2.2. Patrón empírico y LOSO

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

---

## 3. Qué se congela y qué no se afirma

- **No** se presenta este análisis como confirmatorio ni preregistrado: se
  planificó después de V1 y los resultados de V1 ya se conocían. En el
  manuscrito nuevo es un **análisis de sensibilidad post hoc** y las cifras de
  V1 se conservan como referencia histórica.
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

La salida incluye: definición, compuerta de referencia, tablas de signos
completas y por pliegue, estabilidad entre pliegues, y para cada brazo ×
condición las lecturas `fixed_primary`, `empirical_primary`,
`empirical_primary_stable`, `empirical_extended` y
`empirical_extended_stable` con tasa, categorías, por lado, por canal, media
macro y recuentos por sujeto.

Tests: `tests/test_empirical_signature.py` (derivación, exclusión de
`meditation`, empate/ausente, LOSO sin fuga, subconjunto estable y signos
opuestos para `non-stress`; 7 casos).

---

## 5. Resultados ejecutados (2026-12-27)

Ejecución local sin llamadas nuevas: 5 brazos completos (Qwen 2.5 7B y Qwen3
14B, numérico y textual; Gemma 2 27B numérico) y Gemma 2 27B textual marcado
como `missing` por no estar sincronizado en local. El informe completo está en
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
features); `—` = brazo/condición no disponible.

| Brazo | C0 | C1 | C2 | C4 | C5 | Δ C4 vs C0 | Δ C5 vs C0 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen 2.5 7B numérico | 0,693 | 0,701 | 0,623 | 0,533 | 0,628 | −0,161 | −0,065 |
| Qwen 2.5 7B textual | 0,740 | 0,714 | 0,682 | 0,416 | 0,386 | −0,324 | −0,353 |
| Qwen3 14B numérico | 0,687 | 0,668 | 0,585 | 0,724 | 0,746 | +0,037 | +0,059 |
| Qwen3 14B textual | 0,738 | 0,740 | 0,819 | 0,802 | 0,818 | +0,064 | +0,080 |
| Gemma 2 27B numérico | 0,861 | — | — | 0,803 | 0,812 | −0,057 | −0,048 |
| Gemma 2 27B textual | `missing` | — | — | — | — | — | — |

La dirección de degradación de V1 se conserva: el 7B textual se hunde al
retirar la EDA (`C4`/`C5`), el 7B numérico baja moderadamente en `C4`, el 14B
sube en `C4`/`C5` (más en textual, con `C2` textual sobre solo 155 pares con
signo, por lo que esa celda es frágil) y Gemma 2 numérico baja poco. Las tasas
de `C0` son mayores que con la firma fisiológica (0,631/0,691/0,631/0,688/
0,782) porque el único signo que cambia es `resp_rate_bpm` y el patrón se
aprende del mismo corpus; por eso no se comparan tasas absolutas entre
patrones, sino las trayectorias de divergencia.

Las dos sensibilidades confirman la lectura: el subconjunto primario estable
(sin `ecg_rmssd_ms`) mantiene el signo de todos los cambios `C0→C4/C5`
(`C0` 0,732/0,785/0,738/0,784/0,890; `C5` 0,621/0,314/0,811/0,876/0,863) y
el extendido de 19 features conserva la misma dirección salvo el 14B numérico,
que queda casi plano (`C4` −0,008; `C5` +0,016) en vez de ligeramente positivo.

### 5.3. Lectura

El patrón empírico no necesita el prior fisiológico para reproducir la
divergencia por condición y por representación que el manuscrito nuevo usa como
eje. Sigue siendo un análisis **post hoc** sobre respuestas ya generadas, con
LOSO por sujeto pero con el patrón aprendido del mismo corpus: no se presenta
como confirmatorio ni reemplaza la firma congelada de V1. Gemma 2 textual queda
pendiente de sincronización para repetir la comprobación completa.
