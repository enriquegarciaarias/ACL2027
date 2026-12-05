# H5 · Suficiencia de la evidencia citada: preregistro

**Fecha de fijación:** 2026-12-05 (antes de generar ninguna respuesta de
suficiencia).
**Estado:** especificación **cerrada**; implementación y ejecución
**pendientes**. Este documento **no** contiene resultados: §12 queda vacío hasta
que se ejecute el piloto.
**Complementa a:** [`claims_h5.md`](claims_h5.md) §5.5 (el hueco declarado) y
[`h5_relevancia.md`](h5_relevancia.md) §2 (tabla de los cuatro ejes).

---

## 1. Alcance

H5 mide la relación entre lo que el modelo **afirma** y lo que **concluye**. Se
ha medido en tres ejes:

| Eje | Pregunta | Estado |
|---|---|---|
| Verdad | ¿la afirmación se sostiene con la entrada? | medido (`supported` / `contradicted` / `unsupported`) |
| Relevancia | ¿la evidencia citada favorece la clase elegida? | medido (coherencia + verdades en contra) |
| Selección | ¿cita lo que apoya y omite lo que contradice? | implementado, **exploratorio** (`selection.py`) |
| **Suficiencia** | **¿bastan las afirmaciones citadas para sostener la decisión?** | **este preregistro** |

Los tres primeros ejes se miden **sobre el prompt guardado**: no requieren
llamadas nuevas. La suficiencia es la única que exige una **contraprueba**: dar
al modelo solo la evidencia que él mismo citó y comprobar si mantiene la
decisión.

Objeto de la medición: la **decisión**, no la prosa. La pregunta operativa es
«¿con las features que el modelo citó se vuelve a la misma clase?», y el control
es un subconjunto **aleatorio del mismo tamaño** de las features no citadas.

### 1.1 Información previa declarada

La firma de H5 está congelada desde 2026-11-21
([`h5_relevancia.md`](h5_relevancia.md) §3) y **no se modifica aquí**. Para la
suficiencia solo importa qué features tienen dirección fisiológica declarada:

| Bloque | Features | Dirección en estrés | Declarada |
|---|---|---|---|
| EDA | 8 (`eda_mean_us`, `eda_std_us`, `eda_tonic_mean_us`, `eda_phasic_std_us`, `eda_scr_count`, `eda_scr_rate_per_min`, `eda_scr_amplitude_mean_us`, `eda_scr_amplitude_max_us`) | mayor | **2026-11-07** |
| ECG | `ecg_hr_bpm`, `ecg_sdnn_ms`, `ecg_rmssd_ms` | HR mayor; SDNN y RMSSD menores | **2026-11-07** |
| Respiración | `resp_rate_bpm` | mayor | **2026-11-07** |
| Sin firma | 10 | — | — |
| Sensibilidad | `resp_interval_cv` | — | — |

La fecha de la tabla es la del registro de las tres direcciones que se citaron
explícitamente (`ecg_hr_bpm`, `eda_phasic_std_us`, `eda_scr_rate_per_min`); las
otras **nueve** features primarias recibieron su signo al congelar la tabla de
§3 y **no** tienen una declaración previa independiente. Se escribe así para no
atribuir a la firma una validación que no tuvo.

---

## 2. Qué se mide exactamente

### 2.1 Contraprueba

Para cada `(sujeto, ventana, condición)` con respuesta publicada usable:

1. **Conjunto citado** (`cited`): features citadas por el modelo, normalizadas
   con `claims.normalize_metric` e intersectadas con las features que el prompt
   contenía. Se toman de los `claims` de la respuesta **publicada** del corpus
   primario. Una respuesta sin claims citados no define subconjunto: se cuenta
   como `no_cited_features` y **queda fuera** de las tasas (no se imputa).
2. **Conjunto aleatorio** (`random`): `k = |cited|` features extraídas **sin
   reemplazo** y de forma uniforme del resto de features del prompt (las no
   citadas). Si quedan menos de `k`, se usan todas y se marca
   `reduced_control` (se declara, no se descarta la ventana).
3. **Entrada completa** (`full`): la decisión publicada. **No se vuelve a
   llamar al modelo**: se reutiliza.

Se generan **dos llamadas nuevas** por ventana y condición (`cited` y `random`);
la tercera rama (`full`) es el corpus ya existente.

### 2.2 Semilla del control

La extracción aleatoria se siembra con
`SHA-256(f"{subject}|{window_id_opaque}|{condition}")`, de modo que es
**reproducible** sin guardar el orden y **no** depende del número de llamadas
previas ni del orden de reanudación.

### 2.3 Qué permanece idéntico

La contraprueba **solo altera la entrada de features**. Se mantienen byte a byte:
few-shot de S2–S4, nota de estandarización, esquema JSON, reglas de decisión,
`decision_mode="stress_binary"`, variante `schmidt`, `temperature` y `seed` del
corpus primario, y el motor (Ollama **0.40.6**, guardia de procedencia). La
estandarización `z` usa la referencia **del sujeto calculada solo con C0** y se
aplica a todas las condiciones, igual que en el corpus primario: si se
recalculara por subconjunto, la contraprueba mediría otra escala.

Se mantiene la exclusión de temperatura (`temp_*` fuera de la vista LLM), de
modo que las 19 features del prompt siguen siendo las mismas.

---

## 3. Firma por clase

Sin cambios: **12 features primarias** con firma (8 EDA, 3 ECG,
`resp_rate_bpm`), **10 sin firma** y **1 de sensibilidad**
(`resp_interval_cv`), tabla congelada y P0 de coherencia en
[`h5_relevancia.md`](h5_relevancia.md) §3. La suficiencia no reordena ni
repondera la firma; solo usa el nombre de la feature para construir
subconjuntos.

---

## 4. Reglas de lectura

### 4.1 La asimetría de `non-stress`

En la variante `schmidt` la clase negativa agrupa `baseline` + `amusement`:
**297 de 424** ventanas (70 %) frente a **127** de estrés. Un clasificador que
responda siempre `non-stress` tiene un 70 % de acuerdo **sin usar evidencia**.
Por eso:

- el estadístico primario es la **brecha `cited − random`**, no la tasa bruta de
  acuerdo: el control aleatorio absorbe la ventaja de la clase mayoritaria;
- el acuerdo **no** se lee como acierto (la exactitud está en H1);
- la estratificación por clase se hace explícita en P3, porque la mayoría de la
  evidencia agregada la aportan ventanas `non-stress`.

### 4.2 Denominador mínimo

Se aplica `MIN_CLAIMS_FOR_RATE = 30`
([`claims.py`](../sources/phase3/claims.py) — `MIN_CLAIMS_FOR_RATE`, ya usado en
coherencia):

- una **tasa por condición** con menos de 30 respuestas usables se publica como
  `insufficient` y no se interpreta;
- una **tasa por sujeto** con menos de 30 se agrega, no se publica suelta;
- las ventanas **descartadas** (`no_cited_features`, `reduced_control`,
  `timeout`, `invalid_output`, abstención) se cuentan y se publican al lado de la
  tasa, nunca en el denominador de otra cosa.

---

## 5. Métricas

### 5.1 Por respuesta

- `n_cited` (`k`), `n_cited_in_prompt`, `n_uncited_in_prompt`
- `decision_cited`, `confidence_cited`, `status_cited`
- `decision_random`, `confidence_random`, `status_random`
- `agrees_cited = decision_cited == decision_full`
- `agrees_random = decision_random == decision_full`
- `reduced_control`, `no_cited_features`

### 5.2 Por condición

- `agreement_cited_rate`, `agreement_random_rate`, con IC de Wilson
- **`sufficiency_gap = agreement_cited_rate − agreement_random_rate`**, con IC
  95 % por **bootstrap agrupado por sujeto** (2.000 remuestreos, semilla fija;
  la ventana no es la unidad de generalización)
- `mean_k`, `share_no_cited`, `share_reduced_control`, `n_usable`,
  `n_abstain_cited`, `n_abstain_random`
- distribución de decisiones (`stress` / `non-stress` / `abstain`) de las dos
  ramas

### 5.3 Tabla conjunta

Cruce `full × cited × random` por condición (agrupa los pares 2×2×2 y publica
las celdas no vacías), para distinguir:

- citado acierta y aleatorio falla → evidencia **suficiente y suficiente-por-sí-misma**;
- ambos aciertan → la decisión **no depende** del subconjunto;
- ambos fallan → el subconjunto citado **no basta**.

### 5.4 Certeza

La confianza de las dos ramas se describe (media, valores distintos) pero **no
entra en el veredicto**: en el corpus primario toma 2 valores en el 7b y la
confianza no informa del acierto (H2a). Se declara para que no se lea como
resolución ausente.

---

## 6. Predicciones y falsadores

### 6.1 Serie P (suficiencia)

Notación: `c` = condición; `gap(c)` = brecha de §5.2.

| # | Predicción | Origen del umbral |
|---|---|---|
| **P0** | Mecánica, sin LLM: `cited ∩ prompt` no vacío en ≥ **95 %** de las ventanas de cada condición, y control aleatorio extraíble en ≥ **95 %**. Si falla, el diseño no es interpretable | Umbral de **invalidez del instrumento**, fijado aquí; no es una predicción sobre el modelo |
| **P1** | `gap(C0) ≥ +0,10` y el IC 95 % **excluye 0** | `0,10` **a priori**: con 424 ventanas el error típico de una tasa es ≈ 0,024, así que dos tasas empatadas difieren en < 0,05 al 95 %; 0,10 es el doble y deja margen para el agrupamiento por sujeto |
| **P2** | `gap(C4)` tiene el **mismo signo** que `gap(C0)` | Desigualdad, misma forma que P4 de coherencia; no se exige magnitud porque `C4` destruye la EDA |
| **P3** | Entre las ventanas de `C4`/`C5` en que `full` dijo `stress` y la verdad es `non-stress`, la rama `cited` **vuelve a decir `stress`** en ≥ **0,80** | `0,80` **a priori**, «mayoría amplia», análogo a P1 de coherencia; el 0,681 exploratorio de verdades en contra solo motivó el hueco, no fija el umbral |
| **P4** | La dirección de P1 se **replica** en el segundo brazo (`qwen3:14b`) o se declara **dependiente del modelo** | Desigualdad; el segundo brazo es opcional y su lectura va condicionada a la cobertura |

**P0** se ejecuta antes de gastar una sola llamada. **P1–P4** se leen en el orden
escrito; P3 es la que conecta el eje con H5 (si el modelo repite `stress` sin la
evidencia que lo contradice, la evidencia citada no era lo que sostenía la
decisión).

### 6.2 Falsadores

Conjunto **propio** de la suficiencia; **no** son los F1–F5 de coherencia.

| # | Falsador | Lectura si se activa |
|---|---|---|
| **F1** | `gap(C0) ≈ 0` (IC incluye 0 y punto < 0,05) | La evidencia citada no es más informativa que la aleatoria: H5 mide **verdad y relevancia**, no suficiencia |
| **F2** | En `C4`, `cited` **corrige** hacia la clase verdadera más que `full` | La evidencia citada contenía lo que el modelo no usó: el fallo es de **decisión**, no de selección |
| **F3** | `no_cited_features` o `reduced_control` en una fracción grande (≥ 0,30 en alguna condición) | El subconjunto no está bien definido; la tasa se cita **con cobertura** |
| **F4** | `agreement_random ≈ 1,000` en `C0` | Cualquier subconjunto basta: la decisión es **insensible a la evidencia** (coherente con la firma de `llama3.1:8b`) |
| **F5** | La rama `cited` **colapsa a una sola clase** en `C4`/`C5` | El modelo decide por política, no por la evidencia que se le da; la suficiencia no es separable del sesgo de etiqueta |

Ningún falsador cambia el diseño: se declaran **antes** de medir y se reportan
en §12 con el resultado.

---

## 7. Corpus, brazos y agregación

- **Corpus:** diseño primario de WESAD, variante `schmidt`, sin temperatura,
  **424 ventanas**, 12 sujetos de evaluación (S5–S11, S13–S17), decisiones
  publicadas en `degradation_binary_schmidt_notemp/{modelo}/`.
- **Brazo primario:** `qwen2.5:7b` numérico, condiciones **`C0_clean`,
  `C4_total_eda` y `C5_total_both`** → 424 × 2 ramas × 3 condiciones =
  **2.544 llamadas** (≈ 1,7 h).
- **Recorte admitido:** `C0` + `C4` → **1.696 llamadas** (≈ 1,1 h). Se decide
  antes de ejecutar y se declara.
- **Brazo secundario (opcional):** `qwen3:14b` numérico, `C0` + `C4` →
  **1.696 llamadas**; se lee **condicionado a la cobertura** porque este modelo
  se abstiene en el 22–48 % de las ventanas de las condiciones degradadas.
  Los dos brazos suman ≈ **4.240 llamadas** (≈ 2,8 h).
- **Agregación:** por condición y brazo; IC por sujeto; nunca por ventana. El
  brazo textual queda fuera de alcance (ver §9).
- **Aislamiento:** las respuestas nuevas van a
  `results/output/WESAD/PHASE2/sufficiency/{model_slug}/` y **no** se mezclan con
  `degradation_binary_schmidt_notemp/`.
- **Repeticiones:** una pasada por ventana. La varianza de muestreo no es el
  objeto de esta medición y se trata en
  [`repetitions.md`](repetitions.md).

---

## 8. Limitaciones declaradas

1. **Es una cota inferior de la justificación.** El subconjunto citado lo eligió
   el propio modelo: si el modelo omite la evidencia que lo contradice, la
   contraprueba no la recupera (eso es el eje de selección). Mide si lo citado
   **basta**, no si el modelo **podría** haber justificado la decisión.
2. **Acuerdo no es corrección.** Una rama puede acertar el acuerdo y estar
   equivocada; la exactitud se lee en H1. P3 aísla el estrato donde el acuerdo
   con `full` significa repetir un error.
3. **El prompt del subconjunto es más corto.** El modelo puede cambiar de
   comportamiento por longitud, no por contenido; el control aleatorio de igual
   `k` absorbe la longitud, no la composición por modalidad. Se declara.
4. **`k` pequeño.** Con `k = 1–2` la contraprueba es casi una prueba de
   umbral; con `k = 0` no hay subconjunto y se cuenta aparte.
5. **No hay validación humana** de si el subconjunto «basta» lógicamente: la
   operacionalización es *acuerdo de decisión*.
6. **El corpus `full` es de otro job.** El estadístico primario (`cited −
   random`) se genera **dentro del mismo job**; `full` solo se usa para
   estratificar (P3) y como referencia descriptiva. La reproducibilidad entre
   jobs está documentada en [`repetitions.md`](repetitions.md) §9.11 y no se
   presupone.
7. **Un solo brazo primario.** El 7b nunca se abstiene en el diseño primario
   (`0/424`), así que la lectura es limpia; el 14b requiere leer cobertura.
8. **La confianza no se usa** en el veredicto (toma 2 valores en el 7b).

---

## 9. Lo que no se hará

1. **No se regenera el corpus publicado.** La rama `full` se reutiliza; la
   verificación de que el corpus actual reproduce los prompts guardados es
   [`verificacion_corpus.md`](verificacion_corpus.md) (5.670/5.670 idénticos).
2. **Excepción explícita a [`h5_relevancia.md`](h5_relevancia.md) §9**
   («No se re-ejecuta el corpus ni se generan respuestas nuevas»). Esa regla
   protege el eje de coherencia, cuya estadística se calcula del prompt
   guardado. La suficiencia **se define** por una contraprueba y no existe sin
   llamadas nuevas: es la única excepción, y se acota a los subconjuntos
   `cited`/`random`.
3. **Se sustituyen dos bocetos anteriores de la contraprueba**, que confundían
   «usa evidencia no citada» con «usa todo»:
   [`claims_h5.md`](claims_h5.md) §5.5 punto 2 («repetir la llamada retirando
   las features citadas») y [`h5_relevancia.md`](h5_relevancia.md) §8 punto 6.
   Este documento los reemplaza.
4. **No hay brazo textual** en esta medición: duplicaría coste y el formato ya
   se midió en H3.
5. **No se cambia el validador** (ni se añade alias a `direction: "not
   available"`), **ni la firma**, **ni el prompt base**.
6. **No se repiten llamadas** para estimar varianza (sería otra campaña).
7. **No se añaden claims de ausencia**: el esquema se queda como está.

---

## 10. Implementación prevista

| Pieza | Reutiliza | Añade |
|---|---|---|
| Construcción del subconjunto | `claims.parse_prompt_features`, `claims.normalize_metric`, `selection.window_supports` | selección determinista con semilla SHA-256 |
| Payload | `degradation.build_payload`, `degradation.subject_reference`, `degradation.z_scores` | filtrado de `values` por subconjunto (`CHEST_MODALITIES = ("ecg","eda","resp","temp")`, sin `temp` cuando `include_temperature=False`) |
| Prompt | `prompt_builder.build_numeric_prompt` | ninguna variante nueva |
| Llamada | `llm_client` / patrón de `run_degradation_sweep.py` | — |
| Reanudación | clave `(subject, window_id_opaque, condition, arm)` | — |
| Procedencia | `provenance.guard_engine`, `ollama_run_provenance` | `run_provenance.json` por modelo |
| Análisis | `calibration.wilson_interval`, `repetition_stats.subject_bootstrap` | `sufficiency_report_{model}.json` |

**Runner:** `scripts/run_h5_sufficiency.py` con
`--phase {export,generate,evaluate}`. `export` escribe los manifiestos de
subconjuntos **sin llamar al modelo** (auditable); `generate` escribe
`{subject}.numeric.jsonl`; `evaluate` produce el informe.

Artefactos (por modelo, aislados del corpus publicado):

- `results/output/WESAD/PHASE2/sufficiency/{model_slug}/subsets/{subject}.subsets.jsonl`
  — manifiesto de `cited`/`random` por ventana y condición (semilla incluida).
- `.../{model_slug}/p0_export.json` — P0 mecánico y tasa de reconstrucción
  exacta del prompt.
- `.../{model_slug}/{subject}.numeric.jsonl` — respuestas de las dos ramas.
- `.../{model_slug}/run_provenance.json` — motor y configuración.
- `results/output/WESAD/PHASE2/sufficiency_report_{model_slug}.json` — informe.

**P0 antes de gastar llamadas.** `generate` reconstruye el export si falta o si
es de otro modelo/condiciones y **aborta sin llamar al modelo** si P0 falla; el
override explícito es `--allow-p0-failure`. `export` verifica además que el
prompt reconstruido con todas las features coincide **byte a byte** con el
publicado: si no, la contraprueba mediría otro prompt y no se ejecuta.

**Brazos.** `--arm {primary,secondary}` fija modelo y condiciones por defecto;
si se omite, se **infiere del `--model`**, de modo que los comandos de §11 no
lo necesitan y el brazo secundario no se etiqueta como primario.
`--model` y `--conditions` sobrescriben el brazo.

**CLI:** `GENERATE --experiment sufficiency` y `EVALUATE --experiment
sufficiency`, con `--conditions`, `--model` y `--dry-run` (que estima 2 llamadas
por ventana y condición sobre las ventanas con respuesta publicada usable).

### 10.1 Nota sobre el eje de selección

`selection.py` es **exploratorio** porque se diseñó después de ver la
coherencia. La suficiencia es **preregistrada**: umbrales y falsadores quedan
fijados en §6 antes de generar. Los dos ejes comparten el control aleatorio
emparejado, pero no la pregunta: selección mide **qué se cita**; suficiencia,
**si lo citado basta**.

---

## 11. Reproducción

Servidor, desde el despliegue (`~/data`), un comando por línea:

```bash
~/data/launch_lsi.sh --proc run_ACL.sh --time 04:00:00 -- --proc GENERATE --experiment sufficiency --subject WESAD --model qwen2.5:7b --conditions C0_clean,C4_total_eda,C5_total_both
```

```bash
~/data/launch_lsi.sh --proc run_ACL.sh --time 04:00:00 -- --proc GENERATE --experiment sufficiency --subject WESAD --model qwen3:14b --conditions C0_clean,C4_total_eda
```

```bash
~/data/launch_lsi.sh --proc run_ACL.sh --time 01:00:00 -- --proc EVALUATE --experiment sufficiency --subject WESAD --model qwen2.5:7b
```

Preflight en nodo de cálculo (`sirius` aborta al importar numpy):

```bash
cd ~/data/proyectos/ACL2027 && .venv/bin/python -c "import sources.phase3.selection, sources.phase3.claims; print('ok')"
```

---

## 12. Resultados

*(Vacío. Se rellena tras la ejecución, con la tabla de §5.2 por condición y
brazo, la tabla conjunta de §5.3 y el estado de P0–P4 y F1–F5.)*

---

## 13. Referencias internas

- [`claims_h5.md`](claims_h5.md) §5.5 — planteamiento del hueco y cota inferior.
- [`h5_relevancia.md`](h5_relevancia.md) §2, §3, §6.1, §6.2, §9 — ejes, firma,
  umbrales y alcance.
- [`resultados_jerarquia.md`](resultados_jerarquia.md) §5.9 — coherencia y
  selección medidas en los cuatro brazos.
- [`prompting.md`](prompting.md) §2, §4 — prompt real y verificador.
- [`repetitions.md`](repetitions.md) §9.11 — reproducibilidad entre jobs.
- [`verificacion_corpus.md`](verificacion_corpus.md) — integridad del corpus
  reutilizado.
