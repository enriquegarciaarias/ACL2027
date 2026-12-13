# H5 · Suficiencia de la evidencia citada: preregistro

**Fecha de fijación:** 2026-12-05 (antes de generar ninguna respuesta de
suficiencia).
**Estado:** especificación **cerrada** e **implementada**; medición **ejecutada
el 2026-12-06** (resultados en §12). Las predicciones y falsadores de §6 se
fijaron antes de generar ninguna respuesta y no se han modificado.
**Complementa a:** [`claims_h5.md`](claims_h5.md) §5.5 (el hueco declarado) y
[`h5_relevancia.md`](h5_relevancia.md) §2 (tabla de los cuatro ejes).

---

> **Formulación vigente (2026-12-12).** El paper `paper/ACL2027` alinea H5 con el
> preregistro: la coherencia entre las afirmaciones **con firma** y la decisión,
> independiente de la veracidad. La suficiencia es la contraprueba de esa
> relación —si lo citado basta para reproducir la decisión—, no una hipótesis
> distinta. Usa las features citadas y la reproducción de la decisión; **no
> depende de la etiqueta de verdad de los claims**. Este documento conserva su
> preregistro (2026-12-05).

## 1. Alcance

H5 mide la relación entre lo que el modelo **afirma** y lo que **concluye**. Se
ha medido en cuatro ejes:

| Eje | Pregunta | Estado |
|---|---|---|
| Veracidad | ¿la afirmación se sostiene con la entrada? | medido (`supported` / `contradicted` / `unsupported`) |
| Coherencia | ¿la evidencia citada favorece la clase elegida? | medido (tasa de coherencia + afirmaciones verdaderas contrarias a la decisión) |
| Selección | ¿cita lo que apoya y omite lo que contradice? | implementado, **exploratorio** (`selection.py`) |
| **Suficiencia** | **¿bastan las afirmaciones citadas para sostener la decisión?** | **medido** (2026-12-06; §12) |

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
tasa de coherencia):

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
| **P3** | Entre las ventanas de `C4`/`C5` en que `full` dijo `stress` y la verdad es `non-stress`, la rama `cited` **vuelve a decir `stress`** en ≥ **0,80** | `0,80` **a priori**, «mayoría amplia», análogo a P1 de coherencia; el 0,681 exploratorio de afirmaciones verdaderas contrarias a la decisión solo motivó el hueco, no fija el umbral |
| **P4** | La dirección de P1 se **replica** en el segundo brazo (`qwen3:14b`) o se declara **dependiente del modelo** | Desigualdad; el segundo brazo es opcional y su lectura va condicionada a la cobertura |

**P0** se ejecuta antes de gastar una sola llamada. **P1–P4** se leen en el orden
escrito; P3 es la que conecta el eje con H5 (si el modelo repite `stress` sin la
evidencia que lo contradice, la evidencia citada no era lo que sostenía la
decisión).

### 6.2 Falsadores

Conjunto **propio** de la suficiencia; **no** son los F1–F5 de coherencia.

| # | Falsador | Lectura si se activa |
|---|---|---|
| **F1** | `gap(C0) ≈ 0` (IC incluye 0 y punto < 0,05) | La evidencia citada no es más informativa que la aleatoria: H5 mide **veracidad y coherencia**, no suficiencia |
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
  **Ampliación declarada (2026-12-06):** se añade `C5_total_both` al brazo
  secundario (+848 llamadas) para cerrar el eje con la evidencia completamente
  degradada; la ejecución y su lectura están en §12.1 y §12.7–§12.8. El
  conjunto preregistrado de `P1`–`P4` sigue siendo `C0`+`C4`; `C5` se publica
  como descriptivo y **no** se usa para sostener ni para refutar esas
  predicciones.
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
tasa de coherencia. La suficiencia es **preregistrada**: umbrales y falsadores quedan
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
~/data/launch_lsi.sh --proc run_ACL.sh --time 04:00:00 -- --proc GENERATE --experiment sufficiency --subject WESAD --model qwen3:14b --conditions C0_clean,C4_total_eda,C5_total_both
```

```bash
~/data/launch_lsi.sh --proc run_ACL.sh --time 01:00:00 -- --proc EVALUATE --experiment sufficiency --subject WESAD --model qwen2.5:7b
```

```bash
~/data/launch_lsi.sh --proc run_ACL.sh --time 01:00:00 -- --proc EVALUATE --experiment sufficiency --subject WESAD --model qwen3:14b --conditions C0_clean,C4_total_eda,C5_total_both
```

`EVALUATE` del secundario **debe** llevar `--conditions`: su defecto es el
conjunto preregistrado (`C0`+`C4`) y, si el corpus tiene respuestas de `C5`, el
runner ahora **aborta** en vez de publicar un informe que las omita en silencio
(la guarda se añadió tras la incidencia del §12.1).

Preflight en nodo de cálculo (`sirius` aborta al importar numpy):

```bash
cd ~/data/proyectos/ACL2027 && .venv/bin/python -c "import sources.phase3.selection, sources.phase3.claims; print('ok')"
```

---

## 12. Resultados

**Ejecutado el 2026-12-06** (código `34d6f0d`) con el `GENERATE` y el
`EVALUATE` del §11 sobre el corpus primario. Informes:
`results/output/WESAD/PHASE2/sufficiency_report_qwen2_5_7b.json` y
`..._qwen3_14b.json`. Los dos `GENERATE` están aislados en
`sufficiency/{model_slug}/` y no tocan el corpus publicado. Los dos informes se
**regeneraron** el mismo día (14:22 y 14:24, jobs 17415 y 17416, sin llamadas
al modelo) con el denominador corregido de `reduced_control` (§12.1). El `C5`
del 14b se generó entre las 12:26 y las 13:22 CET (848 llamadas) y el
`EVALUATE` de las 14:24 lo omitió; el informe definitivo se escribió a las
17:46 (job 17418, 17 s) con las tres condiciones. El `GENERATE` previo
(job 17417, 41 s) **no gastó llamadas**: las 2.544 ramas ya estaban en el
corpus (1.696 de `C0`/`C4` y 848 de `C5`).

### 12.1 Incidencias de ejecución (declaradas)

El `EVALUATE` del brazo secundario se lanzó cuando
`build_evaluate_argv` no reenviaba `--model`: el runner cayó al brazo
primario y **reescribió el informe del 7b con las mismas cifras** (jobs 17392 y
17393, 09:51 y 10:51 del 2026-12-06). Se corrigió el mismo día —reenvío de
`--model`, eco de `modelo/condiciones/brazo` y aborto si no hay respuestas del
modelo pedido—, se regeneró el informe del secundario y se añadieron dos
aserciones de regresión. El contenido del informe del 7b es válido —17393
solo replicó lo que ya había calculado 17392— y el del 14b se regeneró después
(`generated_at` 10:08Z). Los dos `GENERATE` sí reenviaban el modelo.

La segunda incidencia es de instrumento: `share_reduced_control` se dividía por
`n_usable` en vez de por las ventanas evaluadas, contra la regla de §4.2
(«las ventanas descartadas se publican al lado de la tasa, nunca en el
denominador de otra cosa»). El informe del 14b publicaba **2,3** en
`C5_total_both` (imposible: 2,3 controles reducidos por ventana) y 0,622 en
`C4`, y con ese 0,622 se activaba **F3 por artefacto**. Corregido el denominador
y añadido `test_share_reduced_control_divides_by_evaluated_windows`, los dos
`EVALUATE` se repitieron (jobs 17415 y 17416, 17 y 16 s): el `C4` del 14b da
**0,140** y **F3 no se activa en ningún brazo**. Las cifras de brecha, `n` y
abstenciones no cambian, porque no dependen de ese denominador.

La tercera incidencia es de **alcance**: el informe del secundario se escribió
con las condiciones por defecto del brazo (`C0`+`C4`) aunque el corpus ya
contenía `C5` desde las 13:22; la condición sobrante se omitió **en silencio** y
el eje parecía incompleto (de ahí que `AGENTS.md` la diera por no medida). Se
corrigió pidiendo las tres condiciones (`--conditions`, job 17418, 17 s) y se
añadió al runner la guarda `unexpected_generated_conditions`, que **aborta** si
hay respuestas de condiciones que el informe no evaluaría, con su test de
regresión. La **ampliación del brazo secundario a `C5`**, decidida después de
ver `C0`/`C4`, se declara aquí: no forma parte del conjunto preregistrado de
`P1`–`P4` y se publica como descriptivo (§12.7–§12.8). Las 848 ramas de `C5` se
generaron con el código anterior al fix de métricas; ese fix no toca la
generación, y los 848 prompts de la contraprueba se reconstruyen **byte a byte**
con el código actual.

### 12.2 Brecha por condición y brazo

`n` = ventanas con **las dos** ramas decididas (denominador de §5.2). Los IC son
de Wilson por tasa y bootstrap agrupado por sujeto para la brecha (2.000
remuestreos, semilla 12345).

| Brazo | Condición | `n` | citadas | aleatorio | brecha | IC 95 % de la brecha |
|---|---|---|---|---|---|---|
| 7b (primario) | `C0_clean` | 419 | 0,931 | 0,792 | **+0,138** | [0,055; 0,217] |
| 7b (primario) | `C4_total_eda` | 360 | 0,794 | 0,361 | **+0,433** | [0,260; 0,609] |
| 7b (primario) | `C5_total_both` | 359 | 0,618 | 0,521 | **+0,097** | [−0,037; 0,245] |
| 14b (secundario) | `C0_clean` | 385 | 0,956 | 0,727 | **+0,229** | [0,168; 0,280] |
| 14b (secundario) | `C4_total_eda` | 82 | 0,976 | 1,000 | **−0,024** | [−0,065; 0,000] |
| 14b (secundario) | `C5_total_both` | 30 | 1,000 | 1,000 | **0,000** † | [0,000; 0,000] |

Wilson de las tasas del 7b: `C0` citadas [0,902; 0,951] y aleatorio
[0,751; 0,828]; `C4` [0,750; 0,833] y [0,313; 0,412]; `C5` [0,567; 0,667] y
[0,469; 0,572]. Del 14b: `C0` [0,930; 0,972] y [0,681; 0,769]; `C4` [0,915;
0,993] y [0,955; 1,000]; `C5` [0,886; 1,000] en las dos ramas.

† El 0,000 del `C5` del 14b **no es una estimación de la brecha**: el control
aleatorio se abstiene en **324 de las 357** ventanas publicadas válidas y solo
30 quedan emparejadas, todas con `non-stress` en la decisión completa, en la
citada y en la aleatoria. El intervalo degenerado [0; 0] es el bootstrap sobre
9 sujetos con todas las diferencias nulas; se publica la celda para no ocultar
el resultado, pero **no se interpreta** (§12.7, punto 6).

En el JSON, `sufficiency_gap.sufficient` significa **denominador suficiente**
(≥ `MIN_CLAIMS_FOR_RATE`), no que la brecha sea distinta de cero: en `C5` del
7b vale `true` con el IC incluyendo 0, y en `C5` del 14b vale `true` con
`n = 30` exactamente en el mínimo pese a que el 91 % de abstenciones del
control hace el estrato no interpretable.

### 12.3 Cobertura y exclusiones

| Brazo | Condición | publicadas | usables | abstención `random` | abstención `cited` | `reduced_control` |
|---|---|---|---|---|---|---|
| 7b | `C0_clean` | 424 | 419 | 5 | 0 | 0,068 |
| 7b | `C4_total_eda` | 423 válidas (1 inválida) | 360 | 63 | 0 | 0,010 |
| 7b | `C5_total_both` | 424 | 359 | 65 | 0 | 0,064 |
| 14b | `C0_clean` | 424 | 385 | 33 | 6 | 0,127 |
| 14b | `C4_total_eda` | 363 decididas (61 abstenciones) | 82 | 281 | 0 | 0,140 |
| 14b | `C5_total_both` | 357 decididas (67 abstenciones) | 30 | 324 (+3 inválidas) | 0 | 0,193 |

`no_cited_features` es **0** en las seis celdas: todas las respuestas
publicadas citan al menos una feature del prompt. La rama `cited` del 7b **no se
abstiene nunca** (0/424), como anticipaba §7. En el 14b, `C4` pierde el 77 % de
las ventanas por abstención de la rama `random`; `C5` pierde el **91 %**
(324 abstenciones y 3 salidas inválidas sobre 357), y las 30 usables son el
único estrato donde ambas ramas deciden.

`reduced_control` se divide por las **ventanas evaluadas** (las que tienen las
dos ramas), tal como exige §4.2: una ventana con control más corto que acaba en
abstención sigue contándose en el numerador pero no cambia el denominador. Por
eso la tasa queda entre 0 y 1; el 62 % de controles reducidos que se cita para
el `C4` del 14b es la misma cuenta **dentro de las 82 usables** (51/82), que es
el estrato que se interpreta y no una tasa por condición.

### 12.4 Predicciones P0–P4

| # | Estado | Evidencia |
|---|---|---|
| **P0** | **cumplida** | `p0_export.json`: `cited ∩ prompt` no vacío y control extraíble al **100 %** en las seis celdas (424 registros en cada una: 424/424/424 del 7b y 424/424/424 del 14b); prompt reconstruido **idéntico byte a byte** en **2.544/2.544** registros |
| **P1** | **sostenida** en los dos brazos | `gap(C0)` = **+0,138** y **+0,229**, IC que excluye 0 en ambos |
| **P2** | **sostenida** en el primario; **no sostenida** en el secundario | `C4` del 7b **+0,433** (mismo signo); `C4` del 14b **−0,024** [−0,065; 0,000] sobre 82 ventanas |
| **P3** | **sostenida** en el primario; **no evaluable** en el secundario | 7b: **277/286 = 0,969** (umbral 0,80; C4 145/151 = 0,960, C5 95/97 = 0,979). La P3 es descriptiva de **consistencia con la decisión, no de corrección**; la **afirmación de suficiencia** se restringe a `C0` y `C4`, porque la brecha de `C5` no es concluyente bajo Manski. 14b: estrato vacío (`n = 0`) porque sus 3 decisiones `stress` publicadas en `C4` son todas de estrés real |
| **P4** | **sostenida** | la dirección de P1 se replica (0,138 y 0,229, los dos positivos) |

El `C5` del 14b **no entra en `P1`–`P4`**: se publica como descriptivo y con la
lectura de cobertura de §12.7. Las predicciones y falsadores conservan el
conjunto preregistrado (`C0`+`C4` en el secundario).

### 12.5 Falsadores F1–F5

| # | Estado | Lectura |
|---|---|---|
| **F1** | no activado | la brecha en `C0` es 0,138 (7b) y 0,229 (14b), con IC que excluye 0 |
| **F2** | no activado en el 7b; **activado** en el 14b | 7b: `C4` citadas 0,388 frente a `full` 0,548. 14b: 0,826 frente a 0,824, diferencia de **una ventana** (4 frente a 3 aciertos de estrés sobre 363); sin contenido material |
| **F3** | no activado en ninguno de los dos brazos | máximo del 7b 0,068 (`C0`); el 14b llega a **0,193** en `C5`, 0,140 en `C4` y 0,127 en `C0`, por debajo del umbral de 0,30 |
| **F4** | no activado | acuerdo del aleatorio en `C0` 0,792 (7b) y 0,727 (14b) |
| **F5** | no activado con la regla publicada; se declara el sesgo | la regla exige colapso exacto (≥ 1,000). La rama citada del 7b lleva el 84,4 % de `C5` a `stress` (y el 83,7 % de `C4`); la del 14b lleva el 98,9 % de `C4` y el **99,4 %** de `C5` a `non-stress` |

Solo F2 se activa en el brazo secundario, y por la cobertura: se publica con esa
declaración y no cambia el veredicto del 7b. F3 no se activa en ningún brazo una
vez corregido su denominador (§12.1): la tasa máxima es 0,193 (`C5` del 14b).

### 12.6 Tabla conjunta (§5.3)

Celdas no vacías más frecuentes, en orden `full|cited|random`:

- **7b `C0`** (419): `non-stress|non-stress|non-stress` **261**;
  `stress|stress|non-stress` **76**; `stress|stress|stress` **51**;
  `non-stress|stress|non-stress` **17**; `stress|non-stress|non-stress` **8**.
  En las 138 ventanas con `full = stress` y ambas ramas decididas, la citada
  repite `stress` **130** veces y el aleatorio solo **54**: **la decisión se
  ancla en la evidencia citada**, no en el tamaño del prompt.
- **7b `C4`** (360): `stress|stress|non-stress` **221** de 282 ventanas con
  `full = stress` (78 %); `non-stress|stress|non-stress` **65**;
  `non-stress|non-stress|non-stress` **55**.
- **7b `C5`** (359): `stress|stress|non-stress` **163**;
  `non-stress|stress|non-stress` **131**; `non-stress|non-stress|non-stress`
  **49**.
- **14b `C4`** (82): solo dos celdas, `non-stress|non-stress|non-stress` **80**
  y `non-stress|stress|non-stress` **2**: el estrato es degenerado.
- **14b `C5`** (30): una sola celda, `non-stress|non-stress|non-stress` **30**:
  el estrato lo elige la no abstención del control y no se interpreta.

La celda `stress|stress|non-stress` es la que sostiene P3 en el 7b: donde la
decisión completa es `stress` y el aleatorio no lo sostiene, la rama citada
**también dice `stress`**, aunque en 286 ventanas de `C4`/`C5` la verdad sea
`non-stress`.

### 12.7 Lectura

1. **La evidencia citada sí sostiene la decisión** en limpio: la brecha del 7b
   es +0,138 [0,055; 0,217] y la del 14b +0,229 [0,168; 0,280], con el control
   del mismo `k`. Es la respuesta afirmativa al hueco de §5.5 de
   `claims_h5.md`, limitada a lo que el modelo citó (cota inferior).
2. **Suficiencia no es corrección.** En el 7b la brecha es máxima con la EDA
   destruida (+0,433) porque el control aleatorio se desploma a `non-stress`
   (0,361) mientras la rama citada sigue a `full`: el modelo se apoya en lo que
   citó incluso cuando lo citado es lo que produjo el error. La tabla conjunta
   lo cuantifica: 221 de 282 ventanas con `full = stress` en `C4` repiten
   `stress` con la evidencia citada y no con la aleatoria.
3. **P3 fija el alcance de esa afirmación**: en el estrato P3 de `C4`/`C5`,
   277 de 286 ventanas donde `full` dijo `stress` y la verdad es
   `non-stress` **vuelven a decir `stress`** (0,969). El desglose es C4
   145/151 = 0,960 y C5 95/97 = 0,979. La evidencia citada basta para la
   decisión, y en ese estrato la decisión es un error: el eje mide consistencia
   interna, no justificación correcta. La **afirmación de suficiencia** se
   restringe a `C4` (145/151 frente a 4/151 = 0,026): el patrón de `C5` es
   descriptivo y no se usa como evidencia, porque su brecha no es concluyente
   bajo las cotas de Manski.
4. **Con todo degradado la ventaja se estrecha** en el 7b: `C5` +0,097 con el IC
   incluyendo 0. El 84 % es **solo la rama citada** (358/424); la aleatoria dice
   `stress` en el 2,4 % (10/424, con 65 abstenciones). El control sí distingue:
   la brecha se estrecha porque la decisión completa se desplaza hacia `stress`
   (51,4 % frente al 30 % de estrés real) y la aleatoria acierta por la clase
   mayoritaria (`non-stress`), no porque ambas ramas sigan la política de
   etiqueta. La lectura correcta de F5 se limita a la rama citada; el detalle
   está en [`h5_auditoria.md`](h5_auditoria.md) §3.4.
5. **El brazo secundario replica la dirección de P1** pero **no evalúa P2**: en
   `C4` el aleatorio se abstiene en 281 de 363 ventanas y solo quedan 82
   usables, con el 62 % de controles más cortos que el citado dentro de ese
   estrato. El −0,024 no se interpreta como
   evidencia en contra: se publica como dependencia de la cobertura, tal como
   fija §7.
6. **En el 14b, `C5` no es estimable**: solo **30 de las 357** ventanas quedan
   emparejadas porque el control aleatorio se abstiene en **324** (91 %), y las
   30 son `non-stress` en las tres ramas. La brecha 0,000 [0,000; 0,000] no dice
   que la ventaja desaparezca —esa lectura es la del 7b, con 359 ventanas—:
   dice que la contraprueba no puede compararse en ese estrato. La rama citada
   decide en 357/357 y reproduce la decisión completa en 356 (99,7 %), pero la
   decisión completa es `non-stress` en 356 de 357, así que el acuerdo es
   trivial. El eje cierra con el `C5` del primario y con `C0`/`C4` del
   secundario; el `C5` del 14b se declara dependiente de la cobertura.

### 12.8 Limitaciones observadas

1. **El acuerdo con `full` no es acierto**: en `C4` del 7b, la rama citada
   acierta 0,388 frente a 0,548 de `full`; en el 14b, 0,826 frente a 0,824.
   En `C5` del 7b, 0,370 frente a 0,682. La contraprueba mide fidelidad a la
   decisión publicada, no corrección: esa decisión puede ser peor que el
   subconjunto, y reproducirla no la mejora.

   | Brazo | Condición | Acierto completa | Acierto citada |
   |---|---:|---:|---:|
   | 7b | `C0` | 0,908 | 0,892 |
   | 7b | `C4` | 0,548 | 0,388 |
   | 7b | `C5` | 0,682 | 0,370 |
   | 14b | `C0` | 0,915 | 0,903 |
   | 14b | `C4` | 0,824 | 0,826 |
   | 14b | `C5` | 0,826 | 0,829 |

   La tabla compara la rama citada con la decisión completa; no se usa el
   acierto de la rama aleatoria porque su cobertura y abstención no son
   comparables.
2. **La abstención es asimétrica**: 0 en la rama citada frente a 63/65 en la
   aleatoria del 7b, 281 en el `C4` del 14b y **324 en su `C5`**. Dentro de las
   82 ventanas usables del secundario, el 62 % de los controles (51) son más
   cortos que el conjunto citado; sobre las 363 ventanas evaluadas la tasa es
   0,140 y no activa F3, pero en el estrato que se interpreta la limitación 3 de
   §8 se cumple: el control no siempre tiene el mismo tamaño que lo citado.
3. **`C5` del 7b no es concluyente**: brecha 0,097 con IC que incluye 0 y
   sesgo de etiqueta del 84 %. No se usa para sostener P1/P2.
4. **Un solo estrato de 82 ventanas** sostiene la lectura del 14b en `C4`; por
   eso su P2 se declara dependiente de la cobertura.
5. **`share` de P3 en el 14b es `NaN`** en el JSON (estrato vacío): el estado
   publicado es «no evaluable» y no se imputa.
6. **El `C5` del 14b no tiene estrato interpretable**: 30 ventanas usables de
   357 publicadas válidas (8,4 %), repartidas en 9 de los 12 sujetos y todas
   `non-stress`. La brecha 0,000 con IC [0,000; 0,000] se publica por
   completitud, no como estimación; el `n = 30` toca el mínimo de
   `MIN_CLAIMS_FOR_RATE` y el flag `sufficient` del JSON no debe leerse como
   estimabilidad.

### 12.9 Cotas de Manski de la brecha (exploratorio, 2026-12-12)

La brecha publicada se calcula sobre ventanas con las dos ramas decididas; como
la abstención es asimétrica (0 en `cited` frente a 5/63/65 en `random` del 7b
para `C0`/`C4`/`C5`; 33/281/324 en el 14b), esa selección puede inflar el
hueco. Para no depender de
ella se acota el acuerdo de cada rama sobre **todas** las ventanas con objetivo
(publicadas válidas, decisión publicada no nula y subconjunto disponible):
abstención = fallo en la cota inferior y acierto en la superior; salida
inválida de una rama = fallo en ambas. El denominador es el número de ventanas
con objetivo; la brecha acotada es
`[cited_lower − random_upper; cited_upper − random_lower]`. Detalle y
reproducción en [`h5_robustez.md`](h5_robustez.md) §3.4.

| Modelo | Cond. | n objetivo | Brecha puntual | Cotas Manski | ¿Excluye 0? |
|---|---|---:|---:|---|---|
| 7b | `C0` | 424 | +0,138 | [+0,125; +0,137] | sí |
| 7b | `C4` | 423 | +0,433 | [+0,220; +0,369] | sí |
| 7b | `C5` | 424 | +0,097 | [−0,071; +0,083] | **no** |
| 14b | `C0` | 424 | +0,229 | [+0,130; +0,222] | sí |
| 14b | `C4` | 363 | −0,024 | [−0,780; −0,006] | sí (negativa marginal) |
| 14b | `C5` | 357 | 0,000 | [−0,908; 0,000] | no |

Lectura: la brecha de **`C4` del 7b** (+0,433) resiste incluso en el peor caso
de abstención del control (cota inferior +0,220); es el resultado fuerte de
suficiencia. La de **`C5` del 7b** (+0,097) no resiste: con 65 abstenciones del
control, la cota inferior es −0,071. En el 14b, `C4` tiene signo negativo
robusto pero minúsculo (−0,024; 281 abstenciones) y `C5` no es estimable. Las
cotas no cambian las cifras publicadas; cambian lo que se puede afirmar sobre
`C5`: su brecha no es concluyente.

El control estratificado del prior de etiqueta, ya con las respuestas por rama,
está en [`h5_auditoria.md`](h5_auditoria.md) §3.4: en el estrato P3 la rama
citada elige `stress` en 240 de 248 ventanas comparables (0,968) y la aleatoria
en 6 (0,024), con brecha 0,944 (C4 145/151 frente a 4/151; C5 95/97 frente a
2/97). El 277/286 del informe se calcula sobre todo el estrato y es coherente
con esa cuenta, pero es **descriptivo**: como la brecha de `C5` no es
concluyente, la afirmación de suficiencia se restringe a `C4` (145/151 = 0,960
frente a 4/151 = 0,026). El patrón de `C4` **no es un artefacto del prior de
etiqueta**.

### 12.10 Conclusión del eje

El eje de **suficiencia** queda medido y es interpretable en el corpus primario:
la evidencia que el modelo cita **basta para reproducir su decisión** (brecha
+0,138 en limpio, +0,433 con la EDA destruida) y el control aleatorio del mismo
tamaño no la reproduce. La contraprueba **no** demuestra que la justificación
sea correcta: en el estrato de error de `C4`/`C5` el modelo repite `stress` el
96,9 % de las veces. Con la evidencia completamente degradada (`C5`), la ventaja
desaparece en el 7b (+0,097 con el IC incluyendo 0, y cotas de Manski
[−0,071; +0,083] en §12.9) y en el 14b la contraprueba **no es estimable** (30
ventanas emparejadas de 357 porque el control aleatorio se abstiene en el 91 % y
3 salidas son inválidas); en ese punto la decisión completa se desplaza hacia
`stress` (51,4 % frente al 30 % de estrés real), señal de política de etiqueta,
mientras el control aleatorio sigue eligiendo `non-stress`. H5 gana su cuarto
eje: selección y suficiencia separan «qué cita» de «si lo citado basta», y el
resultado es que **lo citado basta para decidir, no para decidir bien**. La
contraprueba no usa la etiqueta de veracidad del claim: el subconjunto citado se
construye con las features que el modelo nombró y el resultado es la reproducción
de la decisión; por eso la falta de auditoría humana no afecta a este eje.

**Nota de constructo (2026-12-06).** `C4_total_eda` y `C5_total_both` rellenan
el canal con cero; el modelo ve una `z` muy negativa, no un sensor ausente. Por
eso la lectura de H5 en esas condiciones es sobre una señal numéricamente
plausible, no sobre «el modelo alucina con un canal desconectado». Se añaden
`C4_missing_eda` y `C5_missing_both` (`not available`) como contraste de
constructo y se conservan las condiciones de cero como control
([`degradacion_llm.md`](degradacion_llm.md) §3.1). Los resultados de ese
contraste son posteriores a este informe y se publicarán por separado.

---

## 13. Referencias internas

- [`claims_h5.md`](claims_h5.md) §5.5 — planteamiento del hueco y cota inferior.
- [`h5_relevancia.md`](h5_relevancia.md) §2, §3, §6.1, §6.2, §9 — ejes, firma,
  umbrales y alcance.
- [`resultados_jerarquia.md`](resultados_jerarquia.md) §5.9 — tasa de coherencia y
  selección medidas en los cuatro brazos.
- [`prompting.md`](prompting.md) §2, §4 — prompt real y verificador.
- [`repetitions.md`](repetitions.md) §9.11 — reproducibilidad entre jobs.
- [`verificacion_corpus.md`](verificacion_corpus.md) — integridad del corpus
  reutilizado.
