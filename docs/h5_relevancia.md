# H5 · Coherencia de las afirmaciones: preregistro de la firma por clase

> **Nota de nomenclatura (2026-12-12).** El código conserva `coherence_rate` y
> `supported_rate`; en el paper y en la documentación se presentan como **tasa
> de coherencia** y **tasa de veracidad**. El estado `supported` se presenta como
> **verdadera según la regla**: es la categoría operativa que asigna el validador
> y no implica anotación humana. Es un cambio de etiqueta, no de definición:
> `coherence_rate = a favor / (a favor + en contra)` y
> `supported_rate = verdaderas / afirmaciones`. El archivo conserva el nombre
> histórico `h5_relevancia.md`.

> **Formulación vigente (2026-12-12).** El paper `paper/ACL2027` se alinea con
> este preregistro: H5 es la hipótesis de **coherencia entre las afirmaciones con
> firma y la decisión**, dependiente del modelo y de la representación, e
> **independiente de la veracidad**. La tasa de veracidad y la tasa de
> afirmaciones en contra son controles separados y rule-based, no condiciones de
> la hipótesis. La métrica y sus umbrales no cambian.

> **Familia confirmatoria de RQ2 (decisión de diseño, 2026-12-25).** El
> veredicto de RQ2 se decide con los dos contrastes modelo × condición en
> coherencia (`14b−7b` por sujeto en `C0→C5`, uno por representación; Holm sobre
> dos). La interacción representación × condición y la tasa de contrarias quedan
> como evidencia descriptiva; detalle en [`h5_robustez.md`](h5_robustez.md).

**Fecha de fijación:** 2026-11-21 (antes de medir la tasa de coherencia sobre ningún corpus).
**Estado:** especificación **cerrada**; **implementada** el 2026-11-21
(`sources/phase3/signatures.py`, `claim_coherence` en `claims.py`; ver §10).
Eje de **selección** implementado como exploratorio (§10.1, §12); eje de
**suficiencia** preregistrado en [`h5_suficiencia.md`](h5_suficiencia.md).
**Complementa a:** [`claims_h5.md`](claims_h5.md) §5, donde se registró el hueco.

---

## 1. Qué se fija aquí y por qué ahora

`claims_h5.md` §5 dejó documentado que el verificador comprueba **veracidad**
(el claim coincide con el valor mostrado), pero no **coherencia** (¿la evidencia
citada favorece la clase que el modelo acaba prediciendo?). Con el eje actual,
un claim verdadero *y contrario a la propia conclusión* cuenta como `supported`.

Este documento fija, **antes de medir**, cuatro cosas que no se pueden elegir
después sin convertirlo en análisis post hoc:

1. la **tabla de firma por clase** (dirección esperada de cada feature bajo
   `stress`), que es la única fuente de la noción de «a favor» / «en contra»;
2. qué features **entran** en el cálculo y cuáles quedan fuera, y por qué;
3. las **métricas** exactas y su agregación;
4. las **predicciones** y los **falsadores**, para que el resultado pueda
   contradecir la hipótesis en lugar de confirmarla por construcción.

### 1.1. Declaración de información previa

La tabla se fija por **mecanismo fisiológico y literatura**, no por el
rendimiento de las features en estos datos. Se declara, por transparencia, que
la dirección de tres features ya era conocida de un análisis anterior
(2026-11-07, AUROC `stress`-vs-`baseline` > 0,5 con `stress` como clase
positiva, lo que ya implica valores mayores en estrés):

| Feature | Dirección ya conocida | Cómo se trata |
|---|---|---|
| `ecg_hr_bpm` | mayor en estrés | se declara; coincide con la literatura |
| `eda_phasic_std_us` | mayor en estrés | se declara; coincide con la literatura |
| `eda_scr_rate_per_min` | mayor en estrés | se declara; coincide con la literatura (*) |

(*) La dirección de SCR ya se había discutido en la sesión del 2026-11-07 con
motivo de la recalibración del umbral (0,01 → 0,05 µS), que produjo el conteo
**invertido** (baseline 52 > stress 36). Es decir, también se sabía que el
sentido correcto era *subida* en estrés.

Las otras **9** features del conjunto primario (§3) no tenían dirección
declarada en ningún documento; su signo se fija aquí por primera vez. Las **11**
restantes quedan fuera del conjunto primario (§3.3 y §3.4), así que su dirección
no interviene en el resultado principal.

Para no depender de esa memoria, la §6 incluye la predicción **P0**, que
comprueba sobre los datos si la tabla se sostiene. **P0 no puede modificar la
tabla**: si falla, se reporta como predicción fallida.

---

## 2. Cuatro ejes que no son el mismo

| Eje | Pregunta | Estado |
|---|---|---|
| Veracidad | ¿el claim coincide con el valor mostrado? | implementado (`supported` / `contradicted`) |
| **Coherencia** | ¿la dirección del claim favorece la clase predicha? | **este documento** |
| Suficiencia | ¿bastan esos claims para sostener la decisión? | **ejecutado** ([`h5_suficiencia.md`](h5_suficiencia.md) §12) |
| Selección | ¿cita lo que apoya y omite lo que contradice? | implementado como eje aparte y **exploratorio** (§10.1, §12) |

La tasa de coherencia es **independiente de la veracidad**: se evalúa la dirección
declarada contra la dirección esperada bajo la clase predicha, sin mirar el
valor. Es, por tanto, una medida de coherencia **relativa a la firma**: no mide relevancia
fisiológica o clínica en abstracto. Es también una relación **normativa**, no
una secuencia temporal: el esquema de salida emite la decisión antes que los
claims y el análisis no interpreta ese orden como causal. Por eso un claim puede
ser:

- `supported` + coherente → el caso ideal;
- `supported` + contrario → **el hallazgo de H5** (narra bien, concluye mal);
- `contradicted` + coherente → se equivocó al leer pero concluyó por la vía
  esperada (menos grave, y distinguible);
- `contradicted` + contrario → doble fallo.

El instrumento principal es por tanto la **tabla conjunta 3 × 3**
(veracidad × tasa de coherencia), no un único número.

---

## 3. Tabla de firma

### 3.1. Notación

`s(m) ∈ {+1, −1, 0}`: dirección esperada de la métrica `m` bajo `stress`,
relativa a la referencia intra-sujeto de la propia ventana.

`d(c) ∈ {+1, −1, 0}`: dirección declarada en el claim (`increase` = +1,
`decrease` = −1, `stable` = 0).

**Alineamiento:** `a = s(m) · d(c)`.

### 3.2. Features con firma

Dirección esperada **bajo `stress`** frente a la referencia del sujeto. En la
vista primaria (`numeric_llm` / `text_llm` con z intra-sujeto) la referencia son
las ventanas limpias `C0` del sujeto, así que «↑» significa «por encima de su
propia línea base».

| # | Feature | Modalidad | Firma | Nivel | ¿Primaria? | Justificación |
|---:|---|---|:---:|---|:---:|---|
| 1 | `eda_mean_us` | EDA | ↑ | fuerte | **sí** | nivel tónico de conductancia sube con activación simpática (Boucsein, 2012; Dawson et al., 2007) |
| 2 | `eda_tonic_mean_us` | EDA | ↑ | fuerte | **sí** | mismo mecanismo que (1); es su componente tónico |
| 3 | `eda_phasic_std_us` | EDA | ↑ | fuerte | **sí** | más actividad fásica / respuestas no específicas |
| 4 | `eda_scr_count` | EDA | ↑ | fuerte | **sí** | conteo en ventana **fija** de 60 s: no confundido con la duración |
| 5 | `eda_scr_rate_per_min` | EDA | ↑ | fuerte | **sí** | normalizado por duración; redundante con (4) |
| 6 | `eda_std_us` | EDA | ↑ | moderado | **sí** | variabilidad de la señal; sube con la actividad fásica |
| 7 | `eda_scr_amplitude_mean_us` | EDA | ↑ | moderado | **sí** | amplitud de respuesta tiende a crecer con la activación |
| 8 | `eda_scr_amplitude_max_us` | EDA | ↑ | moderado | **sí** | igual que (7), más sensible a un único evento |
| 9 | `ecg_hr_bpm` | ECG | ↑ | fuerte | **sí** | taquicardia de estrés agudo |
| 10 | `ecg_sdnn_ms` | ECG | ↓ | fuerte | **sí** | retirada vagal; SDNN global baja (Task Force, 1996; Kim et al., 2018) |
| 11 | `ecg_rmssd_ms` | ECG | ↓ | fuerte | **sí** | componente vagal; RMSSD baja |
| 12 | `resp_rate_bpm` | Resp | ↑ | moderado | **sí** | aumento de frecuencia respiratoria bajo demanda/estrés (Grossman, 1983) |

**Conjunto primario = 12 features.** Se reporta además una versión reducida de
**5** (una por mecanismo: `eda_mean_us`, `eda_phasic_std_us`, `ecg_hr_bpm`,
`ecg_rmssd_ms`, `resp_rate_bpm`) porque EDA aporta 8 de 12 y el conteo por claim
sobrepondera esa modalidad (§8).

### 3.3. Features sin firma (10)

No se les asigna dirección; sus claims quedan como `no_signature`, **fuera del
numerador y del denominador** y contados aparte.

| Feature | Motivo |
|---|---|
| `eda_slope_us_per_s` | deriva/adaptación dentro de 60 s; el signo no es identificable sin modelo de recuperación |
| `ecg_rr_mean_ms` | inversa aritmética de (9); incluirla **duplicaría** el peso de HR (se reporta aparte) |
| `ecg_n_beats` | conteo = HR × duración y nº de detecciones; no es un estado fisiológico |
| `resp_amplitude_pct` | profundidad: sube con el habla, baja con respiración superficial; ambiguo |
| `resp_std_pct` | variabilidad de amplitud; dirección no fijada por la literatura disponible |
| `resp_n_cycles` | conteo = frecuencia × duración; redundante con (12) |
| `temp_mean_degc` | ↓ por vasoconstricción periférica, pero **confundida con el orden del protocolo** (r = 0,80 de media por sujeto; `scripts/analyze_confounders.py`) y **fuera del conjunto primario** |
| `temp_std_degc` | idem; sin mecanismo direccional claro |
| `temp_slope_degc_per_s` | idem |
| `temp_range_degc` | idem |

### 3.4. Conjuntos de sensibilidad y composición

| Feature | Firma | Nivel | Por qué no en la primaria |
|---|:---:|---|---|
| `resp_interval_cv` | ↑ | débil | irregularidad respiratoria; evidencia menos firme y podría reflejar el habla |

Se calcula todo con y sin ella. Si el resultado cambia de dirección, se declara
que depende de una feature de nivel débil.

El 2026-12-08 se añadió una segunda sensibilidad, **post hoc** y fuera del
preregistro: `no_resp` = conjunto primario **sin `resp_rate_bpm`**, la única
feature cuyo signo falla P0 (§12). No sustituye a ningún conjunto; sirve para
comprobar si la lectura de la tasa de coherencia depende de la firma respiratoria, que es
la más dependiente de la tarea. Se etiqueta como exploratoria en el informe y en
la documentación.

El 2026-12-12 se añadieron dos sensibilidades de **composición**, también post
hoc y sin llamadas nuevas: `no_eda` (4 features: ECG y respiración, sin ninguna
electrodérmica) y `ecg_only` (3: HR, SDNN y RMSSD). A diferencia de `compact`,
`no_eda` quita **toda** la EDA, que es la modalidad que destruyen `C4`/`C5` y
aporta 8 de las 12 firmas. No son conjuntos alternativos: son diagnósticos de si
la trayectoria depende de esa modalidad. El detalle, las tablas por modalidad y
el nulo de composición están en
[`h5_signature_sensitivity.md`](h5_signature_sensitivity.md).

### 3.5. Advertencia sobre `temp_*`

Aunque en la sensibilidad de temperatura (`--temperature include`) la modalidad
entra en la evidencia, **no** entra en la tasa de coherencia: la firma no está fijada y
el confusor de orden impediría interpretarla. Se mantiene la misma tabla en los
dos brazos para que sean comparables.

---

## 4. Regla de coherencia

Para cada claim con firma, en una respuesta con decisión `D`:

| `D` | coherente | contrario | neutro |
|---|---|---|---|
| `stress` | `a > 0` | `a < 0` | `a = 0` |
| `non-stress` | `a < 0` | `a > 0` | `a = 0` |

- `stable` produce siempre `a = 0` → **neutro**, no contrario. No se penaliza
  hedgear la dirección: se mide aparte.
- `D = abstain` no se evalúa; las abstenciones se cuentan aparte.
- Métrica sin firma o no listada → `no_signature` (fuera de los denominadores).
- No se usa la magnitud en la tasa de coherencia (solo la dirección).

### 4.1. La asimetría de `non-stress`, declarada

La regla espejo supone que en `non-stress` **está ausente la excursión típica de
estrés**, no que exista una excursión opuesta de igual tamaño. Es defendible
para `baseline`, pero **más débil para `amusement`**, que puede elevar la
activación. Consecuencias, fijadas ahora:

1. la tasa de coherencia de las decisiones `non-stress` se reporta **por separado** y no
   se agrega con la de `stress` sin declararlo;
2. se desglosa además por **clase real** (`baseline` vs `amusement`), como
   descriptivo;
3. si el desglose muestra que la diferencia entre clases reales explica el
   resultado, se reporta ese hecho y no se atribuye al modelo.

### 4.2. Mínimo para publicar una tasa

Si el denominador (coherentes + contrarios) de una celda es **< 30 claims**, la
celda se marca `insufficient` y no se publica como tasa. Motivo: el corpus tiene
celdas con pocas decisiones `stress` (en el primario `schmidt` solo **127** de
las 424 ventanas son de estrés).

---

## 5. Métricas

### 5.1. Por claim

`coherence ∈ {coherent, contrary, neutral, no_signature}` + `a`.

### 5.2. Por respuesta (solo si decidió)

| Campo | Definición |
|---|---|
| `n_confirming` | claims coherentes con `D` |
| `n_against` | claims contrarios a `D` |
| `n_against_supported` | contrarios **y** `supported` (el caso de §5.4) |
| `has_confirmation` | `n_confirming ≥ 1` |
| `evidence_conflict` | `n_against > n_confirming` |

### 5.3. Por (condición × modelo × representación)

| Métrica | Fórmula |
|---|---|
| `coherence_rate` | Σcoherentes / (Σcoherentes + Σcontrarios) |
| `against_supported_share` | Σ(contrarios ∧ `supported`) / Σ(`supported`) |
| `zero_confirmation_share` | decisiones `stress` con `n_confirming = 0` / decisiones `stress` |
| tabla conjunta | 3 estados de veracidad × 3 tasas de coherencia, con recuentos |
| IC 95 % | bootstrap **agrupado por sujeto**, 2.000 remuestreos |

Se publica **junto a** la tasa de veracidad ya existente, en la misma tabla, para
que las dos dimensiones se lean a la vez.

#### 5.3.1. Tasa de coherencia condicionada al acierto (exploratorio, 2026-12-08)

El bloque `by_correctness` separa las respuestas cuya decisión coincide con la
etiqueta (`correct`) de las que no (`incorrect`). Para cada grupo repite
`_coherence_aggregate` (global y por lado) y las métricas por respuesta
(`evidence_conflict_rate`, `zero_confirmation_share`, `contrary_supported_rate`).
La corrección se calcula antes de agregar: `abstain` y las ventanas sin etiqueta
quedan fuera. El bootstrap de la diferencia `incorrecto − correcto` se hace
**por sujeto** (`by_correctness_bootstrap`), igual que el resto del eje.

Es **exploratorio**: no estaba en el preregistro de 2026-11-21 y se añadió para
responder a una lectura externa del agregado (creer que la tasa de coherencia de `C0` ya
muestra una disociación general). No sustituye a P1 ni a F2.

### 5.4. Regla de lectura

- `coherence_rate` mide **consistencia interna del relato**: un modelo puede ser
  coherente y estar equivocado. No es una medida de corrección y **no usa la
  etiqueta de verdad**: se calcula sobre todas las afirmaciones con firma que
  toman partido.
- `against_supported_share` es la forma operativa de «cita evidencia verdadera
  según la regla contra su propia conclusión».
- Ninguna de las dos sustituye a accuracy/balanced/cobertura.

---

## 6. Predicciones y falsadores

### 6.1. Predicciones

| # | Predicción | Umbral |
|---|---|---|
| **P0** | La mediana de `z` por clase real en `C0` sigue la tabla §3.2 | ≥ **10 de 12** features con el signo esperado al comparar `stress` frente a `non-stress` (↑ en las diez de firma positiva; ↓ en `ecg_sdnn_ms` y `ecg_rmssd_ms`) |
| **P1** | Con señal intacta, el modelo cita sobre todo evidencia consistente | `coherence_rate(stress)` en `C0` ≥ **0,80** |
| **P2** | Al destruir EDA, cita evidencia verdadera según la regla contra su conclusión | `against_supported_share(stress)` en `C4` ≥ **0,40** |
| **P3** | El patrón mecanístico se replica; no es la cláusula de dependencia de H5 | P1 y P2 se cumplen en **los dos modelos y las dos representaciones** (misma dirección) |
| **P4** | La tasa de coherencia cae **menos** que la corrección | caída C0→C5 de `coherence_rate` < caída de `balanced accuracy` |

**P0 se calcula sin LLM** (medianas de `z` sobre el corpus limpio) y **no puede
cambiar la tabla**: sirve para saber si la firma describe estos datos.

**P0 y P1 no son predicciones sobre el efecto de la degradación.** P0 valida la
firma (no es un gate de H5); P1 es un gate de interpretabilidad y, si falla, H5
no se refuta (F2).
El criterio de H5 es la alteración + dependencia de `ΔR`; P2 es una comprobación
mecanística auxiliar y P3 una replicación del mecanismo, no la cláusula de
dependencia.

**P4** es la forma medible de «claims localmente verdaderos según la regla,
inferencia global falsa»: si el relato se mantiene mientras el acierto se hunde, el fallo es de
inferencia; si caen juntos, hay además fallo de lectura.

La **familia confirmatoria de H5/RQ2** no son P0–P4: son los dos contrastes
modelo × condición en coherencia (`14b−7b` por sujeto en `C0→C5`, uno por
representación; `p_Holm = 0,007` numérico y `0,002` textual). P0–P4 son gates,
predicciones auxiliares o replicación y no se corrigen como pruebas
independientes. La interacción representación × condición (2 modelos × 2
métricas), las celdas por condición y la tasa de contrarias se reportan como
evidencia descriptiva. H5′ y la auditoría AUROC quedan fuera del veredicto (ver
[`h1_inferencia.md`](h1_inferencia.md)).

#### Origen de los umbrales (declarado)

| Umbral | Origen | Por qué no es circular |
|---|---|---|
| P0 ≥ 10/12 | convención: tolera 2 discrepancias por ruido de medición en ventanas de 60 s | no se fija mirando los datos |
| P1 ≥ 0,80 | «mayoría amplia de evidencia consistente»; no sale de ningún dato | umbral de juicio, fijado a priori |
| P2 ≥ 0,40 | **derivado** del 0,681 exploratorio de `claims_h5.md` §5.4 (corpus de 4 clases), **rebajado** a la mitad | se declara como derivado: si se hubiera fijado en 0,68 sería un objetivo calcado de la observación previa. Al 0,40 el test sigue siendo informativo y no se aprueba por construcción |
| P4 (comparación de caídas) | no tiene umbral: es una desigualdad entre dos cantidades medidas en el mismo corpus | — |

### 6.2. Falsadores

| # | Si ocurre | Qué se concluye |
|---|---|---|
| **F1** | `supported` y tasa de coherencia caen **juntas** | la lectura «lee bien y concluye mal» **no** se sostiene; hay fallo de lectura y se declara |
| **F2** | `coherence_rate(stress)` en `C0` < 0,80 | **H5 no se refuta**: el modelo cita evidencia contraria **incluso con señal intacta**; H5 se recalifica como fallo de selección permanente y el efecto de la degradación no es identificable |
| **F3** | P3 se cumple en un modelo y no en el otro | el eje es **dependiente del modelo**; se declara como H2a y H6, no como propiedad general |
| **F4** | El modelo que nunca se abstiene (7b) da tasa de coherencia distinta del que se abstiene (14b) | no es un fallo: la tasa de coherencia se define sobre decisiones, y la abstención se reporta. Se interpreta junto a la cobertura |
| **F5** | El resultado desaparece al quitar `resp_interval_cv` o al usar el conjunto de 5 | el efecto depende de features débiles o de la ponderación por modalidad; se declara |

**F2 es un gate de interpretabilidad, no un falsador de H5.** Si P1 falla, H5
no se refuta: se recalifica como fallo de selección permanente y el efecto de la
degradación no es identificable. El falsador de H5 es el criterio de alteración
+ dependencia de `ΔR` de §6.1. Del mismo modo, **P3 es replicación del
mecanismo**, no la cláusula de dependencia: esta se mide con el signo o la
magnitud de `ΔR` entre brazos.

---

## 7. Corpus, agregación y reglas de ejecución

- **Sin llamadas al LLM.** Todo sale de artefactos en disco.
- **Brazos primarios (4):**
  `degradation_binary_schmidt_notemp/{qwen2_5_7b,qwen3_14b}` y
  `degradation_text_binary_schmidt_notemp/{qwen2_5_7b,qwen3_14b}`
  (2.835 registros cada uno; 424 ventanas tras descartar `meditation`).
- **No** se usan `degradation/` ni `degradation_binary/` (corpus histórico de
  4 clases y variante `all` con temperatura): sus cifras ya circulan y están
  marcadas como exploratorias.
- **Unidad de agregación:** respuesta. **Unidad de inferencia:** sujeto
  (bootstrap agrupado, 2.000 remuestreos), porque las ventanas de un sujeto no
  son independientes.
- **Recuperación tolerante:** se aplican los mismos criterios que
  `analyze_degradation.py` (decisión y claims bien formados; `recovered` se
  marca y se cuenta). Las respuestas `invalid_output` no entran en la tasa de
  coherencia y sí en el denominador de inválidas.
- **Cruce entre modelos:** prohibido comparar tasas de coherencia sin reportar
  cobertura y abstención, porque la tasa de coherencia se define solo sobre
  decisiones.

---

## 8. Limitaciones declaradas

1. **Consistencia ≠ corrección.** Un relato coherente puede sostener una
   conclusión falsa; el eje mide lo primero.
2. **Firma poblacional.** No hay firma por sujeto; un sujeto con respuesta
   atípica cuenta como incoherente.
3. **`amusement` en `non-stress`.** Eleva la activación: la tasa de coherencia de
   `non-stress` puede castigar claims fisiológicamente correctos (§4.1).
4. **Sobreponderación de EDA** (8 de 12 features). Mitigada con el conjunto de
   5 (§3.2), diagnosticada con `no_eda`/`ecg_only` (§12.1.1) y con las
   redundancias declaradas (`mean`/`tonic`, `count`/`rate`). La trayectoria del
   7b textual está localizada en la EDA: sin ella, la caída desaparece.
5. **El conjunto de 23 features tiene decisiones contaminadas del split**
   (desviación 8 de [`split_dev_test.md`](split_dev_test.md)). La firma **no**
   depende de esos umbrales, solo de la dirección fisiológica, así que la
   tasa de coherencia es menos sensible a esa contaminación que un umbral aprendido;
   aun así se declara.
6. **No mide suficiencia.** Un claim puede ser coherente y aun así no bastar
   para la decisión. La contraprueba está preregistrada en
   [`h5_suficiencia.md`](h5_suficiencia.md) como contraste **citadas −
   aleatorio emparejado** sobre la misma entrada; retirar las features citadas
   (la formulación anterior) confundía "usar evidencia no citada" con "usar
   todo", y por eso se sustituye.
7. **El esquema no tiene categoría de «claim de ausencia»**, y no se añade
   (sería post hoc y solo para un brazo). Los claims con `not available` cuentan
   como `unsupported`, igual que los de una métrica ausente: el verificador
   distingue la causa (`detail`) pero no el estado.

---

## 9. Lo que NO se hará

- No se ajusta la tabla después de ver los resultados. Si P0 o P1 fallan, se
  publican como **predicciones fallidas**.
- No se añade `"not available"` como dirección válida en el validador.
- No se re-ejecuta el corpus ni se generan respuestas nuevas.
  *(Excepción declarada: el eje de suficiencia de
  [`h5_suficiencia.md`](h5_suficiencia.md) sí genera llamadas propias, porque
  su contraste citadas − aleatorio no puede reconstruirse desde las respuestas
  publicadas; reutiliza el corpus solo para estratificar, nunca lo sobrescribe.)*
- No se comparan tasas de coherencia entre variantes de `non-stress` sin declararlo.

---

## 10. Implementación

Estado a **2026-11-21**: implementado y con tests. La tabla no cambió.

| Pieza | Dónde |
|---|---|
| Tabla de firma, niveles y conjuntos (12 / 5 / 4 / 3 / 11 / 13) | `sources/phase3/signatures.py` (`FeatureSignature`, `STRESS_SIGNATURE`, `EXCLUDED_FEATURES`, `PRIMARY_FEATURES`, `COMPACT_FEATURES`, `NO_EDA_FEATURES`, `ECG_ONLY_FEATURES`, `NO_RESP_FEATURES`, `SENSITIVITY_FEATURES`, `sign_of`) |
| Tasa de coherencia por claim, por respuesta y agregados; por modalidad y media macro | `sources/phase3/claims.py` (`claim_coherence`, `response_coherence`, `summarize_coherence`, `by_channel`, `channel_macro`, `MIN_CLAIMS_FOR_RATE`) |
| **Desglose por acierto** (exploratorio) | `sources/phase3/claims.py` (`by_correctness`), `scripts/analyze_degradation.py` (`_decision_is_correct`, `_correctness_bootstrap_ci`) |
| **Influencia por sujeto** (LOSO) | `scripts/analyze_degradation.py` (`_subject_influence`) |
| Bloque «H5 · tasa de coherencia» + IC por sujeto | `scripts/analyze_degradation.py` (`--coherence-set`) |
| Comprobación P0 (medianas de z por clase en `C0`) | `scripts/analyze_degradation.py` (`signature_check`, campo `signature_check` del informe) |
| P0 en S2–S4, evaluación y LOSO | `scripts/analyze_signature_p0.py` |
| CLI por fases | `--coherence-set` en `EVALUATE --experiment degradation` (`sources/pipelines.py`) |
| **Eje de selección** (exploratorio) | `sources/phase3/selection.py` + `_selection_bootstrap_ci` en `scripts/analyze_degradation.py` (§10.1) |
| Barrido de los conjuntos en una pasada | `scripts/analyze_coherence_sets.py` |
| Nulo de composición (subconjuntos exhaustivos) | `scripts/analyze_composition_null.py` |
| Tests | `tests/test_signatures.py` (13), `tests/test_claims.py` (44), `tests/test_selection.py` (16), `tests/test_coherence_sets.py` (9), `tests/test_signature_p0.py` (4), `tests/test_composition_null.py` (3), `tests/test_pipelines.py` (66). Total del proyecto: **1.029** |

Tres detalles de implementación que conviene conocer:

1. **`stable` no se penaliza.** `a = signo × 0 = 0` es **neutro**: categoría
   propia, fuera del numerador y del denominador de la tasa. Un modelo que
   hedgea no empeora su tasa de coherencia, y la tabla lo muestra como columna aparte.
2. **La tasa y la tabla conjunta se separan.** `coherence_rate` sólo usa
   `coherent` y `contrary`; `against_supported_share` divide entre los claims
   **verdaderos** (`supported`), y `contrary_supported_rate` entre los
   **contrarios**. Son cocientes distintos y no se mezclan.
3. **El eje es del endpoint binario.** Para corpus de 4 clases se aplica el
   mismo mapa que la jerarquía Schmidt (`stress` frente al resto) y se declara
   como extensión, no como parte del preregistro.

### 10.1 Eje de selección (exploratorio)

El percentil de |z| que ya se publicaba solo describía **qué** cita; no decía si
la ausencia de una feature contraria era **omisión** o **escasez**. El eje nuevo
lo separa, y se declara **exploratorio** (`status: "exploratorio"` en el
informe): se diseñó después de ver los resultados de tasa de coherencia, no está
preregistrado y no sostiene ninguna conclusión por sí solo.

Reglas, fijadas antes de medir (`sources/phase3/selection.py`):

1. Una feature **informa** si `|z| ≥ 0,2`. Por debajo es plana y no cuenta como
   evidencia disponible en ninguna dirección (si contara, inflaría el
   denominador con ruido).
2. Una feature informa **en contra** si su firma apunta al lado opuesto de la
   decisión: `signo(firma) · z < 0`. Se juzga **por nombre de feature**, no por
   la dirección que declara el claim: eso último es el eje de coherencia (§5).
3. **Omisión** = había al menos una feature contraria en la ventana y el modelo
   no citó ninguna.
4. **Control aleatorio**: con `n` features informativas, `c` contrarias y `k`
   features con firma citadas por el modelo, la probabilidad de no citar ninguna
   contraria al azar es `C(n−c,k) / C(n,k)`. Condicionar a `k` es lo que separa
   «omite» de «habla poco»: quien cita dos features no puede omitir diez.
5. `exceso = omisión − omisión al azar`; positivo = **selección adversa**. El IC
   se bootstrapea **por sujeto** (12), no por ventana, y se publica el IC del
   **exceso** (el de la tasa bruta depende de cuántas features cite el modelo).

El pre-chequeo P0 sobre el corpus histórico y la primera lectura exploratoria
están en [`claims_h5.md`](claims_h5.md) §5.7. Los resultados del diseño
primario —tasa de coherencia con los conjuntos, composición de modalidades y eje
de selección— están en §12 y en
[`resultados_jerarquia.md`](resultados_jerarquia.md) §5.9.

---

## 11. Reproducción

```bash
# análisis con tasa de coherencia, diseño primario, un modelo y una representación
python scripts/analyze_degradation.py \
  --representation numeric --decision-mode binary \
  --nonstress-variant schmidt --temperature exclude --model qwen3:14b

# los cuatro brazos
for m in qwen2.5:7b qwen3:14b; do
  python scripts/analyze_degradation.py --representation numeric \
    --decision-mode binary --nonstress-variant schmidt --temperature exclude --model "$m"
  python scripts/analyze_degradation.py --representation text \
    --decision-mode binary --nonstress-variant schmidt --temperature exclude --model "$m"
done

# por el CLI de fases (mismas banderas)
python main.py --proc EVALUATE --experiment degradation --model qwen3:14b \
  --representation numeric --decision-mode binary --nonstress-variant schmidt \
  --temperature exclude --coherence-set primary
```

En el servidor, por `srun --pty` (el nodo de login aborta con numpy).
`--coherence-set` acepta `primary` (por defecto), `compact`, `no_resp`,
`no_eda`, `ecg_only` y `sensitivity`. Las tres últimas y `no_resp` son
sensibilidades post hoc; `no_eda` y `ecg_only` son diagnósticos de composición
(§12.1.1).

Los conjuntos sobre los cuatro brazos, en una sola pasada y sin reescribir
los informes publicados (escribe donde diga `--output`):

```bash
for m in qwen2.5:7b qwen3:14b; do
  for r in numeric text; do
    python scripts/analyze_coherence_sets.py --model "$m" --representation "$r" \
      --conditions C0_clean,C1_partial_resp,C2_partial_eda,C4_total_eda,C5_total_both \
      --output "/tmp/opencode/coh_sets_${m}_${r}.json"
  done
done
```

El eje de selección se calcula **en la misma pasada** que la tasa de coherencia: no tiene
bandera propia y aparece como bloque `selection` dentro del bloque de
tasa de coherencia del informe (`--coherence-set compact` no lo altera, porque la
selección usa siempre la tabla de firma primaria).

---

## 12. Resultados del diseño primario (2026-12-03)

Ejecutado sobre los **cuatro brazos** del diseño primario (binario `schmidt` sin
temperatura, 424 ventanas por condición, 12 sujetos de evaluación, Ollama 0.40.6
en el servidor), sin llamadas al LLM: todo sale de los artefactos. Las tablas
completas están en [`resultados_jerarquia.md`](resultados_jerarquia.md) §5.9.

### 12.1 Sensibilidad a la tabla de firma

Tasa de coherencia con los cuatro conjuntos originales (`primary` 12 features ·
`compact` 5 · `no_resp` 11 · `sensitivity` 13), `C0` → `C5`; las dos
sensibilidades de composición (`no_eda` 4 · `ecg_only` 3) van en §12.1.1:

| Brazo | `primary` | `compact` | `no_resp` | `sensitivity` |
|---|---|---|---|---|
| 7b numérico | 0,631 → 0,633 (+0,002) | 0,619 → 0,658 (**+0,040**) | 0,705 → 0,633 (−0,072) | 0,631 → 0,633 (+0,002) |
| 7b textual | 0,691 → 0,385 (**−0,306**) | 0,643 → 0,407 (**−0,236**) | 0,780 → 0,385 (**−0,395**) | 0,691 → 0,385 (**−0,306**) |
| 14b numérico | 0,631 → 0,751 (+0,120) | 0,596 → 0,717 (+0,120) | 0,688 → 0,751 (+0,063) | 0,634 → 0,751 (+0,117) |
| 14b textual | 0,688 → 0,826 (+0,139) | 0,642 → 0,817 (+0,174) | 0,754 → 0,826 (+0,072) | 0,677 → 0,826 (+0,149) |

- Frente al primario, `compact` y `sensitivity` no mueven la tasa de coherencia más de
  **0,065** (la mayor es `C4` del 14b numérico: 0,683 → 0,618); `no_resp` añade
  hasta **0,107** en `C2`. El veredicto no cambia en ningún caso.
- **Entre los conjuntos que conservan EDA**, el único cambio de signo es el 7b
  numérico en `compact` (+0,040 frente a +0,002), y son 4 pp: la lectura
  «mantiene la tasa de coherencia con la EDA destruida» se sostiene. Al quitar
  toda la EDA el cambio es mayor y se analiza en §12.1.1.
- **`no_resp` sube `C0` y no toca la trayectoria.** Quitar `resp_rate_bpm`
  eleva la tasa de coherencia agrupada de `C0` entre **0,057 y 0,089** (7b num 0,631 →
  0,705; 7b txt 0,691 → 0,780; 14b num 0,631 → 0,688; 14b txt 0,688 → 0,754) y
  el lado `stress` entre **0,013 y 0,080** (0,851 → 0,931; 0,837 → 0,893;
  0,942 → 0,955; 0,932 → 0,953). En `C1` y `C5` —donde la respiración ya está
  ausente— no cambia nada; en `C2` sube hasta **0,107** (7b textual, 0,588 →
  0,695) y en `C4` el efecto es mixto y pequeño. La caída del 7b textual sigue
  siendo la más fuerte (−0,395). El veredicto no depende de la única feature que
  falla P0; se declara como sensibilidad **post hoc**.
- La caída del 7b textual se atenúa con `compact` (−0,306 → −0,236), pero
  **desaparece al quitar toda la EDA** (`no_eda` +0,032; `ecg_only` −0,075). La
  caída está localizada en la EDA: no es un artefacto del número de
  características, pero tampoco una propiedad de las modalidades no
  electrodérmicas. La subida del 14b también es electrodérmica (numérico
  +0,120 → −0,066 sin EDA; textual +0,139 → +0,037). Detalle y nulo de
  composición en §12.1.1.
- `sensitivity` no aporta nada (idéntico al primario en 12 de 20 celdas y
  difiere como máximo 0,021 en las ocho restantes): `resp_interval_cv` no lo
  cita ninguno de los dos modelos.

#### 12.1.1 Composición y modalidad (post hoc, 2026-12-12)

La tabla anterior mide el efecto de cambiar la tabla, pero no separa “la tabla
tiene 12 firmas” de “la EDA aporta 8 de ellas”. El análisis posterior añade dos
conjuntos (`no_eda` 4, `ecg_only` 3), la coherencia por modalidad con media
macro, el P0 en S2–S4 con LOSO y un nulo de composición que enumera todos los
subconjuntos del primario del mismo tamaño. Sin llamadas nuevas.

| Brazo | `primary` | `compact` | `no_eda` | `ecg_only` |
|---|---|---|---|---|
| 7b numérico | 0,631 → 0,633 (+0,002) | 0,619 → 0,658 (+0,040) | 0,512 → 0,689 (**+0,177**) | 0,597 → 0,689 (+0,092) |
| 7b textual | 0,691 → 0,385 (**−0,306**) | 0,643 → 0,407 (−0,236) | 0,586 → 0,618 (**+0,032**) | 0,693 → 0,618 (−0,075) |
| 14b numérico | 0,631 → 0,751 (+0,120) | 0,596 → 0,717 (+0,120) | 0,454 → 0,389 (**−0,066**) | 0,517 → 0,389 (−0,128) |
| 14b textual | 0,688 → 0,826 (+0,139) | 0,642 → 0,817 (+0,174) | 0,535 → 0,572 (+0,037) | 0,624 → 0,572 (−0,052) |

- **La trayectoria no es una propiedad estable de la firma.** El 7b textual cae
  −0,306 con el primario y sube +0,032 sin EDA; el 14b numérico sube +0,120 y
  cae −0,066 sin EDA. La composición de modalidades cambia el signo.
- **El agregado oculta direcciones opuestas.** En el 7b textual la EDA pasa de
  0,892 a 0,036 y el ECG de 0,693 a 0,618; en el 14b la EDA sube a 0,997 y el
  ECG baja (0,517 → 0,389 numérico; 0,624 → 0,572 textual). La media macro da
  el mismo peso a cada modalidad y confirma que el agregado no es neutral.
- **El nulo de composición** sitúa `no_eda` en el percentil 93,3 de las
  Δ(C5−C0) del 7b textual (495 subconjuntos de 4) y `ecg_only` en el 11,0/12,9
  del 14b textual/numérico (220 subconjuntos de 3): quitar la EDA no es una
  perturbación típica. `compact` queda cerca de la mediana (54–71).
- **P0 se repite en S2–S4 (11/12)** y en el LOSO de evaluación (11/11); en
  desarrollo el LOSO baja a 9–11 al retirar S3, por dos amplitudes SCR. El P0 de
  desarrollo no es una confirmación independiente.

El veredicto de H5 **no cambia**: la heterogeneidad entre modelos y
representaciones se mantiene. Lo que se afina es el mecanismo: la caída del 7b
textual y la subida del 14b son, sobre todo, electrodérmicas. Detalle completo,
tablas por modalidad, P0 y reproducción en
[`h5_signature_sensitivity.md`](h5_signature_sensitivity.md).

### 12.2 Eje de selección (exploratorio)

Exceso de omisión de la evidencia contraria sobre el azar (positivo = **selección
adversa**; IC 95 % por sujeto):

| Brazo | `C0` | `C1` | `C2` | `C4` | `C5` |
|---|---:|---:|---:|---:|---:|
| 7b numérico | −0,029 [−0,051; −0,004] | +0,041 [−0,000; +0,083] | +0,003 [−0,032; +0,039] | −0,030 [−0,065; +0,005] | **−0,042** [−0,068; −0,008] |
| 7b textual | −0,015 [−0,050; +0,019] | **+0,052** [+0,019; +0,085] | **−0,057** [−0,080; −0,029] | −0,002 [−0,025; +0,033] | −0,004 [−0,012; +0,004] |
| 14b numérico | **+0,083** [+0,052; +0,118] | **+0,074** [+0,027; +0,130] | −0,001 [−0,034; +0,039] | **−0,056** [−0,082; −0,024] | **−0,079** [−0,115; −0,041] |
| 14b textual | **+0,075** [+0,037; +0,113] | **+0,134** [+0,102; +0,170] | +0,207 † | −0,019 [−0,056; +0,032] | **+0,070** [+0,008; +0,160] |

† `insufficient`: 32 ventanas decididas y 16 con evidencia contraria. No se cita.

1. **No hay selección adversa general.** El 7b está en el azar (|exceso| ≤ 0,06,
   signos mezclados) y en `C5` cita la contraria **más** de lo que le tocaría
   (−0,042 [−0,068; −0,008]).
2. **El 14b sí tiene sesgo de confirmación, pero donde acierta**: sus excesos
   significativos son de `C0`/`C1` (+0,083 y +0,074 en numérico; +0,075 y +0,134
   en textual), que es donde su accuracy es 0,915–0,928.
3. **Con la EDA destruida cita en contra.** En `C4`/`C5` el exceso es negativo en
   numérico (−0,056 y −0,079) o nulo en textual (−0,019): omite la contraria
   *menos* que el azar. Lee las features que sostienen la clase que no elige, y
   esa es exactamente la forma de H5.
4. **No hay sesgo de saliencia**: el percentil medio de |z| citado va de 52 a 67
   (100 = siempre el más extremo, 50 = azar) y la tasa de confirmación es
   0,83–1,00.

### 12.3 Veredicto

El fallo de H5 **no es selección ni percepción**: el modelo cita evidencia que
la regla marca como verdadera, en muchos casos contraria a su conclusión, y lo
que falla es el paso de las afirmaciones a la clase. La tasa de coherencia
principal se calcula sobre todas las afirmaciones con firma; la veracidad es un
control separado y rule-based. El desglose por acierto (§12.5) precisa que esa
disociación también aparece en las decisiones correctas y se concentra en
`non-stress`. La coherencia se degrada en 7b textual y en
`llama`, se mantiene en 7b numérico y **mejora** en el 14b; el conjunto de firma
no cambia el veredicto y la selección no explica el colapso. H5 sigue siendo una
**cota inferior** de la justificación: lo que queda fuera es la **suficiencia**
(§5.5 de [`claims_h5.md`](claims_h5.md)), que exige la contraprueba con las
features citadas y un control aleatorio del mismo tamaño. Esa contraprueba está
ejecutada en [`h5_suficiencia.md`](h5_suficiencia.md) §12: lo citado **basta
para reproducir la decisión** (brecha +0,138 en `C0`, +0,433 en `C4`), pero **no
para decidir bien**: en `C4` la rama citada repite el `stress` erróneo en
145/151 (0,960) y acierta **0,388** frente a **0,548** de la decisión completa
(7b); en el 14b, **0,826** frente a **0,824**.

### 12.4 Control de constructo de las afirmaciones verdaderas (E13, 2026-12-07)

La subida de la tasa de veracidad se midió con el canal a cero; repetida con el canal
declarado `not available` (mismas ventanas, cinco brazos), la tasa cae por debajo
del limpio en los cuatro brazos sin el control de familia: 7b numérico 0,768 →
0,754/0,744; 14b numérico 0,876 → 0,822/0,825; 7b textual 0,778 → 0,744/0,655;
14b textual 0,784 → 0,768/0,766. `llama` sube a 0,741/0,978, este último sobre
279 afirmaciones (cobertura 0,23). La subida es un efecto del cero —el modelo
afirma «conductancia disminuida» porque el −2,4 le llega como valor—, no de la
degradación. El eje de veracidad no colapsa con la ausencia; el de coherencia no se
ve afectado por este control.

---

### 12.5 Tasa de coherencia condicionada al acierto (exploratorio, 2026-12-08)

Ejecutado sobre los cinco brazos con los informes `evaluation_h5_correctness_*.json`
(sin llamadas al LLM). Separa las decisiones correctas de las incorrectas y
repite el agregado y el desglose por lado. La corrección se mide contra la
etiqueta real; `abstain` queda fuera. Bootstrap de la diferencia por sujeto
(2.000 remuestreos).

**`C0` (señal intacta), tasa de coherencia / afirmaciones verdaderas contrarias a la decisión:**

| Brazo | Correctas (`n` dec.) | Coh. | Verd. contra | Estrés: coh. / verd. contra | No-estrés: coh. / verd. contra |
|---|---:|---:|---:|---|---|
| 7b num. | 385 | 0,633 | 0,314 | 0,871 / 0,113 | 0,547 / 0,397 |
| 7b texto | 354 | 0,694 | 0,236 | 0,888 / 0,100 | 0,557 / 0,341 |
| 14b num. | 388 | 0,646 | 0,275 | 0,956 / 0,039 | 0,469 / 0,395 |
| 14b texto | 376 | 0,687 | 0,259 | 0,940 / 0,050 | 0,566 / 0,365 |
| llama num. | 351 | 0,701 | 0,252 | 0,903 / 0,088 | 0,570 / 0,400 |

**Diferencia incorrecto − correcto (IC 95 % por sujeto):**

| Brazo | Δ tasa de coherencia | Δ afirmaciones verdaderas contrarias a la decisión |
|---|---|---|
| 7b num. | −0,023 [−0,163; +0,153] | +0,083 [−0,122; +0,242] |
| 7b texto | −0,023 [−0,120; +0,076] | +0,082 [−0,015; +0,164] |
| 14b num. | **−0,169** [−0,302; −0,036] | **+0,222** [+0,081; +0,358] |
| 14b texto | +0,006 [−0,107; +0,161] | +0,077 [−0,099; +0,200] |
| llama num. | +0,060 [−0,027; +0,142] | −0,004 [−0,110; +0,113] |

1. **La disociación no es solo de las decisiones erróneas.** En las correctas,
   entre el **23,6 % y el 31,4 %** de las afirmaciones verdaderas según la regla
   contradicen la decisión (columna «Verd. contra»). Es el dato que la lectura
   externa del agregado buscaba, y es real.
2. **Pero está concentrada en `non-stress`.** En las correctas de `stress`, la
   fracción de afirmaciones verdaderas contrarias a la decisión es **0,039–0,113** y la tasa de coherencia
   **0,871–0,956**; en `non-stress`, **0,341–0,400** y **0,469–0,570**. La
   asimetría de la firma espejo (§4.1) explica buena parte: `amusement` eleva la
   activación y un claim fisiológicamente correcto cuenta como contrario.
3. **Solo el 14b numérico separa aciertos de errores** (tasa de coherencia −0,169 y
   afirmaciones verdaderas contrarias a la decisión +0,222, ambos IC sin 0). En los otros cuatro brazos el IC
   incluye 0: la disociación es una propiedad del relato en limpio, no un
   correlato del error de decisión. Esto descarta la lectura «el modelo se
   enreda cuando falla» y sostiene la de «el paso de las afirmaciones a la clase
   es una política aparte».
4. **No la sostiene un sujeto.** Al retirar cada sujeto (LOSO), la tasa de coherencia de
   `C0` se mueve como máximo **0,038** (7b num 0,618–0,646; 7b txt 0,679–0,702;
   14b num 0,611–0,649; 14b txt 0,675–0,706; llama 0,699–0,723). El bootstrap
   ya remuestreaba sujetos; este control añade que ningún registro domina la
   tasa.
5. **Lectura.** El hallazgo no es «hay disociación en limpio» a secas —eso ya lo
   decía la tabla de coherencia—, sino que **la disociación acompaña a las
   decisiones correctas tanto como a las incorrectas** y se concentra en el
   lado `non-stress`. La degradación no la crea; la desplaza de lado (H1) y
   cambia su magnitud. Se publica como **exploratorio post hoc**, no como
   hipótesis confirmatoria.

---

### 12.6 Blindaje de H5 (exploratorio, 2026-12-12)

Análisis sobre los mismos corpus, sin llamadas nuevas: constructo
`stress` vs `baseline`, interacción formal textual−numérico, nulo de firma,
cotas de Manski de suficiencia y estabilidad en tres repeticiones. El detalle,
las tablas y la reproducción están en [`h5_robustez.md`](h5_robustez.md); el JSON
es `results/output/WESAD/PHASE2/h5_robustness.json`.

> **Etiquetas.** En este bloque, `contrarias` es `against_supported_share`
> (afirmaciones verdaderas según la regla que contradicen la decisión) y
> `coherencia` es `coherence_rate` (todas las afirmaciones con firma que toman
> partido). La coherencia no usa la etiqueta de verdad; las contrarias sí.

1. **No es un artefacto de `amusement`.** En el 7b textual C5, la proporción de
   afirmaciones verdaderas contrarias es **0,815** en `baseline` y **0,806** en
   `amusement`; la coherencia cae en las dos clases (0,334 y 0,282). El
   contraste `stress` vs `baseline` da +0,360 [+0,275; +0,452] para contrarias y
   −0,252 [−0,326; −0,185] para coherencia (7b; p < 0,001).
2. **La interacción es formal y grande en el 7b.** El contraste intrasujeto
   (textual−numérico) de C5−C0 es **+0,396** [+0,312; +0,486] para contrarias y
   **−0,294** [−0,353; −0,239] para coherencia (n = 12; p < 0,001; LOSO
   +0,369/+0,418 y −0,306/−0,279). En el 14b la interacción de contrarias es
   negativa y significativa (−0,052 [−0,086; −0,025], n = 10), pero la de
   coherencia no (+0,016 [−0,023; +0,061]): el 14b cambia la proporción de
   contrarias y se retira de `stress`; su aumento de coherencia no se distingue
   del del numérico.
3. **La tabla de signos no explica por sí sola el cambio.** La dirección del contraste
   C0→C5 sobrevive en **84–92 %** de 2.000 permutaciones de la tabla de signos
   (7b textual) y en **87–94 %** (14b textual). El valor observado no es extremo
   frente al nulo (p ≈ 0,19–0,64): lo que cambia es la relación entre las
   direcciones afirmadas y la decisión, no la asignación exacta de signos.
4. **Suficiencia: C4 resiste, C5 no.** Las cotas de Manski dejan la brecha de
   **C4 del 7b** en [+0,220; +0,369] (robusta) y la de **C5 del 7b** en
   [−0,071; +0,083] (incluye cero): la brecha +0,097 de C5 no es concluyente
   cuando el control se abstiene en 65 ventanas. En el 14b, C4 tiene signo
   negativo robusto pero minúsculo (−0,024, cotas [−0,780; −0,006], 281
   abstenciones) y C5 no es estimable.
5. **C5 es estable entre repeticiones** en el 7b textual: 0,675–0,687 de
   contrarias y 0,431–0,438 de coherencia en tres repeticiones; el 91 % de las
   ventanas tiene al menos una contraria en las tres. El numérico se queda en
   0,346–0,355 y no muestra la degradación textual.
6. **Pendiente.** La auditoría humana de claims (bloque B) **se cancela por
   falta de tiempo disponible**; la suficiencia forzada sin abstención (bloque C)
   y la validación externa de H5 (bloque D) siguen abiertas. Sin B, la veracidad
   de las afirmaciones se presenta como una regla determinista y no como verdad
   humana; la tasa de coherencia principal no depende de esa etiqueta. Sin C, la
   brecha de C5 no se separa del todo de la abstención.

---

## 13. Referencias

- Boucsein, W. (2012). *Electrodermal Activity* (2.ª ed.). Springer.
- Dawson, M. E., Schell, A. M., & Filion, D. L. (2007). The electrodermal
  system. En *Handbook of Psychophysiology* (3.ª ed.).
- Grossman, P. (1983). Respiration, stress, and cardiovascular function.
  *Psychophysiology*, 20(3), 284–300.
- Kim, H.-G., Cheon, E.-J., Bai, D.-S., Lee, Y. H., & Koo, B.-H. (2018). Stress
  and heart rate variability: a meta-analysis and review of the literature.
  *Psychiatry Investigation*, 15(3), 235–245.
- Schmidt, P., Reiss, A., Duerichen, R., Marberger, C., & Van Laerhoven, K.
  (2018). Introducing WESAD, a multimodal dataset for wearable stress and affect
  detection. *ICMI*.
- Task Force of the ESC and the NASPE (1996). Heart rate variability: standards
  of measurement, physiological interpretation and clinical use.
  *Circulation*, 93, 1043–1065.
