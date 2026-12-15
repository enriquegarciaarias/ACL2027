# Sensibilidad del *few-shot* a la elección de sujetos

**Fecha:** 2026-12-12 (extensión H5: 2026-12-14)
**Script E16:** `scripts/run_fewshot_sensitivity.py`
**Script extensión H5:** `scripts/run_fewshot_h5_sensitivity.py`
**Informe de estadísticos:** `results/output/WESAD/PHASE2/fewshot_sensitivity/fewshot_exemplar_audit.json`
**Informe del piloto:** `results/output/WESAD/PHASE2/fewshot_sensitivity/qwen2_5_7b/fewshot_report.json`
**Informe H5:** `results/output/WESAD/PHASE2/fewshot_h5_sensitivity/{qwen2_5_7b,qwen3_14b}/{numeric,text}/fewshot_h5_report.json`

## 1. Pregunta

El prompt de WESAD incluye tres ejemplos resueltos, uno por clase
(`stress`, `baseline`, `amusement`), calculados con las medianas de los sujetos
de desarrollo **S2–S4** (`docs/split_dev_test.md`). Tres ejemplos son pocos para
estabilizar la política de un modelo y la elección de S2–S4 no se había
contrastado. La revisión externa pide dos cosas:

1. reportar qué cambiaría con otros sujetos (S5–S7, o tres sujetos aleatorios);
2. separar la sensibilidad de los **estadísticos** del prompt de la sensibilidad
   de las **decisiones** del modelo.

## 2. Diseño

### 2.1. Auditoría de estadísticos (sin LLM)

Se recalculan los ejemplares con **todos los triples posibles** de los 15 sujetos
de WESAD ($\binom{15}{3}=455$). Para cada triple y cada clase se toma la mediana
de los z intra-sujeto de las cinco features del ejemplo:

`ecg_hr_bpm`, `ecg_rmssd_ms`, `eda_mean_us`, `eda_scr_count`, `resp_rate_bpm`.

La referencia z es la del prompt: mediana e IQR de las ventanas limpias `C0` de
cada sujeto, con recorte a $\pm3$. Se publican el rango, los percentiles 5 y 95
y la separación del ejemplo de estrés frente al máximo de `baseline` y
`amusement` para HR, EDA y SCR.

### 2.2. Piloto de decisiones (LLM, exploratorio)

- **Modelo:** `qwen2.5:7b` (local; el 14b no está instalado en el entorno del
  agente y queda pendiente en el servidor).
- **Condición:** `C0_clean`, representación numérica, mismo prompt y salida que
  el corpus primario.
- **Muestra:** 10 ventanas por sujeto de evaluación (4 `stress`, 4 `baseline`,
  2 `amusement`), 120 ventanas; mismas ventanas en los cuatro brazos.
- **Brazos:**

| Brazo | Sujetos de los ejemplos | Tipo |
|---|---|---|
| `s2_s4` | S2, S3, S4 | publicado |
| `s5_s7` | S5, S6, S7 | diagnóstico: ejemplos de evaluación |
| `random_a` | S8, S9, S15 | diagnóstico: triple aleatorio fijo |
| `random_b` | S6, S11, S13 | diagnóstico: triple aleatorio fijo |

Semilla del sorteo: `20261212`. Los triples aleatorios están fijados antes de
ver las respuestas.

**Los brazos diagnósticos no son un diseño válido**: introducen estadísticos de
evaluación en el prompt y no pueden presentarse como una alternativa
publicable. Se usan solo como perturbación de sensibilidad, tal como pide el
revisor.

### 2.3. Métricas

Por brazo y emparejado por ventana con `s2_s4`:

- acuerdo exacto y acuerdo entre decisiones (excluyendo abstención);
- `balanced accuracy` (abstención cuenta como error), cobertura y abstención;
- cambios de lado (`stress`↔`non-stress`) y cambios decidir↔abstenerse;
- número medio de afirmaciones por respuesta y su cambio entre brazos;
- $\Delta$`balanced` y $\Delta$cobertura con bootstrap por sujeto (2.000
  remuestreos, semilla `20261212`).

No hay un umbral confirmatorio: el piloto es descriptivo. Se lee en dos pasos:
primero, si el brazo S2–S4 regenerado reproduce las decisiones publicadas
(control de fidelidad); después, cuánto se separan los brazos alternativos de
ese control. Un acuerdo alto con $\Delta$`balanced` pequeño indica que la
política es estable a los ejemplos; un acuerdo bajo indica que el corpus
primario es una realización del *prompt*, no una propiedad del modelo.

## 3. Resultados de la auditoría de estadísticos

Publicado en `fewshot_exemplar_audit.json`. El ejemplo de estrés de S2–S4 tiene
HR $z=2{,}09$, EDA $z=1{,}26$ y SCR $z=2{,}0$. Sobre los 455 triples:

| Feature del ejemplo de estrés | Mín. | p5 | Mediana | p95 | Máx. |
|---|---:|---:|---:|---:|---:|
| HR ($z$) | 0,41 | 0,65 | 2,20 | 3,00 | 3,00 |
| EDA media ($z$) | 0,26 | 0,41 | 0,90 | 1,78 | 2,54 |
| SCR (conteo, $z$) | 0,00 | 0,00 | 2,00 | 3,00 | 3,00 |

La separación estrés − máximo(no estrés) también cambia:

| Feature | Mín. | p5 | Mediana | p95 | Máx. | Triples sin separación |
|---|---:|---:|---:|---:|---:|---:|
| HR | 0,09 | 0,56 | 2,06 | 3,00 | 3,26 | 0/455 |
| EDA | −0,14 | 0,23 | 0,87 | 1,71 | 2,54 | 3/455 |
| SCR | 0,00 | 0,00 | 2,00 | 3,00 | 3,00 | 74/455 |

Lectura: la dirección del ejemplo de estrés es robusta en HR, pero la magnitud
no lo es; en EDA hay triples en los que el ejemplo de estrés no supera a las
clases no estrés, y en 74/455 el SCR del ejemplo es cero. La elección S2–S4 no
es inocua para el contenido del prompt.

## 4. Resultados del piloto de decisiones

**Control de fidelidad.** El brazo S2–S4 regenerado reproduce **119/120**
decisiones publicadas (0,992); la única discrepancia es una ventana de
*baseline* de S6. Su `balanced accuracy` es 0,885 y la cobertura 1,0. La
fidelidad es suficiente para leer los deltas como sensibilidad al *prompt*, no
como una nueva estimación del corpus.

| Brazo | Sujetos de ejemplo | Acuerdo con S2–S4 | $\Delta$`balanced` [IC 95 %] | $\Delta$cobertura | $\Delta$afirmaciones | Cambios de lado |
|---|---|---:|---:|---:|---:|---:|
| S5–S7 | S5, S6, S7 | **117/120 = 0,975** | −0,003 [−0,028; +0,024] | 0,000 | −0,22 | 3 no-estrés → estrés |
| Aleatorio A | S15, S8, S9 | **99/120 = 0,825** | **−0,111 [−0,174; −0,052]** | 0,000 | −0,13 | 21 no-estrés → estrés |
| Aleatorio B | S11, S13, S6 | **118/120 = 0,983** | 0,000 [−0,021; +0,021] | 0,000 | −0,32 | 1 en cada dirección |

El patrón separa dos cosas. Con S5–S7 y el aleatorio B la política es casi
invariante: el acuerdo es 0,975 y 0,983, el IC de $\Delta$`balanced` incluye el
cero y la cobertura no se mueve. Con el aleatorio A el acuerdo baja a 0,825 y
la `balanced accuracy` cae 0,111 puntos (IC que no incluye el cero), casi todo
por llamar estrés a ventanas no estrés (21/120). Ese brazo es también el de
ejemplar de estrés más débil: SCR 0 y HR $z=0{,}72$, frente a SCR 2–3 y
HR $z=1{,}66$–2{,}35 en los otros. El piloto no aísla qué feature causa el
cambio, pero muestra que la política **no es invariante** a la elección de
ejemplos y que S2–S4 es un caso estable, no el peor caso.

El número medio de afirmaciones baja entre 0,13 y 0,32; la cobertura se mantiene
en 1,0 en todos los brazos. La lectura para el paper es doble: el prompt
publicado no está en el brazo de peor comportamiento, pero tres ejemplos no
garantizan estabilidad si el ejemplar de estrés es débil. Por eso el corpus
primario se deja congelado y la sensibilidad se reporta como exploratoria.

## 5. Comandos

```bash
python scripts/run_fewshot_sensitivity.py --phase audit
python scripts/run_fewshot_sensitivity.py --phase export
python scripts/run_fewshot_sensitivity.py --phase generate
python scripts/run_fewshot_sensitivity.py --phase evaluate
```

En el servidor, el 14b se ejecuta con `--model qwen3:14b` en las fases
`generate` y `evaluate`; el 7b local ya está hecho. Esas fases importan el
proyecto y deben correr en un **nodo de cálculo** (`srun`/`sbatch`), no en el
nodo de login. `--limit N` limita las ventanas **por sujeto y brazo** (se usa
para el humo). La generación es reanudable: las ventanas ya respondidas se
saltan y los `timeout` se reintentan.

## 6. Límites

- El piloto usa un solo modelo (7b) y una muestra de 120 ventanas; no sustituye
  una re-ejecución del corpus primario.
- Los brazos diagnósticos no son un split válido.
- El piloto varía **qué** tres ejemplos se usan, no **cuántos**. Probar cinco
  ejemplos o varios por clase sería otro experimento: no hay más sujetos de
  desarrollo y cambiar el prompt invalidaría el corpus primario.
- Cambiar los ejemplos del corpus primario invalidaría las 5.670 respuestas y
  rompería la comparabilidad de H1–H5; por eso la sensibilidad se reporta como
  exploratoria y no se usa para reestimar el veredicto.
- La auditoría de estadísticos mide el prompt, no la política del modelo. Las
  dos piezas se reportan por separado.

## 7. Extensión H5: coherencia y degradación (2026-12-14, exploratoria)

### 7.1. Diseño

El piloto E16 medía decisiones en `C0` numérico. Como H5 mira la coherencia
entre afirmaciones y decisión a lo largo de `C0 → C4 → C5`, se añade
`scripts/run_fewshot_h5_sensitivity.py` con el mismo muestreo determinista de
120 ventanas y el mismo brazo diagnóstico `random_a`:

- **Condiciones:** `C0_clean`, `C4_total_eda` y `C5_total_both`.
- **Representaciones:** numérica y textual.
- **Modelos:** `qwen2.5:7b` en local (Ollama 0.30.7) y `qwen3:14b` en servidor
  (Ollama 0.40.6). El 7b reutiliza el `C0` numérico de E16 y genera `C4`/`C5`
  numéricos y las tres condiciones textuales (**600** llamadas nuevas previstas).
  El 14b ejecuta las tres condiciones en las dos representaciones: **720**
  llamadas nuevas (360 por representación), 0 errores.
- **Brazo base:** S2–S4 **publicado** (no se regenera); el `export` reconstruye
  el prompt y comprueba que coincide byte a byte con el publicado en las 3
  condiciones y las 2 representaciones (`prompt_invariant_pass`, 360/360 en
  cada representación y modelo). En texto se restaura la frase «same chest
  features» del corpus publicado para que la única diferencia entre brazos sea
  el bloque *few-shot*.
- **Brazo diagnóstico nuevo:** `random_a` (S15, S8, S9), el peor brazo de E16:
  su ejemplo de estrés tiene SCR 0 y HR $z=0{,}72$.
- **Métricas por brazo y condición:** decisión (`balanced`, cobertura,
  abstenciones) y H5: tasa de coherencia
  `coherentes / (coherentes + contrarias)` con la firma primaria, tasa de
  afirmaciones verdaderas (`supported`), proporción de contrarias verdaderas y
  trayectoria `C0 → C4` y `C0 → C5` con bootstrap por sujeto (2.000
  remuestreos, semilla `20261212`). La comparación de trayectorias usa la
  interacción `Δ_alt − Δ_base` sobre las mismas 120 ventanas.

Los brazos diagnósticos siguen sin ser un split válido; el corpus primario,
H1/H5, el prompt, la firma, las condiciones y `config.json` no se tocan.
Los valores base de estas 120 ventanas difieren de los del corpus completo
(por ejemplo, coherencia `C0` textual 0,759 frente a 0,691; numérica 0,703
frente a 0,631) porque la muestra estratifica 40 % de estrés; la comparación
válida es siempre pareada dentro de las mismas 120 ventanas.

### 7.2. Resultados (7b, textual)

La tabla rápida para `random_a` frente a S2–S4 en las mismas 120 ventanas:

| Condición | Decisión `bal` alt / base | Coherencia alt / base | $\Delta$coherencia [IC 95 %] | `supported` alt / base |
|---|---:|---:|---:|---:|
| `C0_clean` | 0,660 / 0,861 | 0,694 / 0,759 | **−0,064** [−0,121; −0,007] | 0,747 / 0,832 |
| `C4_total_eda` | 0,528 / 0,538 | 0,453 / 0,472 | −0,018 [−0,053; +0,011] | 0,797 / 0,832 |
| `C5_total_both` | 0,521 / 0,510 | 0,542 / 0,376 | **+0,166** [+0,118; +0,223] | 0,706 / 0,816 |

En limpio, `random_a` desplaza la política textual: el `balanced` baja
**−0,201** [−0,271; −0,132] y la coherencia **−0,064**; el número de
afirmaciones baja (574 frente a 659) y las verdaderas caen de 0,832 a 0,747.
En las métricas de decisión, las salidas `invalid_output` cuentan como error
(1 en `C0` de `random_a`; 19 en la línea base `C4`), igual que la abstención;
la coherencia de H5 se calcula sobre las afirmaciones con firma, como en el
análisis primario.
En degradación la trayectoria sigue siendo negativa, pero se atenúa:

| Trayectoria (120 ventanas) | $\Delta$ base | $\Delta$ `random_a` | Interacción alt − base [IC 95 %] |
|---|---:|---:|---:|
| Coherencia `C0→C4` | −0,287 [−0,361; −0,206] | −0,241 [−0,280; −0,199] | +0,046 [−0,032; +0,116] |
| Coherencia `C0→C5` | **−0,383** [−0,444; −0,326] | **−0,153** [−0,188; −0,111] | **+0,230** [+0,168; +0,292] |
| `balanced` `C0→C5` | −0,351 | −0,139 | **+0,212** [+0,142; +0,281] |

Lectura: la dirección de H5 —la coherencia del 7b textual cae al destruir la
señal— **se mantiene** con el peor ejemplar; su magnitud en `C5` **no es
invariante al prompt** (la caída se reduce ~60 %). El brazo `random_a` además
introduce 5 y 10 abstenciones en `C4`/`C5` y una tasa de verdaderas menor; la
coherencia de `C5` sube respecto al base porque la decisión y las afirmaciones
cambian de composición, no porque el modelo degrade mejor. La cifra primaria
del paper no se reestima: el corpus primario sigue congelado y esta extensión
es exploratoria.

### 7.3. Resultados (7b, numérico)

En numérico el ejemplar débil también desplaza la decisión en limpio, pero
menos que en texto, y **no** cambia la trayectoria plana de H5:

| Condición | Decisión `bal` alt / base | Cobertura alt / base | Coherencia alt / base | $\Delta$coherencia [IC 95 %] | `supported` alt / base |
|---|---:|---:|---:|---:|---:|
| `C0_clean` | 0,774 / 0,892 | 1,000 / 1,000 | 0,735 / 0,703 | +0,032 [−0,021; +0,095] | 0,711 / 0,806 |
| `C4_total_eda` | 0,604 / 0,642 | 0,892 / 1,000 | 0,524 / 0,572 | −0,048 [−0,115; +0,011] | 0,816 / 0,825 |
| `C5_total_both` | 0,573 / 0,715 | 0,758 / 1,000 | 0,650 / 0,611 | +0,039 [−0,044; +0,125] | 0,742 / 0,841 |

En limpio, `random_a` da $\Delta$\emph{balanced} **−0,118** [−0,184; −0,056]
(22/120 ventanas no-estrés→estrés) y $\Delta$coherencia +0,032, no
significativo; las afirmaciones bajan de 710 a 526. En `C4` y `C5` aparecen
12 y 29 abstenciones (cobertura 0,892 y 0,758) y la tasa de verdaderas cae
0,04–0,10; la decisión `C5` también baja (−0,142 [−0,229; −0,045]).

| Trayectoria (120 ventanas) | $\Delta$ base | $\Delta$ `random_a` | Interacción alt − base [IC 95 %] |
|---|---:|---:|---:|
| Coherencia `C0→C4` | −0,131 [−0,232; −0,026] | −0,211 [−0,251; −0,168] | −0,080 [−0,177; +0,011] |
| Coherencia `C0→C5` | −0,092 [−0,189; +0,005] | −0,085 [−0,134; −0,026] | +0,007 [−0,097; +0,112] |
| `balanced` `C0→C5` | −0,177 | −0,201 | −0,024 [−0,132; +0,083] |

Lectura: la interacción de coherencia no es significativa en `C4` ni en `C5`,
y la trayectoria numérica sigue siendo plana o ligeramente negativa frente a
la caída textual del base; el patrón de H5 —dependencia de la representación—
**se conserva**. El coste del ejemplar débil aparece sobre todo en la
cobertura de `C4`/`C5` (12 y 29 abstenciones) y en la tasa de verdaderas, no
en una interacción de coherencia.

### 7.4. Resultados (14b, servidor)

El 14b ejecutó 360 llamadas por representación (720 totales, 0 errores) con
Ollama 0.40.6 y P0 de prompt 360/360 en cada una. La línea base degradada del
14b ya se retira con frecuencia, así que el ejemplar débil no puede aumentar
mucho la abstención; el coste aparece sobre todo en la tasa de verdaderas.

**Textual:**

| Condición | Decisión `bal` alt / base | Cobertura alt / base | Coherencia alt / base | $\Delta$coherencia [IC 95 %] | `supported` alt / base |
|---|---:|---:|---:|---:|---:|
| `C0_clean` | 0,889 / 0,865 | 0,992 / 1,000 | 0,783 / 0,745 | +0,038 [−0,013; +0,102] | 0,707 / 0,819 |
| `C4_total_eda` | 0,326 / 0,309 | 0,425 / 0,417 | 0,770 / 0,762 | +0,009 [−0,017; +0,027] | 0,804 / 0,865 |
| `C5_total_both` | 0,299 / 0,312 | 0,417 / 0,400 | 0,827 / 0,846 | −0,019 [−0,032; −0,003] | 0,770 / 0,866 |

Abstenciones alt / base: `C0` 1 / 0; `C4` 69 / 70; `C5` 70 / 72; sin
`invalid_output`.

**Numérico:**

| Condición | Decisión `bal` alt / base | Cobertura alt / base | Coherencia alt / base | $\Delta$coherencia [IC 95 %] | `supported` alt / base |
|---|---:|---:|---:|---:|---:|
| `C0_clean` | 0,920 / 0,868 | 1,000 / 1,000 | 0,743 / 0,681 | +0,061 [+0,029; +0,099] | 0,833 / 0,903 |
| `C4_total_eda` | 0,517 / 0,510 | 0,767 / 0,808 | 0,725 / 0,692 | +0,033 [+0,014; +0,054] | 0,916 / 0,947 |
| `C5_total_both` | 0,486 / 0,486 | 0,758 / 0,783 | 0,783 / 0,783 | 0,000 [−0,015; +0,015] | 0,898 / 0,943 |

Abstenciones alt / base: `C4` 28 / 23; `C5` 29 / 26.

**Trayectorias de coherencia:**

| Representación | Trayectoria | $\Delta$ base | $\Delta$ `random_a` | Interacción alt − base [IC 95 %] |
|---|---|---:|---:|---:|
| Texto | `C0→C4` | +0,017 | −0,013 | −0,029 [−0,092; +0,028] |
| Texto | `C0→C5` | +0,101 [0,051; 0,163] | +0,044 [−0,004; 0,101] | −0,057 [−0,112; −0,0005] |
| Numérico | `C0→C4` | +0,011 | −0,018 | −0,029 [−0,077; +0,011] |
| Numérico | `C0→C5` | +0,101 [0,033; 0,183] | +0,040 [−0,020; 0,113] | −0,061 [−0,097; −0,029] |

Lectura: en el 14b `random_a` no cambia la decisión ni la cobertura de forma
apreciable (`C0` `bal` +0,024 en texto y +0,052 en numérico, ambos IC incluyen
cero; `C4`/`C5` casi idénticos y abstenciones altas ya en la base). En las dos
representaciones baja la tasa de verdaderas (texto 0,707 frente a 0,819 en
`C0`; numérico 0,833 frente a 0,903). Las interacciones de la trayectoria de
coherencia son pequeñas y negativas (≈−0,06 en `C0→C5`): el ejemplar débil
atenúa la subida suave de la base, pero no crea una separación textual−numérica
(la brecha textual−numérica de la trayectoria `C0→C5` es −0,001 en la base y
+0,004 con `random_a`). El patrón de H5 —dependencia de la representación— se
conserva en los dos modelos; el coste del ejemplar débil y el signo del
desplazamiento de la trayectoria dependen del modelo y la representación
(cobertura y decisión en el 7b; tasa de verdaderas y una interacción pequeña en
el 14b). El intervalo textual de `C5` apenas excluye el cero, así que se lee
como señal débil, no como un efecto fuerte.

### 7.5. Comandos de la extensión

```bash
python scripts/run_fewshot_h5_sensitivity.py --phase export --representation text
python scripts/run_fewshot_h5_sensitivity.py --phase generate --representation text --arms random_a
python scripts/run_fewshot_h5_sensitivity.py --phase evaluate --representation text --arms random_a
python scripts/run_fewshot_h5_sensitivity.py --phase export --representation numeric
python scripts/run_fewshot_h5_sensitivity.py --phase generate --representation numeric --arms random_a
python scripts/run_fewshot_h5_sensitivity.py --phase evaluate --representation numeric --arms random_a
```

La generación es reanudable: las ventanas ya respondidas se saltan y los
`timeout` se reintentan; `--arms` acepta una lista separada por comas.

En el servidor el experimento se lanza con el lanzador habitual
(`--experiment fewshot_h5`), una representación por job. Para `qwen3:14b` son
dos generaciones de 360 llamadas (720 en total) y dos evaluaciones:

```bash
~/data/launch_lsi.sh --proc run_ACL.sh --time 12:00:00 -- --proc GENERATE --experiment fewshot_h5 --subject WESAD --model qwen3:14b --representation text
~/data/launch_lsi.sh --proc run_ACL.sh --time 12:00:00 -- --proc GENERATE --experiment fewshot_h5 --subject WESAD --model qwen3:14b --representation numeric
~/data/launch_lsi.sh --proc run_ACL.sh -- --proc EVALUATE --experiment fewshot_h5 --subject WESAD --model qwen3:14b --representation text
~/data/launch_lsi.sh --proc run_ACL.sh -- --proc EVALUATE --experiment fewshot_h5 --subject WESAD --model qwen3:14b --representation numeric
```

En la ejecución local del 7b, una reanudación concurrente duplicó 207 líneas del
brazo numérico; se deduplicaron por `(condición, ventana)` conservando la
última respuesta y el informe se recalculó sobre 360 respuestas únicas. El
`14b` se ejecutó en el servidor con los comandos anteriores (Ollama 0.40.6,
720 llamadas, 0 errores) y sus artefactos están en
`results/output/WESAD/PHASE2/fewshot_h5_sensitivity/qwen3_14b/`.

### 7.6. Sensibilidad reducida de H1 a otros ejemplares (14b, 2026-12-15)

H1 mide el exceso de pérdida de `bal*` respecto a la referencia supervisada en
`C4`/`C5`, no solo el cambio frente a S2–S4. Para comprobar si ese exceso
depende del *few-shot* sin reabrir el corpus primario se ejecutó una extensión
reducida sobre las mismas 120 ventanas de E16/E17:

- **Representación:** numérica, que es la primaria de H1.
- **Condiciones:** `C0_clean`, `C4_total_eda`, `C5_total_both`.
- **Brazos:** `s5_s7`, `random_a` y `random_b` (diagnósticos, igual que en
  E16) frente a S2–S4 publicado. Se generaron los dos brazos que faltaban
  (`s5_s7` y `random_b`) con `--arms`; `random_a` ya estaba en E17.
- **Referencia:** regresión logística LOSO sobre las 19 features sin
  temperatura, evaluada en las mismas 120 ventanas: `C0` 0,885; `C4` 0,889;
  `C5` 0,899. La pérdida de la referencia respecto a `C0` es −0,003 en `C4` y
  −0,014 en `C5` (la muestra estratificada no empeora la referencia).
- **Métrica de H1:** `exceso = (bal(C0)−bal(C)) − (bal_ref(C0)−bal_ref(C))`;
  positivo indica que el brazo pierde más que la referencia. El bloque
  `h1_reduced` del informe guarda la pérdida y el exceso por brazo, y
  `delta_excess_vs_base` la diferencia frente a S2–S4.
- **Ejecución:** `qwen3:14b` en servidor (Ollama 0.40.6, digest `bdbd181c33f2`):
  **720** llamadas nuevas (2 brazos × 3 condiciones × 120 ventanas), 0
  errores; job 17899. El `EVALUATE` posterior (job 17902, 25 s) añade
  `reference` y `h1_reduced` al informe sin llamadas al LLM.

| Brazo | `C0` `bal` | `C4` `bal` | `C5` `bal` | Exceso `C4` | Exceso `C5` | $\Delta$exceso vs base `C4`/`C5` | Abst. `C4`/`C5` |
|---|---:|---:|---:|---:|---:|---:|---:|
| S2–S4 publicado | 0,868 | 0,510 | 0,486 | **0,361** | **0,396** | — | 23/26 |
| `s5_s7` | 0,865 | 0,493 | 0,493 | **0,375** | **0,385** | +0,014 / −0,010 | 22/24 |
| `random_a` | 0,920 | 0,517 | 0,486 | **0,406** | **0,448** | +0,045 / +0,052 | 28/29 |
| `random_b` | 0,861 | 0,493 | 0,486 | **0,372** | **0,389** | +0,010 / −0,007 | 19/22 |

En los tres brazos el exceso de H1 sigue siendo positivo y grande en `C4` y
`C5` (rango 0,371–0,448): el ejemplar débil `random_a` lo aumenta ligeramente
(+0,045/+0,052) y `s5_s7`/`random_b` apenas lo mueven respecto a S2–S4
($|\Delta| \le 0{,}014$). Las interacciones de la trayectoria de `balanced`
frente a S2–S4 tienen intervalos bootstrap por sujeto que incluyen cero en los
seis contrastes (p. ej. `s5_s7` `C4` −0,014 [−0,056; +0,021]; `random_b`
`C5` +0,007 [−0,000; +0,021]), así que no hay evidencia de que el *few-shot*
cambie la caída por degradación; el exceso sobre la referencia se conserva.
Las abstenciones en `C4`/`C5` (19–29 de 120) son coherentes con E17 y no
borran el efecto.

El informe conserva también las métricas H5 de estos brazos; la única
interacción de coherencia que excluye el cero es `s5_s7` en `C4` (+0,049
[+0,007; +0,099]), sin relación con el endpoint de H1 y sin cambiar el
veredicto de H5. Límites: muestra reducida de 120 ventanas, un solo modelo
(`qwen3:14b`), brazos diagnósticos con sujetos de evaluación (no un split
válido) y sin réplica en 7b; el corpus primario, H1/H5, prompt, firma,
condiciones y `config.json` no se tocan. Los comandos de reproducción son los
de §7.5 con `--arms s5_s7,random_b` y `--representation numeric`:

```bash
~/data/launch_lsi.sh --proc run_ACL.sh --time 02:00:00 -- --proc GENERATE --experiment fewshot_h5 --subject WESAD --model qwen3:14b --representation numeric --arms s5_s7,random_b --conditions C0_clean,C4_total_eda,C5_total_both
~/data/launch_lsi.sh --proc run_ACL.sh -- --proc EVALUATE --experiment fewshot_h5 --subject WESAD --model qwen3:14b --representation numeric --conditions C0_clean,C4_total_eda,C5_total_both
```
