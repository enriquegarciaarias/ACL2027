# Sensibilidad del *few-shot* a la elección de sujetos

**Fecha:** 2026-12-12
**Script:** `scripts/run_fewshot_sensitivity.py`
**Informe de estadísticos:** `results/output/WESAD/PHASE2/fewshot_sensitivity/fewshot_exemplar_audit.json`
**Informe del piloto:** `results/output/WESAD/PHASE2/fewshot_sensitivity/qwen2_5_7b/fewshot_report.json`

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
