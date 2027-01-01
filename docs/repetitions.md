# Repeticiones de prompt: varianza de muestreo

**Pregunta.** Si se envía **exactamente el mismo prompt** R veces cambiando solo
la semilla de decodificación, ¿cuánto cambia la respuesta y cuántas repeticiones
hacen falta para que la métrica agregada sea estable?

Este documento declara el diseño **antes** de mirar los resultados del piloto.
Es el paso previo a lanzar un corpus de repeticiones completo: con una muestra
reducida se decide si el efecto existe y qué `R` lo estabiliza, en lugar de
gastar horas de LLM por intuición.

---

## 1. Por qué importa

Tres resultados de la tesis dependen de que la respuesta sea estable:

| Hipótesis | Dependencia |
|---|---|
| **H2a** (confianza) | `qwen2.5:7b` emite solo **dos valores** de confianza (85 y 75) en 703/705 ventanas. Si el valor depende de la semilla, el AUROC de confianza (0,50–0,54) mide ruido de decodificación, no calibración. |
| **H1** (corrección) | Una accuracy de una sola pasada es una muestra de tamaño 1 por ventana. Si la varianza es alta, parte del «coste de la degradación» puede ser varianza y no pérdida de información. |
| **H4** (abstención) | La abstención depende de que el modelo «sepa» que no puede decidir; si la decisión cambia con la semilla, la abstención es un umbral inestable. |

El barrido publicado usa `--seed 42` y una pasada. Las repeticiones no cambian
ese corpus: lo **auditan**.

---

## 2. Diseño

- **Mismo prompt, distintas semillas.** El prompt se construye **una vez** por
  `(ventana, condición)` y se reutiliza en las R repeticiones; solo cambia
  `options.seed`. Si se reconstruyera por repetición, cualquier no
  determinismo de la construcción se confundiría con muestreo.
- **Semillas** `--seed + r` con `r = 0..R-1` (42, 43, …, por defecto). La
  repetición 0 es exactamente la del corpus de una pasada, así que un barrido
  con `--repetitions 10` empieza por la misma muestra que el publicado.
- **Muestra sistemática** (`--sample-windows K`): K ventanas repartidas por todo
  el registro del sujeto. No se usa `--max-windows`, que corta por el principio
  y en WESAD eso son casi todas `baseline` (el protocolo es secuencial). La
  selección **no consulta etiquetas**: es ciega a la clase real.
- **Sujetos de evaluación** (S5–S17 salvo S12); los de desarrollo se bloquean
  salvo `--allow-dev`.
- **Condiciones**: `C0_clean` (referencia) y `C5_total_both` (degradación
  máxima) en el 14b; para el 7b, medido después, solo `C5`, que es donde
  aparece la varianza (en `C0` y `C4` el acuerdo era ≥ 0,98).
- **Sin temperatura** (`--temperature exclude`) y variante **`schmidt`**:
  el diseño primario.
- **Salida aislada**: `{nombre}_rep{R}/{modelo}/`, de modo que el corpus de una
  pasada (el que sostiene las cifras publicadas) no se mezcla nunca.

Cada registro guarda `repetition` y `seed`. Los corpus antiguos, sin el campo,
se leen como repetición 0.

---

## 3. Métricas

La definición operativa de las métricas de corrección (`cov`, `acc`, `acc*`,
`bal`, `bal*`, `F1*`) y su jerarquía está en [`metricas.md`](metricas.md). Aquí
solo se añaden las medidas de estabilidad.

Por condición:

1. **Acuerdo modal por ventana** — fracción de la decisión más frecuente sobre
   las R repeticiones. `1,0` = respuesta determinista; `0,5` con dos clases =
   moneda al aire.
2. **Entropía** de la distribución de decisiones por ventana (bits) y número de
   decisiones distintas.
3. **Dispersión de la confianza** intra-ventana (`sd`, mínimo, máximo, número de
   valores distintos).
4. **Variabilidad de una pasada** — accuracy, balanced, cobertura y abstención
   calculadas con **cada repetición por separado**. Su desviación típica es el
   error de muestreo de un experimento de una sola pasada.
5. **Convergencia** — las mismas métricas con `k = 1..R` repeticiones
   agregadas por **voto mayoritario** (empate → `abstain`).
6. **Extrapolación** — `k` necesario para que `sd` baje de 1, 2 o 3 puntos, con
   la ley `sd_k ≈ sd_1 / sqrt(k)` (cota optimista: supone independencia).
7. **Resolución de la confianza** — valores distintos y AUROC con una pasada
   frente a confianza promediada en R repeticiones.

---

## 4. Regla de decisión (predeclarada)

| Observación en el piloto | Decisión |
|---|---|
| Acuerdo modal **≥ 0,98** en las tres condiciones | El decodificado es prácticamente determinista. **No** se lanza corpus de repeticiones: H2a se cita como límite del modelo (dos valores de confianza), no del muestreo. |
| Acuerdo modal **< 0,90** en C4 o C5 | Hay varianza sustancial. Se fija `R` con la extrapolación a **±2 pp**, con mínimo 5 y máximo 20. |
| Caso intermedio (0,90–0,98) | Se fija `R` con la extrapolación a **±3 pp**, mínimo 3. |
| La confianza promediada sube el AUROC **≥ 0,05** | Las repeticiones se reportan como **intervención sobre H2a**: crean resolución donde el modelo solo emite dos valores. |

El umbral no se mueve después de ver los resultados. Si el piloto cae cerca de
un corte, se declara y se reportan las dos lecturas.

---

## 5. Nota sobre empates y valores pares de `k`

Con `k` par y un modelo cercano al azar, los empates son frecuentes y la regla
conservadora los convierte en `abstain`. La curva de convergencia puede
zigzaguear (k=2 peor que k=1 y k=3). No es un fallo del análisis: dos muestras
en desacuerdo no sostienen una decisión. Por eso se reportan también
**cobertura** y **abstención**, y la comparación de `k` se hace con la curva
completa, no con un punto.

---

## 6. Coste

Llamadas = sujetos × ventanas por sujeto × condiciones × R.

| Fase | Sujetos | Ventanas | Condiciones | R | Llamadas | Tiempo real |
|---|---|---:|---:|---:|---:|---|
| Pre-piloto 14b | 1 (S5) | 12 | 2 (C0, C5) | 5 | 120 | 9 min 51 s |
| Piloto 7b | 3 (S5–S7) | 12 | 1 (C5) | **20** | 720 | 25 min 36 s |

No se ejecutó corpus completo: la regla de decisión lo descarta (§8.6). Si se
quisiera una tasa de inestabilidad con más ventanas, el siguiente paso es
**ampliar sujetos** (S8–S10), no repeticiones: 3 × 12 × 1 × 20 = **720
llamadas**, ~25 min al ritmo medido del piloto (720 en 25 min 36 s).

---

## 7. Reproducción

```bash
# Piloto 7b (servidor; regla 8 de AGENTS.md: lanzador desde ~/data)
~/data/launch_lsi.sh --proc run_ACL.sh --time 02:00:00 -- \
  --proc GENERATE --experiment degradation --subject WESAD \
  --subjects S5,S6,S7 --sample-windows 12 --conditions C5_total_both \
  --decision-mode binary --nonstress-variant schmidt --temperature exclude \
  --repetitions 20 --model qwen2.5:7b

# Pre-piloto 14b
~/data/launch_lsi.sh --proc run_ACL.sh --time 01:00:00 -- \
  --proc GENERATE --experiment degradation --subject WESAD \
  --subjects S5 --sample-windows 12 --conditions C0_clean,C5_total_both \
  --decision-mode binary --nonstress-variant schmidt --temperature exclude \
  --repetitions 5 --model qwen3:14b

# Análisis (en nodo de cálculo: en sirius numpy aborta con SIGILL)
srun --partition=A5000 --gres=gpu:1 --cpus-per-task=8 --mem=16G --time=00:15:00 --pty bash
cd ~/data/proyectos/ACL2027
.venv/bin/python scripts/analyze_repetitions.py \
  --dir results/output/WESAD/PHASE2/degradation_binary_schmidt_notemp_rep20/qwen2_5_7b \
  --output results/output/WESAD/PHASE2/repetitions_rep20_qwen2_5_7b.json
# o, con el despachador: --proc EVALUATE --experiment degradation --repetitions 20
```

Sin `--output-dir` (bandera del script, no del CLI), el barrido escribe en
`degradation_binary_schmidt_notemp_rep{R}/{modelo}/`. Lanzado desde
`scripts/run_degradation_sweep.py` se puede forzar otro destino con
`--output-dir`.

El análisis deduce la tarea y la variante de la procedencia de las respuestas y
descarta las ventanas fuera de la variante (`meditation` en `schmidt`).

### 7.1 Ampliación pendiente en el servidor (S8–S10)

Lo que falta para citar el +0,064 de AUROC con intervalos es **más ventanas, no
más repeticiones**: S8–S10 con la misma muestra sistemática (`--sample-windows
12`, ciega a las etiquetas) y las mismas 20 semillas (42…61). El barrido es
reanudable por `(ventana, condición, repetición)`, así que S5–S7 se omiten solos.

```bash
# 1) Preflight EN NODO DE CÁLCULO (en sirius numpy aborta con SIGILL)
srun --partition=A5000 --gres=gpu:1 --cpus-per-task=8 --mem=16G --time=00:10:00 --pty bash
cd ~/data/proyectos/ACL2027
.venv/bin/python main.py --proc GENERATE --experiment degradation --subject WESAD \
  --model qwen2.5:7b --decision-mode binary --nonstress-variant schmidt \
  --temperature exclude --conditions C5_total_both \
  --subjects S8,S9,S10 --sample-windows 12 --repetitions 20 --dry-run
# → estimated_llm_calls: 720 (3 × 12 × 1 × 20)
exit

# 2) Generación
~/data/launch_lsi.sh --proc run_ACL.sh --time 02:00:00 -- \
  --proc GENERATE --experiment degradation --subject WESAD \
  --model qwen2.5:7b --decision-mode binary --nonstress-variant schmidt \
  --temperature exclude --conditions C5_total_both \
  --subjects S8,S9,S10 --sample-windows 12 --repetitions 20

# 3) Análisis (despachador; resuelve el directorio _rep20 solo)
srun --partition=A5000 --gres=gpu:1 --cpus-per-task=8 --mem=16G --time=00:15:00 --pty bash
cd ~/data/proyectos/ACL2027
.venv/bin/python main.py --proc EVALUATE --experiment degradation --subject WESAD \
  --model qwen2.5:7b --repetitions 20 --decision-mode binary \
  --nonstress-variant schmidt \
  --output results/output/WESAD/PHASE2/repetitions_rep20_qwen2_5_7b.json
```

Al analizar el corpus completo (S5–S10) el informe sale con 6 sujetos; si se
lanza solo la ampliación y el informe se escribe en el mismo `--output`, se
pierde el de S5–S7: usar un `--output` distinto y compararlos, o mover los
`.jsonl` a un directorio que reúna las seis series.

**Guardia de motor (nueva).** Antes de escribir `run_provenance.json`, el
barrido compara `model`, `model_digest` y `ollama_version` con los del corpus
existente; si difieren, **aborta** (código 2) en lugar de reanudar. Motivo: la
caché de reanudación no indexa el motor, y en un experimento de varianza de
muestreo un cambio de build sería indistinguible del ruido que se mide. Solo se
omite con `--allow-engine-change` (explícito, para un caso declarado), también
desde el despachador (`main.py … --allow-engine-change`). Además, un `timeout`
nunca cuenta como respuesta cacheada y el barrido aborta si el modelo no está
instalado. Antes de lanzar, comprobar que el corpus del piloto sigue allí y con
qué motor:

```bash
ls results/output/WESAD/PHASE2/degradation_binary_schmidt_notemp_rep20/qwen2_5_7b/
cat results/output/WESAD/PHASE2/degradation_binary_schmidt_notemp_rep20/qwen2_5_7b/run_provenance.json
```

Si el corpus se copió de otro entorno (p. ej. un piloto local con Ollama
0.30.7), **muévelo o renómbralo** antes de reanudar: mezclar motores no se
puede separar después con los datos.

---

## 8. Resultados

### 8.1 Ejecuciones citables

| Run | Entorno | Diseño | Llamadas | Errores |
|---|---|---|---:|---:|
| Pre-piloto 14b | **servidor** (Ollama 0.40.6) | S5 · C0 + C5 · R=5 | 120 | 0 |
| Piloto 7b | **servidor** (Ollama 0.40.6) | S5–S7 · 12 ventanas · C5 · **R=20** | 720 | 0 |

Los runs locales no se citan: sirvieron para descubrir que el motor importa
(§7.4). 30 ventanas útiles por condición tras descartar `meditation`.

### 8.2 El agregado es estable; la ventana no (7b, C5, R=20)

| Acuerdo modal por ventana | Ventanas |
|---|---:|
| 20/20 (nunca cambia) | **22** (73,3 %) |
| 18/20 | 3 |
| 16/20 | 1 |
| 15/20 | 2 |
| 11/20 | 1 |
| **10/20 (empate)** | **1** |

Lo decisivo no es cuántas cambian, sino **dónde**:

| Clase real | Ventanas | Inestables |
|---|---:|---:|
| baseline | 15 | 4 |
| amusement | 6 | 4 |
| **stress** | **9** | **0** |

**Ninguna ventana de estrés cambió ni una vez en 20 repeticiones**, y las ocho
inestables son `non-stress` que a veces se reclasifican como `stress`. La
inestabilidad es, otra vez, el error del modelo: sobre-reclamar estrés con EDA
destruida.

Una pasada frente al voto mayoritario:

| Métrica | Una pasada (20 valores) | Agregado k=20 |
|---|---|---|
| Accuracy | 0,648 ± 0,043 (rango 0,533–0,700) | 0,690 |
| Balanced | 0,749 ± 0,031 | 0,775 |
| AUROC confianza | 0,761 ± 0,033 | **0,825** |
| Cobertura | 1,000 (0 abstenciones) | 0,967 |

| k | Accuracy | Balanced | sd |
|---:|---|---|---:|
| 1 | 0,648 | 0,749 | 0,043 |
| 3 | 0,661 | 0,758 | 0,025 |
| 5 | 0,667 | 0,762 | 0,019 |
| 10 | 0,676 | 0,766 | 0,011 |
| 20 | 0,690 | 0,775 | — |

Extrapolación: **k ≈ 3 para ±3 pp** y **k ≈ 5 para ±2 pp** sobre esta muestra.
La accuracy sube +4,2 pp al agregar 20 repeticiones (≈1 desviación típica: **no
concluyente**); el AUROC sube +0,064 (≈1,9 desviaciones: **sugerente**).

#### 8.2.1 Ampliación a 6 sujetos (A1, 2026-11-29): el signo se sostiene, el tamaño se reduce a la mitad

Job **16737** (`qwen2.5:7b`, `C5_total_both`, S8–S10 añadidos a S5–S7,
`--sample-windows 12 --repetitions 20`, commit `65008aa`, Ollama 0.40.6, digest
`845dbda0…`): **720 llamadas, 0 errores, 25 min 42 s**. El job recorrió solo
S8–S10 (S5–S7 no estaban en `--subjects`, así que sus tres ficheros quedaron
intactos) y el informe los reúne todos: pasa de 30 a **60 ventanas de la
variante** (72 en total, 12 de `meditation` descartadas).

| Métrica | Una pasada (20 valores) | Agregado k=20 |
|---|---|---|
| Accuracy | 0,667 ± 0,032 | 0,695 |
| Balanced | 0,701 ± 0,019 | 0,718 |
| AUROC confianza | 0,703 | **0,735** |
| Cobertura | 1,000 (0 abstenciones) | 0,983 |

- **Δ AUROC al promediar: +0,032 [0,002; 0,068]**, IC 95 % por sujeto (6 sujetos,
  2.000 remuestreos): **el signo replica y el IC excluye 0**, pero el efecto es
  **la mitad** del +0,064 del piloto de 3 sujetos y el extremo inferior roza el
  cero (0,002). Se cita como **efecto pequeño con 6 sujetos**, no como el
  «+0,064 (≈1,9 sd)» del piloto.
- **Acuerdo modal 0,955** (80 % de ventanas deterministas, entropía 0,140 bits,
  sd intra de confianza 0,31, confianza constante en 90 %). Por debajo del 0,98
  del criterio de parada: la auditoría de ventana sigue en la **banda
  intermedia**, igual que con 3 sujetos (0,935), y sigue necesitando k ≈ 20 para
  describir una ventana.
- Una ventana de las 60 empata a 10/10 (cobertura 0,983 en k=20), el mismo caso
  que §8.3 documentó con 3 sujetos.
- **`k(2pp) = 3`**: sobre este brazo el `R = 3` predeclarado basta, coherente con
  lo que A2 va a verificar a escala completa; `k(3pp) = 2` y `k(1pp) = 11`.
- Sin respuestas inválidas ni abstenciones en las 720 llamadas: con
  `qwen2.5:7b` el formato no es volátil, como en la Fase C de PhysioNet.

Lo que cambia respecto al piloto **no es la dirección sino el nivel**: en 3
sujetos el AUROC de una pasada era 0,761 y en 6 es 0,703 (S8–S10 es una muestra
más difícil), y la ganancia al promediar cae de +0,064 a +0,032. Con 6 clústeres
el intervalo es grueso; el dato sostiene «promediar ayuda poco y de forma
positiva», no «promediar arregla la confianza» (la confianza sigue tomando 2
valores en una pasada y 4 al promediar 20).

**Qué mide exactamente ese AUROC.** Con dos valores de confianza (85 y 75) y
`p_positiva = conf` si predice `stress` e `1 − conf` si predice `non-stress`, el
AUROC de `evaluate_binary_records` es una función de la matriz de confusión
(0,703 frente a balanced 0,701: prácticamente lo mismo). **No** es el ranking de
aciertos de H2a (`auroc_from_scores` sobre la corrección), aunque el nombre se
parezca. Por tanto el +0,032 mide la **ganancia de agregación de la decisión**;
la pieza que sostiene «repetir no arregla la confianza» es la otra cara del
mismo informe: la confianza vale **85 ± 0,0 en el 90 % de las ventanas** y solo
toma 2 valores distintos en una pasada. Promediar 20 repeticiones la convierte
en 4 valores, que es resolución **creada por el promedio**, no información nueva
del modelo.

#### 8.2.2 A2: a escala completa el agregado no depende de las réplicas (2026-11-29)

Job **16739** (`qwen2.5:7b`, numérico, `C5_total_both`, 12 sujetos de
evaluación, todas las ventanas, `--repetitions 3`, semillas 42–44): **1.701
llamadas, 0 errores**. El informe reúne 1.701 registros, descarta 429 (143
ventanas de `meditation` × 3) y evalúa **424 ventanas completas**.

| Métrica | Una pasada | Agregado k=3 |
|---|---|---|
| Accuracy | 0,676 ± 0,001 | 0,677 |
| Balanced | 0,718 ± 0,003 | 0,720 |
| AUROC | 0,729 | 0,750 |
| Cobertura | 1,000 (0 abstenciones) | 1,000 |

- **Δ AUROC: +0,021 [0,007; 0,036]** con **12 sujetos** (2.000 remuestreos). Es
  el intervalo más estrecho de los tres brazos y **excluye 0 con margen**.
- **Acuerdo modal 0,976** (92,9 % de ventanas deterministas; 30 de 424 cambian
  una sola vez de 3), entropía 0,065 bits, confianza constante en 89,6 %, **sin
  respuestas inválidas**.
- **`k(2pp) = 1`**: la desviación de la accuracy entre pasadas es **0,001**
  (±0,1 pp), así que una sola pasada ya sobra para el agregado.

**Cierra por la parte de la regla que protege al agregado, no por el acuerdo
modal, y la desviación se declara en vez de reescribir la regla.** §9.12 pedía
`acuerdo ≥ 0,98` **y** `k(2pp) ≤ 3`; A2 da 0,976 y 1.

- El umbral 0,98 se fijó sobre auditorías de **R=20** (§4). Con `R = 3`, una
  ventana que cambia una vez tiene acuerdo 2/3, así que el acuerdo modal **no es
  comparable entre valores de R** (mismo fenómeno en A1: 0,935 con R=20 y 3
  sujetos, 0,955 con 6). La cantidad comparable es la probabilidad de cambio por
  sorteo: `p = 1 − (1 − 0,071)^{1/3} = 0,024` a partir de las 30/424 ventanas con
  algún cambio. Esa `p` proyectada a R=20 daría ~39 % de ventanas con algún
  cambio, del orden del 20–27 % observado en las muestras de 3–6 sujetos.
- **No se escala A2**: el objetivo de la regla era que el agregado no dependiera
  del muestreo, y eso está medido con creces (`sd1` = 0,001, `k≈1` para ±1 pp).
  Añadir réplicas no movería ninguna cifra citada.

**Progresión del efecto (la cifra que se cita):**

| Muestra | Ventanas | Δ AUROC al promediar |
|---|---:|---|
| 3 sujetos (piloto) | 30 | +0,064 (≈1,9 sd, sin IC) |
| 6 sujetos (A1) | 60 | +0,032 [0,002; 0,068] |
| 12 sujetos (A2) | 424 | **+0,021 [0,007; 0,036]** |

El signo se sostiene en las tres y el tamaño **cae al crecer la muestra**:
promediar repeticiones mejora el agregado de forma pequeña y estable, no lo
arregla. Con 12 sujetos el intervalo es estrecho y excluye 0, así que la
afirmación citable es la última fila.

**El `k` par no es una mejora.** Con k=2 la accuracy aparente sube a 0,686 y la
cobertura cae a 0,953: los empates 2/2 se vuelven `abstain` y desaparecen las
ventanas difíciles. Es el artefacto que §5 ya advirtió; la progresión se lee con
`k` impar.

#### 8.2.3 A3: el 14b es determinista y su confianza sí informa (2026-11-29)

Job de `qwen3:14b` numérico `C5`, S5–S7, `--sample-windows 12 --repetitions 20`
(job de la Fase A, 720 llamadas, 0 inválidas): 30 ventanas de la variante.

| | |
|---|---|
| Acuerdo modal | **1,000** (100 % deterministas, entropía 0) |
| Decisiones | **27 `non-stress` + 3 abstenciones** (las mismas 3 en las 20 semillas) |
| Una pasada | acc 0,778 · **balanced 0,500** · cobertura 0,900 |
| Confianza | **7 valores distintos** en una pasada (solo 33 % de ventanas con confianza constante, sd intra 1,30) → 15 al promediar 20 |
| Δ AUROC | **+0,125 [0,000; 0,256]** (3 sujetos) · **incluye 0** |

- **La decisión no tiene varianza que promediar**: 1,000 de acuerdo en 20
  semillas. Confirma el piloto de R=5 (§8.4) con otra condición.
- **Pero el modelo es un clasificador nulo**: TP=0, FN=6, TN=21, balanced 0,500
  exacto. Nunca dice `stress` en C5, como ya documentó §29 para el 14b con la EDA
  a cero.
- **La única información está en la confianza**: con todas las predicciones en
  `non-stress`, el AUROC de `evaluate_binary_records` mide si el modelo está
  **menos seguro en las ventanas de estrés**, y lo está (0,740 → 0,865 al
  promediar). Es el único brazo del proyecto donde la confianza ordena algo real
  — y es justo el que no actúa sobre ella.
- **No se cita como efecto**: +0,125 con 3 sujetos da un IC que incluye 0. Queda
  como indicio, coherente con A1/A2 (el efecto existe, es pequeño y necesita n).

#### 8.2.4 A4: el brazo textual es el más determinista y el más degenerado (2026-11-29)

Job **16757** (`qwen2.5:7b` texto, 12 sujetos, 424 ventanas, `--repetitions 3`;
1.701 llamadas, 55 min 28 s, `COMPLETED 0:0`).

| | |
|---|---|
| Acuerdo modal | **0,990** (97,6 % deterministas, 98,5 % de ventanas con confianza constante) |
| Decisiones (rep 0) | **407 `stress` / 17 `non-stress`** → TP=126, FP=261, TN=14, FN=1 |
| Una pasada | acc 0,350 ± 0,010 · **balanced 0,523** · cobertura 0,999 |
| Inválidas | **89 (5,2 %)**, 22 por pasada; **12 ventanas sin respuesta usable** en las 3 repeticiones |
| Δ AUROC | **+0,009 [−0,005; 0,031]** · **incluye 0** |

- **No hay varianza de muestreo**: es el brazo más determinista del proyecto
  (0,990, por encima de A2 con 0,976 y de A1 con 0,955). Lo que hay es un
  **clasificador degenerado**: dice `stress` en el 96 % de las ventanas y acierta
  como el azar (balanced 0,523).
- **Estable y equivocado** es la misma firma que `llama3.1:8b` en DREAMT (§19 de
  `piloto_dreamt.md`): la estabilidad de una respuesta degenerada no es calidad.
- **El formato sí es volátil aquí**: 89 inválidas en 1.701 llamadas (5,2 %)
  frente a **0** en el numérico, con 12 ventanas que no producen ninguna
  respuesta usable. Es la única dimensión donde el texto introduce varianza, y
  no es de decisión sino de formato.
- **Δ nulo**: promediar 3 repeticiones no mejora nada (+0,009, IC con 0).

**Corrección asociada.** Al analizar A4 se destaparon dos defectos del contraste
H3 publicado (§5.7 de `resultados_jerarquia.md`): el brazo textual se evaluaba
sobre 567 ventanas (con `meditation`) y el corpus tenía 1.115 duplicados. Con
ambos corregidos, el 7b textual pasa de 0,762/0,252 a **0,835/0,323** y el efecto
de la degradación (−0,512 frente a −0,226) **no cambia**.

#### 8.2.5 Resumen de la Fase A (4.842 llamadas)

| Brazo | Modelo · vista | Ventanas | `R` | Acuerdo | Δ AUROC al promediar |
|---|---|---|---:|---:|---|
| A1 | 7b · numérico | 60 | 20 | 0,955 | +0,032 [0,002; 0,068] |
| A2 | 7b · numérico | 424 | 3 | 0,976 | **+0,021 [0,007; 0,036]** |
| A3 | 14b · numérico | 30 | 20 | **1,000** | +0,125 [0,000; 0,256] |
| A4 | 7b · texto | 424 | 3 | **0,990** | +0,009 [−0,005; 0,031] |

- La cifra citable del efecto de promediar en el brazo numérico es **+0,021
  [0,007; 0,036]** (A2, 12 sujetos); el +0,064 del piloto era de 3 sujetos.
- **Promediar no arregla la confianza**: en A1/A2/A4 mejora el agregado ≤ 0,032 y
  en A4 es nulo; la confianza sigue siendo constante en el 90–98 % de las
  ventanas. Solo en A3 informa, y ahí no cambia ninguna decisión.
- **Repetir no añade valor al agregado** (`k(2pp)` = 1–3), pero sí para describir
  una ventana (k ≈ 20) y para medir la **volatilidad del formato** (A4).

#### 8.2.6 A5–A6: las dos celdas nuevas (2026-12-08)

La extensión cubre las dos celdas del factorial que no tenían repeticiones:
`qwen3:8b` y `qwen2.5:14b`, numérico, `C5_total_both`, 12 sujetos de evaluación,
424 ventanas y `R=3` (semillas 42–44). Cada brazo son **1.701 llamadas**; el
primero no tuvo errores y el segundo, **2 inválidas** (una en S10 y otra en S11,
que se cuentan como inválidas y no obligan a relanzar).

| Brazo | Modelo | Acuerdo | Deterministas | `k(2pp)` | Cobertura | Inválidas | `bal*` | Δ AUROC |
|---|---|---:|---:|---:|---:|---:|---:|---|
| A5 | `qwen3:8b` | 0,983 | 94,8 % | 1 | 1,000 | 0 | 0,426 | +0,0018 [−0,0086; +0,0150] |
| A6 | `qwen2.5:14b` | 0,999 | 99,8 % | 1 | 0,9992 | 2 | 0,504 | +0,0061 [−0,0023; +0,0219] |

- **Las dos cierran** por la regla de §9.1/§4: acuerdo ≥ 0,98 y `k(2pp)=1`.
  El `qwen3:8b` está justo por encima del umbral (0,9827), pero no baja de él;
  no se amplía a `R=5`.
- El Δ AUROC incluye 0 en los dos brazos: promediar tres repeticiones no mejora
  el orden. La estabilidad es de la decisión, no del acierto.
- El rendimiento es bajo (`bal*` 0,426 y 0,504): es la condición degradada, no
  un problema de muestreo. El `qwen2.5:14b` queda en el azar y el `qwen3:8b` por
  debajo; la repetición solo descarta que eso sea ruido de semilla.
- La confianza de estas celdas es aún más degenerada que la del 7b: constante
  en el 70,8 % y el 98,3 % de las ventanas. No se usó para recalcular la AUROC
  de confianza de H2a; refuerza la lectura de que el número no codifica la
  incertidumbre, no añade una conclusión nueva.

### 8.3 El caso que decide la interpretación

| Ventana | Clase real | Reparto (20) | Confianza |
|---|---|---|---|
| `win_f87d0217` | baseline | **10 `non-stress` / 10 `stress`** | **85,0 ± 0,0** |
| `win_25ab1b5e` | amusement | 11 / 9 | 82,0 ± 4,6 |
| `win_03ce68c4` | amusement | 15 / 5 | 85,0 ± 0,0 |
| `win_97be8f9f` | amusement | 15 / 5 | 85,0 ± 0,0 |
| `win_df16c22a` | baseline | 16 / 4 (hacia stress) | 84,5 ± 2,2 |
| `win_f5602f53` | baseline | 18 / 2 | 85,0 ± 0,0 |
| `win_8259b39e` | amusement | 18 / 2 | 84,0 ± 3,0 |
| `win_aefe7971` | baseline | 18 / 2 | 85,0 ± 0,0 |

Una ventana sale **exactamente 10 a 10** entre dos clases y el modelo declara
**confianza 85 en las veinte repeticiones, sin una sola variación**. No es que
la confianza esté mal calibrada: es que **no codifica la incertidumbre**. La
incertidumbre está en el muestreo, no en el número.

Y eso no se arregla repitiendo. Repetir **revela** la indecidibilidad; no la
resuelve. Es la diferencia entre un indicador de calidad calculado desde fuera
(la repetición, el SQI, la compuerta) y una señal que el modelo emite.

### 8.4 `qwen3:14b`: determinista en la decisión, graduado en la confianza (R=5)

S5, C0 + C5, 10 ventanas por condición:

| Condición | Acuerdo modal | Deterministas | sd(conf) intra | Valores distintos | Acc | Balanced |
|---|---:|---:|---:|---:|---:|---:|
| `C0_clean` | **1,000** | 100 % | 0,64 | 5 | 0,900 | 0,929 |
| `C5_total_both` | **1,000** | 100 % | 0,20 | 3 | 1,000 | 0,500 |

Ni una decisión cambió entre semillas. La varianza está toda en la confianza,
que además ya es graduada (75/85/90/95/50): promediar reduce ruido, no aporta
resolución.

| | `qwen2.5:7b` | `qwen3:14b` |
|---|---|---|
| Decisión entre semillas | varía (8/30 en C5) | **no varía** |
| Confianza entre semillas | fija (85 / 50) | **varía** |
| Abstención en C5 | 0 % | 30 % |
| Accuracy / balanced en C5 | 0,648 / 0,749 | **1,000 / 0,500** |

Cada modelo tiene un grado de libertad y es el contrario del otro. Y la trampa
de la accuracy del 14b (1,000 con balanced 0,500 y cobertura 0,70) es
**determinista**: no es una casualidad de semilla.

### 8.5 Qué se puede afirmar

1. **H1 no es un artefacto de semilla.** El agregado se mueve ±4,3 pp en 30
   ventanas y las 9 ventanas de estrés no cambian nunca; escalado al corpus
   completo (424) queda del orden de **±1 pp**, muy por debajo de la
   incertidumbre por sujeto.
2. **H2a: la confianza no mide evidencia.** El caso 10/10 con 85 ± 0,0 lo
   demuestra sin estadística. Agregar repeticiones mejora el AUROC +0,064
   (sugerente, ~1,9 sd), pero eso es una propiedad del *promedio*, no del
   modelo.
3. **La abstención no es la vía:** el 7b no se abstiene nunca (0/30, cobertura
   1,000) ni cuando la respuesta es 50/50.
4. **Para cifras agregadas basta k=3** (regla predeclarada). Para describir una
   ventana hace falta k≈20, y aun así una ventana 50/50 no tiene respuesta
   estable que reportar.

### 8.6 Regla de decisión aplicada

| Condición | Acuerdo modal (R=5/R=20) | Banda | Decisión |
|---|---:|---|---|
| 7b `C0_clean` | 0,993 | ≥ 0,98 | determinista |
| 7b `C4_total_eda` | 0,987 | ≥ 0,98 | determinista |
| 7b `C5_total_both` | 0,935 | 0,90–0,98 | intermedia → **R = 3** para el agregado |
| 14b `C0_clean` | 1,000 | ≥ 0,98 | determinista |
| 14b `C5_total_both` | 1,000 | ≥ 0,98 | determinista |

### 8.7 Límites

- **30 ventanas y 3 sujetos** en la condición inestable: suficiente para
  demostrar que la inestabilidad existe y dónde está, insuficiente para fijar
  su tasa con precisión. El +0,064 de AUROC necesita más ventanas para citarse.
- El 14b se midió en **un sujeto y dos condiciones**.
- **Dependencia del motor** (§7.4): los números son de Ollama 0.40.6 con el
  digest registrado en `run_provenance.json`. Otro build no es comparable.
- Solo se auditó la representación **numérica** y la condición C5 del 7b.

### 8.8 Fallos corregidos por el camino

- `"direction": "slight increase"` invalidaba la respuesta: añadido
  `_normalize_direction` (slight, sharply, markedly, somewhat…), con tests.
- El corpus no registraba la versión de Ollama ni el digest del modelo:
  añadidos `ollama_run_provenance()` y `run_provenance.json`.

---

## 9. Plan completo pendiente (estado guardado, 2026-11-26)

Esta sección fija **qué falta, con qué `R`, en qué brazos y a qué coste**, para
que la campaña pueda lanzarse más tarde sin volver a deducir el diseño. No se ha
ejecutado nada de lo que sigue salvo lo indicado como «hecho».

### 9.1 `R` ya está determinado (y por objetivo)

La regla del §4 está congelada y aplicada en §8.6. No hay un único `R`: depende
de para qué se use la repetición.

| Objetivo | `R` | Fundamento |
|---|---:|---|
| **Cifra agregada** (accuracy, balanced, cobertura, abstención) | **3** | Banda intermedia (acuerdo 0,935 en 7b `C5`): extrapolación a ±3 pp, mínimo 3. Verificado en el piloto: `sd` 0,043 → 0,025 con k=3. |
| **Describir una ventana** (¿esta ventana es indecidible?) | **≈20** | La ventana 10/10 sigue 10/10; con menos `k` el empate no se ve. Y aun con 20 no hay respuesta estable que reportar. |
| **Brazos deterministas** (acuerdo ≥ 0,98) | **1** (auditoría puntual) | 14b `C0`/`C5` y 7b `C0`/`C4`: la decisión no cambió ni una vez. Repetir no aporta; una confirmación basta. |
| **Intervención sobre H2a** (¿promediar crea resolución?) | 20 | El +0,064 de AUROC de confianza es del promedio; con k=3 no es medible. |

Si en la ampliación el acuerdo de un brazo cae por debajo de 0,98, se aplica la
misma regla sin cambiarla (esto ya está predeclarado, no se decide después).

### 9.2 Lo que se va a repetir y lo que no

**No** se repiten todos los datasets × todos los modelos. Se repite donde la
varianza puede cambiar una conclusión:

| Se repite | No se repite | Motivo |
|---|---|---|
| WESAD numérico 7b `C5` (único brazo con acuerdo < 0,98) | 7b `C0`/`C4`, 14b (deterministas) | Nada que medir; el corpus de una pasada ya lo demuestra. |
| WESAD **texto** (nunca auditado; 155 inválidas de formato en 7b) | WESAD muñeca/BVP (no está en la vista LLM) | El brazo textual puede tener otra varianza y otra tasa de inválidas. |
| DREAMT `C5` y **`C3` de `medgemma`** (detección parcial 0,200 [0,167;0,235]) | DREAMT `C0`/`NC_absent` (0 % / 100 % deterministas) | Hay un hallazgo nuevo cuya estabilidad no se ha comprobado. |
| PhysioNet (se re-ejecuta en el servidor de todos modos) | K-EmoCon (exploratorio, referencia ≈ azar) | Se aprovecha el mismo job; K-EmoCon no sostiene ninguna conclusión. |

### 9.3 Matriz y coste

Ritmos medidos: 7b ≈ 2,1 s/llamada; 14b ≈ 4,9 s; DREAMT ≈ 2,1 s; PhysioNet
`qwen2.5:7b` ≈ 1,5 s.

**Fase A — WESAD, sin código nuevo** (el barrido ya soporta todo):

| # | Brazo | Sujetos | Ventanas | `R` | Llamadas | Tiempo | Para qué |
|---|---|---|---:|---:|---:|---:|---|
| A1 | 7b numérico `C5` | S8–S10 | 12/sujeto | 20 | 720 | ~25 min | Ampliar la auditoría de ventana a 6 sujetos; citar el +0,064 de AUROC. |
| A2 | 7b numérico `C5` | 12 eval | **todas (567)** | 3 | 1.701 | ~1 h | Verificar a escala completa el `R=3` predeclarado. |
| A3 | 14b numérico `C5` | S5–S7 | 12/sujeto | 20 | 720 | ~1 h | ¿La **dispersión** de confianza predice errores mejor que su nivel? (único modelo con confianza graduada). |
| A4 | 7b texto `C5` | 12 eval | todas (567) | 3 | 1.701 | ~1 h | Varianza del brazo textual y estabilidad de las inválidas de formato. |

Total Fase A ≈ **4.842 llamadas**, ~3,5 h. A2/A4 admiten un atajo declarado:
copiar los registros de la repetición 0 desde el corpus base (mismo prompt y
semilla 42) ahorra 567 llamadas por brazo; si se hace, se anota en el informe y
se verifica con `scripts/verify_corpus_rebuild.py`.

La extensión posterior a las dos celdas nuevas (A5–A6) añade **3.402 llamadas**
(1.701 por brazo); el total de la campaña WESAD con repeticiones es **8.244**.

**Fase B — DREAMT, ya implementado** (`scripts/run_p4_dreamt.py --repetitions R`;
mismo diseño que el barrido: prompt construido una vez en `prepare`, semillas
`--seed + r`, reanudación por `(ventana, condición, rep)`, salida aislada
`responses_rep{R}/`, guardia de motor y procedencia con `repetitions`/`seeds`):

| # | Brazo | Condición | Sujetos | Ventanas | `R` | Llamadas | Tiempo |
|---|---|---|---|---:|---:|---:|---:|
| B1 | `qwen2.5:7b` numérico | `C1_absent_eda` | 12 escala | 480 | 3 | 1.440 | ~50 min |
| B2 | `qwen2.5:7b` texto | `C1_absent_eda` | 12 escala | 480 | 3 | 1.440 | ~50 min |
| B3 | `medgemma:4b` numérico | `C3_absent_hrv` | 12 escala | 480 | 3 | 1.440 | ~1,5 h |

Condiciones elegidas por **poder mover una conclusión**, no por ser las más
duras: `C1` es donde el brazo numérico se retira 0,294 y el textual 0,996 (la
diferencia de representación que sostiene H3/H4), y `C3` es donde `medgemma`
detecta el bloque cardíaco ausente (0,200) y nadie lo ha replicado. `C4` y
`NC_absent` quedan fuera: los tres modelos se abstienen al 100 %, y una
condición determinista no necesita réplicas. (El plan del 2026-11-26 citaba «C5»
para DREAMT; esa condición **no existe** en esta tarea: su matriz es C0–C4 +
`NC_absent`.)

**Ampliación aprobada el 2027-01-01 (pendiente de servidor).** Además de B1–B3
(cerrados con nota), se ejecutan tres celdas frontera con R=3 (semillas 42–44):
`qwen2.5:7b` numérico en `C2_degenerate_eda` y `C3_absent_hrv` (2.880 llamadas
≈ 1 h) y `llama3.1:8b` numérico en `C1_absent_eda` (1.440 ≈ 34 min); la cuarta
es opcional, `llama3.1:8b` textual en `C4_absent_core` (1.440 ≈ 34 min). La rep
0 del job de `qwen2.5:7b` da además el contraste entre jobs frente al corpus
publicado. Se leen como sensibilidad (§9.3, acuerdo modal y dispersión), no
modifican el corpus publicado ni crean métricas nuevas; comandos y contexto en
[`escala_dreamt.md`](escala_dreamt.md) §5.2.

**Fase C — PhysioNet, ya implementado** (`scripts/run_p3_physionet.py
--repetitions R`, ficheros `physionet2017[_tag]_rep{R}.*`; 400 registros × 3 =
1.200 llamadas, 800 nuevas sobre la pasada base). El reparto por registro (no
por llamada) garantiza que un registro conserve sus tres réplicas aunque se use
`--max-records`. **Ejecutada** (job 16728): 1.209 llamadas (403 registros × 3,
el reparto incluye los 3 de desarrollo), **0 inválidas**, 48 min 58 s, muy por
encima de los ~20 min estimados (≈2,4 s/llamada frente a 1,5).

Coste total de las tres fases ≈ **9.300 llamadas**, ~6–7 h de GPU. Orden
sugerido: A1 → A2 → B3 → A3 → A4 → B1/B2 → C. Criterio de parada por brazo: si
el acuerdo modal sale ≥ 0,98 en la ampliación, el brazo se cierra con una nota
(no se escala a más sujetos).

### 9.4 Prerrequisitos y estado

- [x] Guardia de identidad del motor en el barrido (`engine_conflicts`,
  `--allow-engine-change`).
- [x] Procedencia (`run_provenance.json`), `timeout` no cacheado, aborto si el
  modelo falta, salida `_rep{R}` aislada y análisis en el despachador.
- [x] Corpus del piloto en el servidor: 7b (S5–S7, `C5`, R=20; 720) y 14b (S5,
  `C0`+`C5`, R=5; 120). En local solo el informe.
- [x] Fase B: `--repetitions` en `run_p4_dreamt.py` y análisis externo
  (`scripts/analyze_repetitions_external.py`, 2026-11-28).
- [x] Fase C: `--repetitions` en `run_p3_physionet.py` (mismo analizador) y
  guardia de motor que **aborta** en vez de avisar.
- [x] **B1 ejecutado** (2026-11-28): `qwen2.5:7b` numérico `C1_absent_eda`, R=3
  (semillas 42–44), 1.440 llamadas en 17 min 34 s, 2 inválidas (0,14 %).
  `acuerdo 0,988`, `sd1` de accuracy **0,001**, `cov1` 0,115 → abstención
  **0,885** frente a **0,879** [0,852; 0,908] de la pasada única y `acc*`
  implícito **0,052** (publicado 0,052 [0,035; 0,073]), `k(2pp)=1`.
  **Brazo cerrado con nota** por el criterio de parada (acuerdo ≥ 0,98): `C1`
  numérico es determinista bajo tres semillas y no se escala.
- [x] **B2 ejecutado** (2026-11-28): `qwen2.5:7b` texto `C1_absent_eda`, R=3,
  1.440 llamadas en 12 min 49 s, **0 inválidas**; acuerdo modal **1,000**,
  `cov1` **0,000** (abstención 1,000, como la publicada) → brazo cerrado con
  nota. Detalle en §9.7.
- [x] **B3 generado y analizado** (jobs 16720 y 16722, 2026-11-28):
  `medgemma:4b` numérico `C3_absent_hrv`, R=3, **1.440 llamadas en 1 h 36**,
  **743 inválidas (51,6 %)**, 262 recuperadas con `--recovery`. El acuerdo
  impreso primero (0,890) era un artefacto de promediar las ventanas sin
  respuesta como acuerdo 0; con el analizador corregido el brazo da
  **acuerdo 0,987** sobre las 433 ventanas que responden, **0 cambios de
  etiqueta** y 14 ventanas que oscilan entre decidir y abstenerse →
  **cerrado con nota** (0,987 ≥ 0,98). Desglose: 59 decidida estable, 122
  abstención estable, 14 decide↔abstiene, 238 con fallo de formato parcial y 47
  nunca responden. Detalle en §9.9, §9.10 y §9.10.1.
  (El primer intento, job 16719, abortó en la guardia de motor porque la
  procedencia de DREAMT era un fichero por cohorte: ver §9.8.)
- [x] **Fase C ejecutada y cerrada con nota** (jobs 16728 y 16729, 2026-11-28):
  `qwen2.5:7b` numérico `C0_eval`, R=3, **1.209 llamadas en 48 min 58 s**,
  **0 inválidas**. `acuerdo` **1,000**, `acc1` 0,241, `sd1` **0,001**, `cov1`
  0,998, `invál` 0,002, `k(2pp)=1`; desglose `decidida_estable` 0,995 · `formato`
  0,005 · `sin_uso` 0,000. Control de la rep 0 contra la pasada `srv` (otro
  job): **403 comparables · prompt idéntico 1,000 (403) · mismo estado 0,998 ·
  estado+decisión 0,998 · misma decisión (usables) 1,000 (402)**; intra-corpus
  1,000 (403); `procedencia: motor y configuración idénticos`; veredicto
  **`reproduced`**. Es la primera vez que el control sale `reproduced`, pero **no
  refuta el residuo de §9.11.3**: el modelo emite `normal` en las 402 respuestas
  usables de las dos corporas, así que con una sola etiqueta el acuerdo es alto
  por construcción. Lo que sí establece es que **el formato no es volátil con
  `qwen2.5:7b`** (0,002 de inválidas frente a 0,334–0,496 de `medgemma`/`C3`),
  es decir, que la volatilidad del formato es del **modelo** y no de la tarea.
  El residuo entre jobs sigue medido solo en `medgemma:4b`/`C3`; ver §9.11.4.

- [x] Control de reproducibilidad rep 0 ↔ corpus publicado, dentro del
  analizador (`base_comparison`): compara `(estado, decisión)` registro a
  registro con la misma semilla. **La primera lectura (0,356 / 0,329) era un
  bug de la clave** (faltaba la representación: el fichero textual tapaba al
  numérico), corregido el 2026-11-28. Con la clave arreglada el job 16723 da
  **0,700 de estado y 0,662 de decisión**: el contraste se amplió con huella del
  prompt, decisión solo sobre pares usables, control intra-corpus y diff de
  procedencia, y emite un veredicto. Ver §9.11 y §9.11.1.
- [x] **Control de B3 leído** (job 16724, 16 s, sin LLM): veredicto
  **`format_volatile`** — prompt **idéntico 1,000** (480), estado base 0,700 vs
  intra-corpus 0,725, decisión sobre usables **1,000 intra-corpus (170)** y
  **0,884 entre corporas (181)**. La entrada no cambió y la decisión es
  determinista entre semillas: lo aleatorio es *haber* de respuesta usable. El
  brazo se cita con cobertura. Detalle en §9.11.2.
- [x] Probar si el residuo 0,884 es **entre jobs**: el corpus está generado
  (job 16725, `responses_rep2/medgemma_4b/S008.numeric.jsonl`, 80 llamadas
  porque `--max-windows` se perdía) y **medido** (jobs 16726 y 16727, 16 s). El
  payload es idéntico (`prompt 1.000`), el motor y la configuración registrados
  también, y la decisión coincide **1,000 dentro del job** (11 pares) frente a
  **0,900 entre jobs** (9/10), en línea con el 0,884 de B3 (21/181). El primer
  intento publicó 0,675/0,550/0,900 con una base mal elegida (no filtraba por
  repetición: comparaba la semilla 42 con la 44); corregido, el veredicto es el
  mismo. §9.11.3.
- [ ] Repetir B3 con R mayor: **no**, cerrado con nota (acuerdo 0,987, 0
  etiquetas inestables; el límite es la tasa de formato, no el muestreo).
- [x] **A1 ejecutado** (job 16737, 2026-11-29, 720 llamadas en 25 min 42 s, 0
  errores, Ollama 0.40.6): Δ AUROC al promediar **+0,032 [0,002; 0,068]** con 6
  sujetos, que **cumple el criterio pre-registrado** (IC excluye 0 y signo
  positivo) → **A1 cierra**. Acuerdo modal 0,955 (banda intermedia) y
  `k(2pp) = 3`. El +0,064 del piloto pasa a «efecto pequeño, la mitad del piloto
  de 3 sujetos». §8.2.1.
- [x] **A2 ejecutado** (job 16739, 2026-11-29, 1.701 llamadas, 0 errores): Δ
  AUROC **+0,021 [0,007; 0,036]** con 12 sujetos y 424 ventanas, `sd1` = 0,001,
  `k(2pp)=1`, acuerdo modal 0,976 (con R=3 el máximo es 2/3 por ventana que
  cambia). **Cierra por el agregado con desviación declarada** en el criterio de
  acuerdo modal, que se calibró con R=20. §8.2.2.
- [x] **A3 y A4 analizados** (2026-11-29, en local sobre el corpus copiado del
  servidor). A3: `qwen3:14b`, acuerdo **1,000**, 27/27 `non-stress` (balanced
  0,500, clasificador nulo) y Δ +0,125 [0; 0,256] no citable con 3 sujetos; es
  el único brazo con confianza graduada (7 valores). A4: texto 7b, acuerdo
  **0,990** (el más determinista) con balanced 0,523 (el más degenerado),
  407/424 `stress`, 89 inválidas (5,2 %) y Δ +0,009 [−0,005; 0,031] nulo. §8.2.3
  y §8.2.4; resumen en §8.2.5.
- [x] Recálculo de la columna textual del **14b** en el contraste H3 (2026-11-29,
   en local sobre su corpus): 0,889 en `C0` y 0,928 en `C5` con cobertura 0,425;
   en `acc*` el efecto de la degradación es −0,493 texto frente a −0,219
   numérico, la misma relación que en el 7b.

### 9.5 Qué NO se puede afirmar con el plan actual

- La varianza de la **representación textual** en WESAD (no auditada). En DREAMT
  están cerrados los tres brazos B (B1 numérico, B2 texto y B3 `medgemma`) y en
  PhysioNet la Fase C (numérico `C0_eval`, la única vista que tiene esa tarea).
- La tasa de inestabilidad con precisión: A1 la mejora (6 sujetos, 60 ventanas
  aprox.), pero el n efectivo sigue siendo de sujetos, no de ventanas.
- Nada de un brazo ejecutado con otro motor: la guardia impide reanudar, y el
  `R` medido en Ollama 0.40.6 no se traslada a otro build.
- **Que un corpus de una pasada se reproduzca registro a registro entre jobs
  como regla general.** Lo medido es dependiente del par modelo–tarea: en
  PhysioNet con `qwen2.5:7b` la rep 0 reproduce **402/402** decisiones del corpus
  publicado (§9.11.4), y en DREAMT con `medgemma:4b` solo **0,884** (181 pares) y
  **0,900** (10 pares), justo donde el 51,6 % de las respuestas son inválidas de
  formato (§9.11.2–§9.11.3). Cuál de las dos cosas ocurre en un brazo nuevo hay
  que medirlo, no suponerlo.
- **Del sondeo, ni accuracy ni balanced**: `acc1` 0,400 sale de 5 ventanas
  decididas de 40. Sirve para la comparación de estados y decisiones, no para
  describir el rendimiento de `medgemma` en `C3`.

### 9.6 Cómo se ejecuta (DREAMT y PhysioNet, código listo desde 2026-11-28)

Los dos runners externos replican el diseño del barrido de WESAD:

- **el prompt se construye una vez** por `(ventana/registro, condición)` y solo
  cambia `options.seed` (`--seed + r`);
- **reanudación por repetición**: la clave es
  `(ventana/registro, condición, repetición)`, así que un corte no repite
  llamadas ni mezcla réplicas;
- **salida aislada**: `responses_rep{R}/` en DREAMT y
  `physionet2017[_tag]_rep{R}.*` en PhysioNet. Con `R = 1` las rutas son las de
  siempre, de modo que el corpus publicado no se toca;
- **guardia de motor**: si el `run_provenance*.json` existente declara otra
  versión de Ollama o otro `model_digest`, el runner **aborta** (código 2) salvo
  `--allow-engine-change`. La caché de reanudación no indexa el motor;
- **corpus base del control de la rep 0**: `--base-rep R` en el analizador
  (por defecto 1 = corpus publicado). Con `R > 1` la base es otro corpus de
  repeticiones, que es la única forma de contrastar **dos jobs** con la misma
  semilla cuando la procedencia del publicado se perdió (§9.11.3). De ese corpus
  se usa siempre su **repetición 0** (`base_repetition` en el informe): es la
  única que comparte semilla con el corpus publicado;
- **procedencia**: `repetitions` y `seeds` quedan en el JSON de procedencia, y
  cada registro guarda `repetition`, `seed` y `model`.

**Los topes de ventanas no recortan prompts ya preparados.** `--max-windows` se
aplica al muestrear, no al leer: sobre un sujeto con `prompts/{sujeto}.prompts.jsonl`
en caché la bandera no puede aplicarse sin regenerar. Desde 2026-11-28 el runner
lo **avisa** y el despachador la reenvía en DREAMT; un sondeo de «3 ventanas» se
convertía en 80 llamadas sin decirlo (§9.11.3).

**Antes de lanzar, comprueba qué código hay en el servidor.** El 2026-11-28 un
job se lanzó sin `git pull`: el despachador antiguo **ignoró `--repetitions` en
silencio**, hizo 0 llamadas y el log no lo delataba (solo `0 pendientes`). Desde
entonces el arranque imprime `código: <commit> (<rama>, <fecha>)` y el
despachador imprime el `argv` exacto con el que invoca al runner. Si en el log no
aparece `--repetitions` o el commit no es el esperado, el job **no** está
ejecutando el código nuevo:

```bash
grep -n "repetitions" ~/data/proyectos/ACL2027/scripts/run_p4_dreamt.py | head -3
```

Y el análisis, sin coste de LLM:

```bash
python scripts/analyze_repetitions_external.py --experiment dreamt --cohort scale --model qwen2.5:7b --repetitions 3
python scripts/analyze_repetitions_external.py --experiment physionet --tag srv --repetitions 3
```

Por CLI de fases, con enrutado automático al mismo analizador:

```bash
python main.py --proc EVALUATE --experiment dreamt --cohort scale --model qwen2.5:7b --subject DREAMT --repetitions 3
python main.py --proc EVALUATE --experiment physionet --tag srv --subject PHYSIONET2017 --repetitions 3
```

> En el servidor, `run_ACL.sh` **exige** `--subject` (`WESAD`, `DREAMT`,
> `PHYSIONET2017`) y sale con código 2 si falta, aunque el análisis resuelva su
> ruta con `--cohort`/`--tag`. Es la única bandera obligatoria que el lanzador
> impone y no el analizador: un EVALUATE sin ella muere antes de arrancar
> (job 16715, 1 s, `2:0`).

El informe (`repetitions_rep{R}_{modelo}.json` / `repetitions_{tag}_rep{R}.json`)
agrupa por `(representación, condición)` y da: acuerdo modal, entropía, fracción
de ventanas deterministas, dispersión de la confianza, variabilidad de la
métrica con **una** pasada (su `sd` es el error de muestreo de un experimento de
una pasada), convergencia por voto mayoritario `k = 1..R` y `k` implícito para
±2/3 pp. Las etiquetas se leen de `labels/*.labels.jsonl` (DREAMT, con el id
opaco recalculado) y de `physionet2017[_tag]_rep{R}.labels.jsonl`; las clases
son las de cada tarea (`wake/n1/n2/rem` y `normal/af/other-rhythm/noisy`), no
las afectivas de WESAD.

### 9.7 Primeros resultados (B1/B2, 2026-11-28): `C1` es determinista en las dos vistas

`qwen2.5:7b`, `C1_absent_eda` (EDA ausente), 480 ventanas × 3 semillas
(42, 43, 44), Ollama 0.40.6, digest `845dbda0…` (el mismo del corpus
publicado). Numérico: 1.440 llamadas, 17 min 34 s, 2 inválidas (0,14 %). Texto:
1.440 llamadas, 12 min 49 s, **0 inválidas**.

| Vista | n | Acuerdo modal | `sd` de accuracy (una pasada) | `cov1` | Abstención publicada | `k` ±2 pp |
|---|---:|---:|---:|---:|---:|---:|
| numérico | 480 | 0,988 | **0,001** | 0,115 | **0,879** [0,852; 0,908] | 1 |
| texto | 480 | **1,000** | 0,000 | **0,000** | **1,000** | 1 |

La columna `cov1` es la fracción **decidida sobre las 480 ventanas**, no sobre
las ventanas usables: una respuesta inválida no es una decisión y, excluyéndola
del denominador, la cobertura saldría inflada. El informe publica además
`invál` (ventanas sin decisión ni abstención) con `cov1 + abstención + invál = 1`,
y `inv` (registros inválidos). En B1 esa diferencia es de 2 registros de 1.440
(0,115 frente a 0,115 tras redondear); en un brazo con la mitad de inválidas
—`medgemma` en `C3`— cambia la lectura por completo.

Lectura:

1. **El brazo se cierra con una nota**: el acuerdo (0,988) supera el umbral
   pre-registrado de 0,98, así que no se escala a más sujetos ni se sube `R`.
   La retirada del modelo ante la EDA ausente es una propiedad estable, no un
   artefacto de una semilla.
2. **La reproducción es exacta**: la abstención cae dentro del IC publicado y el
   `acc*` coincide al milésimo, con una `sd` de 0,001 entre semillas. Sirve de
   control de que el corpus de repeticiones y el publicado son comparables
   (mismo motor, mismo `model_digest`, mismos prompts).
3. **La referencia correcta es la del servidor.** La cifra 0,294 de `C1`
   numérico que circula en `piloto_dreamt.md` §19 es del piloto local con Ollama
   **0.30.7**; en 0.40.6 la misma condición abstiene 0,879 (contraste en
   `escala_dreamt.md` §7.6). Comparar contra 0,294 habría hecho parecer un
   cambio de comportamiento donde solo hay un cambio de motor.
4. **Las dos representaciones son deterministas aquí, y difieren de forma
   estable.** El texto se abstiene en las 480 ventanas (`cov1` 0,000) con
   acuerdo modal 1,000 y cero inválidas, frente al 0,115 de cobertura del
   numérico. Es decir: la diferencia 0,885 vs 1,000 que sostiene el «espejo» de
   H4/H3 en esta condición **no es ruido de una pasada**; es una propiedad del
   formato que tres semillas reproducen exactamente. Sin un brazo de
   repeticiones esto solo se podía suponer.
5. **Con cobertura 0 la accuracy no se publica como 0.** Una pasada sin ninguna
   ventana decidida deja la accuracy indefinida; el impresor muestra `—` en
   `acc1`/`sd1` y `0.000` en `cov1` (antes, el idioma `valor or nan` convertía
   ese 0 en `nan`, ver la incidencia de esta sesión). El dato que sostiene la
   conclusión es la cobertura, no una accuracy de 0 que describiría a un
   clasificador que falla cuando en realidad no clasificó.

### 9.8 Procedencia por modelo (incidencia del job 16719)

El intento de B3 (`medgemma:4b`, `C3_absent_hrv`) abortó en 25 s con código 1:

```
[ERROR] El corpus de run_provenance_rep3.json se generó con otro motor
        (model: qwen2.5:7b -> medgemma:4b; model_digest: 845dbda0… -> 9fe4e9a6…)
```

El diagnóstico del guard era correcto; el **alcance** no: en DREAMT el corpus de
respuestas vive en `responses_rep{R}/{modelo}/`, pero la procedencia era un
único `run_provenance_rep{R}.json` por cohorte. Consecuencias:

1. El segundo modelo de una cohorte **no podía ejecutarse nunca** con `R > 1`
   (y con `R = 1` solo a costa de sobrescribir el registro del primero, que es
   lo que ya había pasado: `run_provenance.json` de `scale/` dice `medgemma:4b`
   aunque el corpus lo generaron tres modelos).
2. La alternativa que sugería el mensaje («usa otro `--tag`»), que es la correcta
   en PhysioNet, no existe en DREAMT: `--cohort` no separa modelos.

Arreglo:

- `provenance.repetition_provenance_name(R, slug)` →
  `run_provenance_rep{R}_{modelo}.json` (y `run_provenance_{modelo}.json` con
  `R = 1`). El nombre sin modelo queda como **legado de lectura**.
- `provenance.guard_corpus_engine(current_path, legacy_path, …)` compara la
  procedencia del modelo y, además, la antigua compartida **solo si su `model`
  coincide**: si no, describe otro corpus y abortar por ella impediría correr un
  segundo modelo. Un cambio de motor dentro del mismo modelo sigue abortando.
- `analyze_repetitions_external.dreamt_provenance_path()` lee la del modelo y cae
  a la antigua con la misma regla, para que las cifras publicadas de B1/B2
  conserven su motor y un modelo ajeno no pueda heredarlas.

`--tag` sigue siendo la separación correcta en PhysioNet, donde la procedencia y
el fichero de respuestas son por tag y mezclar modelos en el mismo fichero sí
sería un error. 5 tests nuevos (nombres por modelo, guardia que ignora la
procedencia ajena, guardia que aborta dentro del mismo modelo y resolución del
analizador).

### 9.9 B3 generado (2026-11-28): en `medgemma`/`C3` el formato falla la mitad de las veces

`medgemma:4b` numérico, `C3_absent_hrv` (bloque cardíaco ausente), 480 ventanas ×
3 semillas, Ollama 0.40.6, job **16720**: **1.440 llamadas en 1 h 36**,
`COMPLETED 0:0`, **743 inválidas (51,6 %)**.

Es el único brazo del plan con margen real —la celda publicada tiene 0,565 de
abstención y 19,9 % de inválidas en el corpus completo— y el recuento confirma
que el problema se concentra ahí: la mitad de las respuestas no pasan el
validador estricto cuando falta el bloque cardíaco.

Lo que el log muestra y cambia la lectura:

```
[DREAMT] S103 numeric 96/120 C3_absent_hrv → valid_abstention abstain (60)
[DREAMT] S103 numeric 97/120 C3_absent_hrv → invalid_output  (0)
[DREAMT] S103 numeric 101/120 C3_absent_hrv → valid_abstention abstain (60)
[DREAMT] S103 numeric 106/120 C3_absent_hrv → invalid_output abstain (60)
```

Muchas inválidas **llevan decisión** (`invalid_output abstain (60)`): la
respuesta trae un claim con vocabulario no canónico, pero la decisión y la
confianza son válidas. Es exactamente el caso que cubre
`sources/phase3/recovery.py`, y la evaluación de una pasada de `medgemma` se
publicó con `--recovery` (618 de 1.144 inválidas eran recuperables en el corpus
completo).

Por eso el analizador externo gana `--recovery` (2026-11-28):

- aplica `apply_recovery` con el vocabulario de la tarea (`sleep4` en DREAMT,
  `rhythm4` en PhysioNet) **antes** de agrupar, así que una inválida con decisión
  cuenta como decisión o abstención, no como hueco;
- el informe declara `recovery.enabled`, `recovery.decision_mode` y
  `recovery.recovered`, y la consola imprime el número recuperado;
- `inv` pasa a ser «inválidas **no recuperables**», y `invál` (ventanas sin
  decisión ni abstención, sobre todas las ventanas del grupo) mide lo que el
  formato se lleva por delante.

Sin `--recovery` el brazo no es comparable con la pasada única; con él, la
lectura correcta de B3 es la terna **acuerdo modal / cobertura / inválidas
irrecuperables**, y no una sola cifra de accuracy.

### 9.10 B3 analizado (2026-11-28): el 0,890 no era varianza de decisión

Job **16721** (`EVALUATE --experiment dreamt --cohort scale --model medgemma:4b
--repetitions 3 --recovery`), 16 s, código 0:

```
grupo                     n  acuerdo    acc1    sd1   cov1  invál   inv  k(2pp)
numeric|C3_absent_hrv   480    0.890   0.440  0.004  0.155  0.334   481       1
```

`recuperación: activa (sleep4), 262 inválidas recuperadas`.

#### La aritmética acota el producto, no cada factor

`acuerdo = 0,890` **no puede** ser inestabilidad de decisión, y la cota lo
demuestra sin necesidad de mirar las respuestas:

- `mean_modal_share` se promediaba sobre las **480** ventanas, puntuando **0,0**
  a una ventana sin ninguna repetición usable.
- Si `u` ventanas nunca responden y `a` es el acuerdo de las restantes, el valor
  publicado es `(480 − u) · a / 480`. Con `0,890` hay infinitas parejas
  compatibles: `u = 53, a = 1,000` (la primera lectura), `u = 47, a = 0,987`
  (la medida, §9.10.1), etc.
- Lo que la aritmética **sí** fija es que `u` es del orden del 10-11 % y que `a`
  no puede bajar de ≈0,95: el déficit es mayoritariamente de formato.

La primera lectura concreta (`u ≈ 53`, `a = 1,000`) era una **hipótesis**
sencilla, no el único valor posible; se comprobó reconstruyendo la forma del
brazo (53 ventanas 3/3 inválidas + 427 consistentes): daba el mismo 0,890 al
milésimo. La medición posterior la corrigió en los dos factores sin cambiar la
conclusión.

#### 9.10.1 Medido (job 16722): 47 ventanas sin respuesta y acuerdo 0,987

Con el analizador corregido (acuerdo solo sobre ventanas que responden) y
`--recovery`, el mismo corpus de B3 da:

```
numeric|C3_absent_hrv   480    0.987   0.440  0.004  0.155  0.334   481       1
desglose: decidida_estable 0.123 · abstencion_estable 0.254 ·
          decide_abstiene 0.029 · etiqueta_inestable 0.000 ·
          formato 0.496 · sin_uso 0.098 · acuerdo exacto 0.824
```

| Categoría | Fracción | Ventanas | Lectura |
|---|---:|---:|---|
| `decidida_estable` | 0,123 | 59 | decide lo mismo en las 3 semillas |
| `abstencion_estable` | 0,254 | 122 | se abstiene en las 3 |
| `decide_abstiene` | 0,029 | **14** | **la única variación**: decide en unas semillas y se abstiene en otras |
| `etiqueta_inestable` | 0,000 | **0** | nunca cambia de clase |
| `formato` | 0,496 | 238 | responde al menos una vez y falla alguna otra |
| `sin_uso` | 0,098 | **47** | ninguna de las 3 respuestas es utilizable |

- `0,902 × 0,987 = 0,890`: el número viejo es exactamente el producto del
  acuerdo real por la fracción de ventanas que respondieron.
- **Cero cambios de etiqueta.** Lo que oscila son 14 ventanas en la frontera
  decidir ↔ abstenerse, no el juicio sobre la evidencia.
- `acuerdo exacto 0,824` cuenta la inválida como resultado: mide «cuántas veces
  las tres réplicas escribieron lo mismo», no estabilidad de decisión. Es la
  cifra que se leería si el formato fuera parte de la respuesta; se publica al
  lado para no confundirlas.

#### Dónde están los 481 inválidos irrecuperables

| Componente | Registros | Ventanas |
|---|---:|---:|
| Ventanas que nunca responden (3/3 inválidas) | 141 | **47** (9,8 %) |
| Fallos de formato de **una** repetición, dispersos | 340 | ~0,79 por ventana de las 433 que responden |
| Total | **481** | — |

Por pasada eso da `47 + 340/3 ≈ 160` ventanas sin decisión ni abstención, que es
exactamente el `invál` 0,334 × 480 = 160 que imprime la tabla.

#### Consecuencias

1. **El criterio de parada se cumple** una vez medido donde corresponde: acuerdo
   **0,987 ≥ 0,98** → B3 se cierra con nota, como B1 (0,988) y B2 (1,000).
   `sd1` 0,004 ya apuntaba ahí.
2. Lo que **sí** fluctúa es la **existencia** de la respuesta: ~1 de cada 4
   respuestas de una ventana que responde es inválida en una semilla dada, y el
   9,8 % de las ventanas no produce ninguna en las tres. Eso mueve la cobertura
   entre semillas (abstención **0,511** de media frente a **0,565** publicada;
   `invál` **0,334** frente a **0,279**) y no lo arregla repetir: las 47
   ventanas siempre vacías son estructurales.
3. Cobertura (0,155 vs 0,156) y accuracy sobre decididas (0,440 vs ≈0,43)
   reproducen la celda publicada; lo que se desplaza es el reparto
   abstención ↔ inválidas, que es precisamente la parte sensible al formato.
4. El brazo **no se escala**: `R = 3` basta para una cifra agregada (§4) y el
   límite no es el muestreo sino la tasa de formato de `medgemma` en esta celda.

#### Corregido en el analizador

`repetition_stats.summarize_stability` promediaba el acuerdo sobre todas las
ventanas (vacía = 0,0), lo que convierte un fallo de formato en «inestabilidad»
y hunde el acuerdo de un brazo entero. Ahora:

- `mean_modal_share`, `frac_deterministic`, `frac_single_decision`,
  `mean_entropy_bits`, `frac_confidence_constant` y `mean_abstain_share` se
  calculan **solo sobre ventanas con alguna respuesta usable**;
- `n_unanswered` publica cuántas quedan fuera y `mean_modal_share_all_windows`
  conserva la lectura antigua (ya no se usa como criterio);
- la consola dice explícitamente que `acuerdo` excluye las ventanas sin
  respuesta y el `desglose` las cuenta en `sin_uso`.

B1 (0,988) y B2 (1,000) no cambian: sus ventanas tenían alguna respuesta usable.

### 9.11 Control de reproducibilidad: la repetición 0 debe reproducir el corpus publicado

La repetición 0 comparte **semilla con el corpus de una pasada** (42 por
defecto). Si el arnés no ha cambiado —mismo motor, mismo prompt, misma
estandarización— debe devolver los mismos registros. El analizador externo lo
comprueba solo y lo publica en `base_comparison`:

```json
{"available": true, "repetition": 0, "n_compared": 480,
 "share_same_status": 1.0, "share_same_decision": 0.994, "examples": [...]}
```

- Compara `(estado, decisión)`: distingue «falló el formato» de «cambió la
  respuesta», que son dos causas distintas de discrepancia.
- Solo compara claves presentes en los dos corpus (con `--conditions C3` el
  corpus de repeticiones tiene 1/6 de las filas).
- Si no hay corpus base en el directorio, escribe `{"available": false}` y la
  consola lo dice: **no se supone** reproducibilidad.
- En PhysioNet el corpus base es `physionet2017[_tag].responses.jsonl`, el mismo
  que analiza `analyze_p3_physionet.py`.

Sirve para dos cosas: verificar el arnés de repeticiones (una discrepancia
sistemática aquí invalida la comparación entre pasadas) y, en B3, cerrar la
pregunta de las ~26 ventanas que cambian de lado entre abstención e inválida
(134 ventanas perdidas por formato en la pasada publicada frente a 160 de media
en las tres semillas).

#### La clave necesita la representación (bug corregido el 2026-11-28)

El primer uso real del control (job 16722, B3) devolvió `mismo estado 0,356` y
`misma decisión 0,329` sobre 480 comparables. Con la misma semilla, el mismo
motor y el mismo `model_digest`, una coincidencia del 35 % no es ruido de
muestreo: es un cruce de datos.

Causa: el índice del corpus publicado se construía con
`(window_id_opaque, condition_id)`. En DREAMT las dos vistas se guardan en
ficheros distintos (`S008.numeric.jsonl`, `S008.text.jsonl`) **con el mismo
`window_id_opaque` y la misma condición**, y el índice se recorre en orden
alfabético: `text` sobrescribía a `numeric`. El contraste comparaba entonces una
fila numérica contra su gemela textual.

- **Arreglo**: la clave es `(representación, ventana, condición)` en
  `dreamt_base_index`, `physionet_base_index` y `compare_with_base`; los
  ejemplos de discrepancia publican también la representación.
- **Comprobación en local**: con el corpus de `scale` (5.760 filas), la clave
  corregida da **5.760/5.760** idénticas al contrastarlo consigo mismo, y el
  índice **colapsa de 5.760 a 2.880 entradas** si se quita la representación —
  es decir, la mitad de las filas quedaba tapada.
- Las cifras de `mismo estado`/`misma decisión` **publicadas antes del arreglo
  no valen**: hay que re-ejecutar el `EVALUATE` (16 s, sin LLM) para leer el
  control de verdad.

Lo que quede tras el arreglo ya mide otra cosa: si la rep 0 no reproduce el
registro a registro el corpus publicado, hay no determinismo del motor con
semilla fija (prompt caching, lotes distintos) y hay que declararlo antes de
citar cualquier brazo de repeticiones.

#### 9.11.1 Medido tras el arreglo (job 16723): 0,700 / 0,662 y tres contrastes

> **Superado por §9.11.2.** Aquí el `0,662` se leyó con el contraste que aún
> contaba inválidas como acuerdo; el instrumento ampliado lo sustituye por
> **0,884 sobre 181 pares usables** y añade el control intra-corpus. Los dos
> números de este apartado se conservan como historia de la medición.

Con la clave corregida, el control de B3 devuelve **480 comparables · mismo
estado 0,700 · misma decisión 0,662**. Sigue sin ser 1,000, así que la pregunta
no era solo la clave: hay que separar *qué* dejó de reproducirse.

El problema de esos dos números es que no distinguen tres cosas distintas:

1. **el prompt cambió** entre las dos corporas (entonces el contraste no mide el
   motor y las cifras no son comparables);
2. **la respuesta usable es aleatoria** (el formato falla al azar; la decisión,
   cuando hay respuesta, es la misma);
3. **la decisión cambia** con la misma entrada (no determinismo de verdad).

`compare_with_base` publica desde 2026-11-28 los tres contrastes que las
separan, más un control intra-corpus:

| Contraste | Qué descarta |
|---|---|
| `share_same_prompt` (SHA-256 del prompt guardado) | «cambió la entrada» |
| `share_same_status` y `share_same_output` (estado + decisión) | «cambió el formato» de «cambió la decisión» |
| `share_same_decision` **solo sobre pares usables** | decisión comparable entre coberturas |
| `cross_repetition` (rep0 vs rep1, semillas distintas) | «no determinista» de «estable dentro del corpus» |

- `share_same_decision` **excluye los pares en que alguna de las dos respuestas
  no es usable**: dos inválidas comparten hueco, no decisión, y contarlas como
  acuerdo infla la coincidencia justo en el brazo con más fallos de formato
  (`medgemma`/`C3` falla la mitad de las veces). La lectura antigua se conserva
  en `share_same_decision_incl_invalid` para no romper la comparación con lo ya
  publicado.
- `cross_repetition` es el control que faltaba: dos semillas del **mismo** corpus.
  Si coinciden entre sí y no con el corpus publicado, lo que cambió está fuera de
  la muestra; si tampoco coinciden entre sí, la pasada única es una muestra y no
  hay nada que reproducir.
- `provenance_diff` compara motor (`ollama_version`, `model`, `model_digest`) y la
  configuración experimental completa entre las dos procedencias: descarta el
  cambio de parámetros antes de culpar al muestreo.

`verdict` resume la lectura en un código, en el orden en que hay que descartar
las causas: `prompt_changed` → `reproduced` → `systematic` (estable dentro del
corpus, inestable entre corporas) → `format_volatile` (decisión estable cuando
hay respuesta, respuesta usable aleatoria) → `unstable`.

Comprobación del instrumento con un corpus sintético que imita B3 (480 ventanas,
33 % de inválidas aleatorias por pasada, decisión constante cuando hay
respuesta): prompt idéntico 1,000 · mismo estado 0,571 · misma decisión sobre
usables 1,000 · intra-corpus 0,567 → veredicto **`format_volatile`**. Es el
patrón que hay que buscar en el corpus real: si el `EVALUATE` de B3 lo devuelve,
el corpus publicado no es reproducible **en formato** y el brazo se lee con
cobertura (que ya se publica), no con una sola accuracy; si devuelve
`systematic`, el medidor de varianza de este brazo no vale hasta resolver el
arnés.

#### 9.11.2 Veredicto medido de B3 (job 16724): `format_volatile`

```
rep0 vs corpus publicado: 480 comparables · prompt idéntico 1.000 (480)
  · mismo estado 0.700 · mismo estado+decisión 0.642
  · misma decisión (usables) 0.884 (181)
control intra-corpus (rep0 vs rep1): 480 · mismo estado 0.725
  · mismo estado+decisión 0.652 · misma decisión (usables) 1.000 (170)
veredicto [format_volatile]
```

Lectura por contraste:

| Contraste | Medido | Qué significa |
|---|---|---|
| `share_same_prompt` | **1,000** (480/480) | El payload que vio el motor es **idéntico**: mismas features, misma estandarización, misma caché de `prepare`. La entrada no es la causa. |
| `share_same_status` base / intra | 0,700 / 0,725 | La probabilidad de obtener una respuesta usable es la misma entre jobs y entre semillas: **el fallo de formato es aleatorio, no un cambio del arnés**. |
| `share_same_decision` intra (170) | **1,000** | Con los mismos bytes y una respuesta usable, `medgemma` **no cambia de decisión** entre semillas. La varianza de muestreo en la decisión es **cero** en este brazo. |
| `share_same_decision` base (181) | 0,884 | Residuo: 21 de 181 ventanas deciden distinto entre jobs con el mismo prompt y la misma semilla. |

Consecuencias declaradas:

1. **B3 se cita con cobertura, no con accuracy puntual.** El corpus publicado no
   es reproducible registro a registro *en formato*: solo el 15,5 % de las
   ventanas es decidible simultáneamente en las dos pasadas. Es exactamente el
   motivo por el que el analizador publica `cov1 + abstención + invál = 1`.
2. **La varianza de decisión de este brazo es cero**, así que la pasada única no
   es una muestra de la decisión: es una muestra del **formato**.
3. El `0,884` de la base **no** contradice el `1,000` intra-corpus: la diferencia
   está entre jobs, no entre semillas. Candidatos, en orden de probabilidad:
   kernels numéricos distintos por nodo/threads (los dos nodos A5000,
   `inf-004-gpu-3` y `-4`), ruta de carga del modelo (`num_ctx` distinto cambia
   el troceado a CPU) o parámetros de generación distintos.
   **Corroborado** por el sondeo de §9.11.3 (dos jobs distintos, misma semilla,
   `0,900` sobre 10 pares) y por la procedencia: el motor y la configuración
   registrados son **idénticos**, así que lo que queda no es una diferencia
   declarada. La lectura definitiva es que la reproducibilidad del motor es
   **dentro del job**, no entre jobs.
4. **No se puede descartar (4) con la procedencia**: el `run_provenance.json` del
   corpus base de `medgemma` en `scale/` **fue sobrescrito** por el job 16712
   (§9.8 y AGENTS §67) y ahora declara `qwen2.5:7b`, así que
   `dreamt_provenance_path(..., 1, "medgemma:4b")` no encuentra procedencia
   válida y el analizador lo dice en la consola
   (`procedencia: no disponible — falta la procedencia: base`). Es una limitación
   de procedencia **declarada**, no un fallo del analizador; el digest del corpus
   de repeticiones (`9fe4e9a6…`, 0.40.6) sí queda registrado.

#### 9.11.3 Prueba que zanja (4): generada (job 16725) y comparada (job 16726)

Se regeneró con un job **nuevo**, el mismo código, modelo y semilla, para
comparar su repetición 0 con la repetición 0 del corpus de repeticiones (no con
el publicado):

```
~/data/launch_lsi.sh --proc run_ACL.sh --time 01:00:00 -- --proc GENERATE --experiment dreamt --subject DREAMT --cohort scale --windows-per-class 10 --model medgemma:4b --representation numeric --conditions C3_absent_hrv --repetitions 2 --subjects S008 --max-windows 3
```

**Corrió 80 llamadas, no 6.** `--max-windows` se perdió en dos sitios y ninguno
avisó:

1. el despachador **no la reenviaba** al runner de DREAMT (solo a `kemocon` y a
   los brazos de WESAD/PhysioNet); es la misma familia de fallo que el
   `--repetitions` ignorado en el job 16712 (§9.6);
2. aunque se reenvíe, **no puede recortar unos prompts ya preparados**: el corte
   ocurre al muestrear (`sampled[:max_windows]`), y `prepare_subject` reutiliza
   la caché `prompts/{sujeto}.prompts.jsonl` si existe.

Ambas cosas están corregidas el 2026-11-28, con test
(`test_generate_dreamt_forwards_max_windows`,
`test_reuse_cap_warning_is_explicit_when_prompts_are_cached`) y con aviso
explícito en el runner:

```
[DREAMT] S008: aviso — --max-windows 3 no se aplica porque los prompts ya
están preparados (40 ventanas); usa --force para recortarlos
```

El resultado, job 16725 (`COMPLETED 0:0`, 5 min 42 s, `inf-004-gpu-3`):

| Dato | Valor |
|---|---|
| Corpus | `scale/responses_rep2/medgemma_4b/S008.numeric.jsonl` (aislado: ni el publicado ni `responses_rep3/` se tocan) |
| Llamadas | 80 = 40 ventanas × 2 repeticiones (todo `S008`/`C3_absent_hrv` numérico) |
| Errores/inválidas | **49 (61,3 %)** — más que el 51,6 % de B3, coherente con el mismo mecanismo por llamada |
| Estados vistos | `valid_abstention` (mayoría), `valid_response n2 (95)` y `invalid_output` con y sin decisión (`abstain (60)`) |

Es una muestra **mejor** que la prevista (40 ventanas en vez de 3) y cabe en la
misma tarde. El contraste se hace con `--base-rep 3`: la base del control de la
rep 0 pasa a ser el corpus de repeticiones en lugar del publicado, porque la
procedencia del publicado de `medgemma` se perdió (§9.11.2, punto 4). Banderas
nuevas: `--base-rep R` en el analizador y reenvío por el despachador; el informe
sale con sufijo `_vs_rep{R}` para no pisar el de una pasada.

```
~/data/launch_lsi.sh --proc run_ACL.sh --time 00:30:00 -- --proc EVALUATE --experiment dreamt --subject DREAMT --cohort scale --model medgemma:4b --repetitions 2 --base-rep 3 --recovery
```

Lectura fijada **antes** de mirar el resultado (los tres contrastes descartan
causas distintas):

| `share_same_prompt` | `share_same_decision` (usables, rep0 rep2 vs rep0 rep3) | Lectura |
|---|---|---|
| < 1,000 | — | El payload cambió: la prueba no mide el motor (no debería ocurrir; las dos tandas usan el mismo `prepare`) |
| 1,000 | **1,000** | El residuo 0,884 es **entre jobs**: se declara como límite de reproducibilidad del motor y ningún brazo de una pasada se cita registro a registro |
| 1,000 | < 1,000 | El motor **no es determinista entre procesos** aunque lo sea entre semillas del mismo proceso: afecta a cómo se cita cualquier brazo de una sola pasada |

En los dos casos finales la conclusión práctica es la misma y ya está aplicada:
el brazo se cita **con cobertura** (`cov1`/`invál`), no con una accuracy puntual,
y `R = 3` se justifica por el formato y no por la decisión.

##### Medido (job 16726, 16 s, sin LLM)

```
[REP-EXT] 4 clases etiquetadas · 400 remuestreos
[REP-EXT] recuperación: activa (sleep4), 23 inválidas recuperadas
grupo                           n  acuerdo    acc1    sd1   cov1  invál   inv  k(2pp)
numeric|C3_absent_hrv          40    1.000   0.400  0.000  0.125  0.325    26       1
[REP-EXT] desglose: decidida_estable 0.125 · abstencion_estable 0.400
  · decide_abstiene 0.000 · etiqueta_inestable 0.000 · formato 0.300
  · sin_uso 0.175 · acuerdo exacto 0.850
[REP-EXT] rep0 vs corpus de rep3: 40 comparables · prompt idéntico 1.000 (40)
  · mismo estado 0.675 · mismo estado+decisión 0.550
  · misma decisión (usables) 0.900 (10)
[REP-EXT] control intra-corpus (rep0 vs rep1, semillas distintas): 40 comparables
  · mismo estado 0.775 · mismo estado+decisión 0.700
  · misma decisión (usables) 1.000 (11)
[REP-EXT] procedencia: motor y configuración idénticos
[REP-EXT] veredicto [format_volatile]
```

Lo que **sí** queda medido con este job (y no depende del defecto de abajo):

| Lectura | Dato |
|---|---|
| Payload idéntico entre jobs | `prompt idéntico 1.000 (40)` |
| Motor y configuración registrados idénticos | `procedencia: motor y configuración idénticos` (ahora **disponible**: la base es la procedencia por modelo de `rep3`, que sí es de `medgemma`) |
| Decisión estable dentro de un job | `acuerdo 1.000` sobre las 33 ventanas que responden; `etiqueta_inestable 0.000`; intra-corpus `decisión (usables) 1.000 (11)` |
| Lo aleatorio es el formato | `cov1 0.125` + `invál 0.325` + `sin_uso 0.175`; `decide_abstiene 0.000` |
| Mismo mecanismo que B3 | 61,3 % de inválidas por llamada (B3: 51,6 %), 26 registros inválidos de 80 |

Con esto el candidato «la configuración declarada cambió» se descarta: el motor,
el `model_digest` y la configuración experimental son idénticos en los dos jobs.

##### Defecto del instrumento: la base no filtraba por repetición (corregido)

Los tres números de la comparación con la base (`estado 0,675`,
`estado+decisión 0,550`, `decisión (usables) 0,900`) **no son citables**.
`dreamt_base_index` construía el índice con la clave
`(representación, ventana, condición)` y `index[key] = entrada`: un corpus de
`R = 3` tiene **tres filas por clave**, así que la última leída (rep 2, semilla
44) sobrescribía a la rep 0 (semilla 42). El contraste de la rep 0 comparaba
entonces **semillas distintas entre jobs**, que es justo la pareja de causas que
el control tiene que separar (es la misma familia de error que la representación
fuera de la clave, §9.11.1, y que contar dos inválidas como acuerdo, §9.11.2).

Arreglo (2026-11-28, con test):

- `dreamt_base_index(output_dir, model, repetitions, repetition=BASE_REPETITION)`
  filtra las filas por `repetition`; `base_repetition` es **0** (la única que
  comparte semilla con el corpus publicado).
- `physionet_base_index` aplica el mismo filtro (su base es de una pasada y sus
  filas sin `repetition` cuentan como 0), para que apuntar ahí un corpus con
  repeticiones no repita el fallo.
- El informe publica `base_repetition` junto a `base_rep`: el primero dice **qué
  repetición**, el segundo **qué corpus**.
- Tests: `test_base_index_from_a_repetition_corpus_keeps_repetition_0` y
  `test_report_declares_which_base_repetition_was_contrasted` → **776/776**.

La comparación con la base se **re-ejecutó** (16 s, sin LLM) con el código
corregido; la tabla de lectura de arriba no cambia. El contraste de B3 (§9.11.2)
**no** se ve afectado: su base es el corpus publicado de una pasada, que tiene
una sola fila por clave.

##### Medido con la base en la rep 0 (job 16727, 16 s, sin LLM)

```
[REP-EXT] rep0 vs corpus de rep3: 40 comparables · prompt idéntico 1.000 (40)
  · mismo estado 0.750 · mismo estado+decisión 0.725
  · misma decisión (usables) 0.900 (10)
[REP-EXT] control intra-corpus (rep0 vs rep1, semillas distintas): 40 comparables
  · mismo estado 0.775 · mismo estado+decisión 0.700
  · misma decisión (usables) 1.000 (11)
[REP-EXT] procedencia: motor y configuración idénticos
[REP-EXT] veredicto [format_volatile]
```

El arreglo mueve lo que tenía que mover: `estado` **0,675 → 0,750** y
`estado+decisión` **0,550 → 0,725**; con la base ya en la rep 0, el estado entre
jobs (0,750) es casi el intra-corpus (0,775). La **decisión sobre pares usables
sigue en 0,900** (9 de 10), que es la fila tercera de la tabla fijada: en **este**
brazo el motor no reproduce entre procesos aunque sí entre semillas del mismo
proceso.

| Contraste | Pares usables | Coincidencia |
|---|---:|---:|
| B3: rep0 vs corpus publicado (dos jobs) | 181 | **0,884** |
| Sondeo: rep0 de `rep2` vs rep0 de `rep3` (dos jobs) | 10 | **0,900** |
| B3: intra-corpus (rep0 vs rep1, mismo job) | 170 | **1,000** |
| Sondeo: intra-corpus (rep0 vs rep1, mismo job) | 11 | **1,000** |

Los dos contrastes entre jobs coinciden en dirección **y** en magnitud
(≈0,88–0,90); el sondeo no la cuantifica (9/10 tiene IC de Wilson
[0,596; 0,982], compatible con hasta 4 desacuerdos).

Con solo estos dos brazos la lectura parecía general. La Fase C (§9.11.4) **no
la confirma ni la refuta**: en PhysioNet con `qwen2.5:7b` dos jobs coinciden en
402/402 decisiones (veredicto `reproduced`), pero el modelo emite `normal` en
**todas** las respuestas usables de las dos corporas, así que ese 1,000 no
distingue determinismo de salida constante. Lo que se puede sostener hoy es:

> El residuo entre jobs está **medido** en un solo brazo —`medgemma:4b` sobre
> DREAMT `C3`, con **51,6 % de respuestas inválidas de formato**— y vale
> 0,88–0,90 sobre pares usables, frente a 1,000 dentro del job. No está medido en
> ningún brazo con salida limpia ni en ningún brazo con espacio de decisión
> efectivo de más de una etiqueta. Es compatible con dos mecanismos —no
> excluyentes—: no determinismo del motor entre procesos en ese régimen, o que
> la **recuperación tolerante** lea distinto un JSON que se recortó de otra
> manera. El estrato estricto de §9.11.4 (pares sin recuperación en ninguno de
> los dos lados) es lo que permite separarlos.

Es un límite del registro a registro, no del agregado: la cobertura y la
accuracy de una pasada se reproducen (0,125 vs 0,155 de `cov1` en B3; en
PhysioNet `acuerdo 1,000` y `sd1 0,001`). Mientras no se mida el brazo concreto,
un corpus de una sola pasada se cita **con cobertura**. Se declara en
[`conclusiones.md`](conclusiones.md) §9 (amenaza 1) y en
[`experimentos.md`](experimentos.md) (limitación 9).

#### 9.11.4 Fase C (jobs 16728/16729): el formato estable no prueba el determinismo

**Generación** (job 16728, `--tag srv --repetitions 3`, `qwen2.5:7b`): 403
registros × 3 semillas (42–44) = **1.209 llamadas**, `COMPLETED 0:0` en
**48 min 58 s**, **0 inválidas, 0 abstenciones**, `run_provenance_srv_rep3.json`
con Ollama 0.40.6 y digest `845dbda0…`. El ritmo real fue ≈2,4 s/llamada frente
a los 1,5 s/llamada estimados en §9.3 (el corpus bueno duplica la estimación).

**Análisis** (job 16729, 16 s, sin LLM):

```
[REP-EXT] physionet · modelo qwen2.5:7b · R=3 · semillas [42, 43, 44]
grupo                           n  acuerdo    acc1    sd1   cov1  invál   inv  k(2pp)
numeric|C0_eval               403    1.000   0.241  0.001  0.998  0.002     2       1
[REP-EXT] desglose: decidida_estable 0.995 · formato 0.005 · sin_uso 0.000 · acuerdo exacto 0.998
[REP-EXT] rep0 vs corpus publicado: 403 comparables · prompt idéntico  1.000 (403)
  · mismo estado  0.998 · mismo estado+decisión  0.998 · misma decisión (usables)  1.000 (402)
[REP-EXT] control intra-corpus (rep0 vs rep1, semillas distintas): 1.000 / 1.000 / 1.000 (403)
[REP-EXT] procedencia: motor y configuración idénticos
[REP-EXT] veredicto [reproduced]: la repetición 0 reproduce el corpus publicado
```

| Lectura | Dato |
|---|---|
| Varianza de la métrica agregada con una pasada | `acc1` 0,241 con `sd1` **0,001**; `k(2pp) = 1`: una pasada basta |
| Reparto de ventanas | `decidida_estable` 0,995 (401) · `formato` 0,005 (2) · `sin_uso` 0 · `etiqueta_inestable` 0 |
| Formato | **0,002** de inválidas (2 registros) frente a 0,334–0,496 de `medgemma`/`C3`: la **volatilidad del formato es del modelo**, no de la tarea |
| Control entre jobs | `prompt idéntico` 1,000 (403) · `mismo estado` 0,998 · `decisión (usables)` **1,000 (402)** → `reproduced` |
| Cierre | Acuerdo 1,000 sobre las 403 ventanas → **≥ 0,98**: brazo **cerrado con nota** |

**Por qué ese 1,000 no zanja nada.** El modelo predice `normal` en **todas** las
respuestas usables de las dos corporas: `acc1` 0,241 es la **prevalencia de
`normal`** (97 de 403), que **no** es la clase mayoritaria (`other-rhythm`, 106),
y `balanced` 0,250 es azar. Con una sola etiqueta emitida, el acuerdo
entre jobs es alto **por construcción**: no hay dos decisiones que puedan
discrepar. La Fase C establece dos cosas —el formato no es volátil con
`qwen2.5:7b` y una pasada basta para la métrica agregada— y **no** establece que
el motor reproduzca la decisión: para eso hace falta un brazo con más de una
etiqueta en la salida, que es justo `medgemma`/`C3`.

**Lo que se mide a continuación (estrato estricto, ya implementado).**
`compare_with_base` publica ahora, además de `share_same_decision` (pares
usables), tres campos nuevos:

| Campo | Qué separa |
|---|---|
| `n_recovered_base` / `n_recovered_repetition` | cuántos pares usables de cada lado vienen de la recuperación tolerante |
| `n_discordant_with_recovery` / `n_discordant` | cuántos de los desacuerdos tocan una respuesta recuperada |
| `share_same_decision_strict` (`n_decision_compared_strict`) | acuerdo sobre pares usables **sin recuperación en ninguno de los dos lados** |

y un veredicto nuevo, `format_parsing`, que se emite solo si el estrato estricto
coincide al 1,000 con **≥ 10 pares limpios** y **todos** los desacuerdos tocan
una respuesta recuperada. Para que el estrato signifique algo, **las dos corporas
deben leerse con recuperación**: si la base no se marca, el estrato coincide con
el inclusivo (§9.11.5). Lectura fijada antes de medir:

| `decisión (usables)` | `share_same_decision_strict` | Lectura |
|---|---|---|
| < 1,000 | **1,000** | El residuo es del **formato y de su lectura**: la decisión reproduce cuando el JSON viene limpio (`format_parsing`) |
| < 1,000 | < 1,000 | La decisión **sí** cambia entre jobs: se mantiene el límite de reproducibilidad del motor, sin atribuirlo al parseo |

El brazo a re-analizar es B3 (`--base-rep 1`, 16 s, sin LLM); si el estrato
estricto se queda con muy pocos pares limpios (la guarda exige 10), la lectura
honesta es que el brazo **no permite separar** las dos causas y se cita con
cobertura. El sondeo (`--base-rep 3`) sirve de segunda opinión pero tiene 10
pares usables: no cuantifica nada. **Medido en §9.11.6: fila segunda.**

#### 9.11.5 La primera medición del estrato estricto no medía nada (2026-11-28)

Job **16730** (`EVALUATE --experiment dreamt --cohort scale --model medgemma:4b
--repetitions 3 --recovery`, 17 s) devolvió:

```
pares sin recuperación:  0.884 (181) · desacuerdos que tocan una respuesta recuperada 0/21
```

Los dos números del estrato **coinciden exactamente** con el contraste inclusivo
(`misma decisión (usables) 0.884 (181)`). No era una coincidencia: era un
defecto de cableado.

- La recuperación se aplicaba **después** del contraste (`_report`), así que los
  registros llegaban crudos a `compare_with_base` y `recovered` no estaba en
  ninguna fila de la repetición.
- `dreamt_base_index` leía el JSON de la base **sin recuperar**, así que la mitad
  base tampoco llevaba la marca.
- Resultado: `left_recovered` y `right_recovered` eran siempre `False`, el
  estrato «sin recuperación» era el conjunto completo y `n_discordant_with_recovery`
  solo podía ser 0. El `0/21` no decía «los desacuerdos no tocan recuperación»:
  decía «no hay marcas de recuperación».

Es la cuarta variante del mismo error en esta línea de trabajo (contar un hueco
como acuerdo, §69/§71; la clave sin representación, §70; la clave sin repetición,
§74): **una métrica degenerada con aspecto informativo**.

**Arreglo.** La recuperación se aplica una sola vez por corpus, **antes** del
contraste, con el vocabulario de la tarea: `_recover_rows()` la aplica a la
repetición en `analyze_dreamt`/`analyze_physionet`, y `dreamt_base_index`/
`physionet_base_index` la aplican a la base recibiendo `recovery_mode`. `_report`
acepta `recovery_count` para no recuperar dos veces. Y el instrumento ahora
**se niega a pasar por informativo**: publica `n_recovered_pairs` y
`strict_stratum_informative`, y la consola añade

```
aviso: el estrato estricto coincide con el conjunto completo (ningún par usable
viene de una respuesta recuperada): no separa decisión de formato
```

junto a los recuentos de los dos lados (`recuperadas base N · repetición M`).

**Prueba de regresión** (`tests/test_repetitions_external.py`): un corpus base
con una respuesta recuperable da `n_decision_compared` 2 → 1 y
`n_decision_compared_strict` 2 → 1 con recuperación, `n_recovered_pairs` 1 y
`strict_stratum_informative` `True`; sin recuperación, 1/1 y `False`. Antes del
arreglo los dos casos daban el mismo par de números.

**Consecuencia (corregida al medir, §9.11.6).** El `0,884 (181)` de B3 era, en
valor, el **estrato estricto**: el conjunto usable *crudo*, sin recuperación, es
exactamente el de pares limpios, así que el instrumento publicaba el estricto con
el nombre del inclusivo. Lo que faltaba no era el número estricto sino su
contrapartida inclusiva (con recuperación) y el reparto de los desacuerdos, y por
eso los dos rótulos salían iguales. El re-análisis con el cableado corregido lo
confirma: estricto `0,884 (181)` frente a inclusivo `0,870 (269)`.

#### 9.11.6 Estrato estricto medido (jobs 16731/16732, confirmado en 16735/16736): el residuo entre jobs es de decisión, no de parseo (2026-11-28)

Dos ejecuciones de 16 s, sin LLM, con el cableado corregido: B3 contra el corpus
publicado (job **16731**) y el sondeo contra su propio corpus de repeticiones
(job **16732**, `--base-rep 3`, porque la procedencia de `medgemma` en `scale/`
se perdió). Los dos se repitieron después en jobs independientes
(**16733/16734**, mismo commit `503a393`) y devolvieron **los mismos números al
milésimo**: el analizador es determinista y el corpus no se había movido entre
medias. Esa segunda pareja corrió con el código **anterior** a esta sección, así
que sus JSON no llevan `n_discordant_clean`/`n_discordant_label` ni la coletilla
del veredicto; la pareja definitiva es la de **16735/16736**, ya con el
instrumento corregido desplegado (commit `63481d8`, 17 s y 16 s), que reproduce
la tabla **y** añade los campos nuevos.

| Contraste | B3 (`medgemma`, `C3`, R=3) | Sondeo (`S008`, R=2) |
|---|---:|---:|
| Comparables | 480 | 40 |
| Prompt idéntico | **1,000** (480) | **1,000** (40) |
| Mismo estado | 0,662 | 0,750 |
| Mismo estado + decisión | 0,662 | 0,750 |
| Decisión (usables, con recuperación) | 0,870 (269) | 0,870 (23) |
| **Decisión (estricto, sin recuperación)** | **0,884 (181 de 269)** | **0,900 (10 de 23)** |
| Recuperadas base / repetición | 93 / 87 | 13 / 11 |
| Desacuerdos que tocan una recuperada | 14 de 35 | 2 de 3 |
| **Desacuerdos entre pares limpios** | **21 de 35** | **1 de 3** |
| Intra-corpus: estado · decisión | 0,669 · **1,000** (239) | 0,700 · **1,000** (21) |
| Procedencia | no disponible (base perdida, §67) | motor y configuración idénticos |

La tabla de lectura fijada en §9.11.4 deja una sola fila posible: inclusivo
`0,870 < 1,000` **y** estricto `0,884 < 1,000` con 181 pares limpios (el sondeo,
10). **La decisión cambia entre jobs en ~12 % de los pares** y **no** es
atribuible al parseo: 21 de los 35 desacuerdos de B3 (60 %) ocurren entre dos
respuestas limpias, donde la recuperación no interviene; en el sondeo, 1 de 3.
El residuo es el límite de reproducibilidad del motor **entre procesos**, con el
prompt idéntico byte a byte y —en el sondeo, que sí conserva la procedencia—
también el motor y su configuración.

**Qué cambia exactamente: la frontera decidir/abstenerse, no la etiqueta.** En
los dos contrastes `mismo estado` y `mismo estado + decisión` coinciden **al
milésimo** (0,662/0,662 en B3; 0,750/0,750 en el sondeo). Eso obliga a una
deducción: toda pareja que coincide en estado coincide también en decisión, así
que **ningún par difiere solo en la etiqueta**; y como los pares limpios son
usables a los dos lados, un desacuerdo limpio solo puede ser
`valid_abstention` ↔ `valid_response`. Es decir, los 21 desacuerdos de B3 son
ventanas que un job decide y el otro no —el mismo eje que el desglose
intra-corpus ya situaba en `decide_abstiene` (14 ventanas) con
`etiqueta_inestable` 0,000—. El residuo entre jobs no es «el modelo etiqueta
distinto»: es «el modelo **responde o no responde** distinto», y por eso se cita
con cobertura. **Medido** (jobs 16735/16736): `n_discordant_label` = **0** en los
dos contrastes —el veredicto declara los pares limpios sin añadir la coletilla
«N de ellos cambian la etiqueta»—, así que los 21 desacuerdos de B3 y el único
del sondeo son todos oscilaciones decidir↔abstenerse, como deducía la igualdad
`estado` = `estado + decisión`.

Las dos líneas que dejaron los jobs definitivos, con el instrumento al día:

```
[REP-EXT] pares sin recuperación:  0.884 (181 de 269) · recuperadas base 93 · repetición 87 · desacuerdos que tocan una respuesta recuperada 14/35
[REP-EXT] veredicto [format_volatile]: … la respuesta usable es aleatoria: el corpus no es reproducible en formato (leer con cobertura); además, la decisión difiere en 21/181 pares limpios entre jobs, que no es atribuible al parseo
```

```
[REP-EXT] pares sin recuperación:  0.900 (10 de 23) · recuperadas base 13 · repetición 11 · desacuerdos que tocan una respuesta recuperada 2/3
[REP-EXT] veredicto [format_volatile]: … además, la decisión difiere en 1/10 pares limpios entre jobs, que no es atribuible al parseo
```

En los dos casos `strict_stratum_informative` es `True`: **no** aparece el aviso
de estrato degenerado (§9.11.5), porque hay pares limpios en los dos lados
(181 y 10, por encima de `MIN_CLEAN_PAIRS`). El estrato ya separa.

Dos matices de contabilidad que conviene no confundir al comparar con §9.11.2:

- `estado` baja de 0,700 a 0,662 porque ahora se recupera **también** la base:
  parejas que antes coincidían por ser las dos inválidas (`invalid_output` a los
  dos lados) ahora discrepan si solo una de las dos admitía recuperación. El
  `estado + decisión` sube en cambio de 0,642 a 0,662 porque las decisiones
  recuperadas sí coinciden. Ninguno de los dos movimientos cambia la lectura.
- El `0,884` estricto coincide con el `0,884` que publicaba el instrumento
  defectuoso por la razón de §9.11.5: era el mismo conjunto. Lo que aporta la
  medición nueva es el **inclusivo** (0,870 sobre 269) y la atribución
  (93/87 recuperadas, 14 de 35 desacuerdos recuperados).

**Cambio de instrumento.** El código `format_volatile` decía «la decisión es
estable cuando hay respuesta usable», cierto **dentro** del corpus e incompleto
entre jobs: se leería como «solo cambia el formato». Ahora:

- `compare_with_base` publica `n_discordant_clean` y `n_discordant_label` (pares
  limpios con `valid_response` en los dos lados y etiqueta distinta: cambio de
  etiqueta, no oscilación decidir/abstenerse);
- si el estrato limpio conserva desacuerdos (≥ 10 pares y tasa < 0,98), el
  mensaje del veredicto los declara: *«además, la decisión difiere en 21/181
  pares limpios entre jobs, que no es atribuible al parseo»*, y añade cuántos de
  ellos cambian la etiqueta cuando `n_discordant_label > 0`;
- la guarda de 10 pares pasa a `MIN_CLEAN_PAIRS`, compartida con
  `format_parsing`.

**Consecuencias para citar los brazos.**

1. B3 sigue **cerrado con nota** y se cita **con cobertura**: acuerdo 0,987 sobre
   las ventanas que responden, `sd1` 0,004, `cov1` 0,155. El agregado es estable;
   lo que no es reproducible registro a registro es **qué ventanas se responden**
   (decidir frente a abstenerse), no la etiqueta.
2. Cualquier análisis **por ventana** que se cruzara entre jobs arrastraría ese
   ~12 % de ruido en la frontera decidir/abstenerse (el análisis de deriva, por
   ejemplo, se hace dentro de un corpus y no lo sufre, pero un corpus regenerado
   sí lo tendría).
3. El alcance no cambia: medido en el brazo de formato volátil, `medgemma:4b` en
   DREAMT `C3`. El brazo limpio que podría acotarlo sigue pendiente (§9.11.4).

### 9.12 Fase A de WESAD: preflight, comandos y lectura fijada (2026-11-29)

Fase A es la única del plan que **no necesita código nuevo en el barrido**: ya
soporta `--repetitions`, `--sample-windows` y `--representation`, y el analizador
distingue el corpus `_rep{R}` del de una pasada. Los cuatro brazos van sobre el
**diseño primario** (binario `schmidt`, sin temperatura) y heredan la guardia de
motor y la procedencia. La única pieza que faltaba era el **intervalo** del
ΔAUROC, que el analizador publica desde el 2026-11-29
(`--bootstrap-draws`, 2.000 remuestreos por sujeto).

#### Matriz confirmada con `--dry-run` (2026-11-29, código local)

| # | Brazo | Sujetos | Ventanas | `R` | Llamadas | Directorio | Tiempo |
|---|---|---|---:|---:|---:|---|---:|
| A1 | 7b numérico `C5` | S8–S10 | 12/sujeto | 20 | **720** | `degradation_binary_schmidt_notemp_rep20/qwen2_5_7b` | ~25 min |
| A2 | 7b numérico `C5` | 12 eval (S5–S17 sin S12) | 567 | 3 | **1.701** | `degradation_binary_schmidt_notemp_rep3/qwen2_5_7b` | ~1 h |
| A3 | 14b numérico `C5` | S5–S7 | 12/sujeto | 20 | **720** | `degradation_binary_schmidt_notemp_rep20/qwen3_14b` | ~1 h |
| A4 | 7b texto `C5` | 12 eval (S5–S17 sin S12) | 567 | 3 | **1.701** | `degradation_text_binary_schmidt_notemp_rep3/qwen2_5_7b` | ~1 h |

Total **4.842 llamadas**, ~3,5 h. Los cuatro dry-run devuelven exactamente esas
cifras (`estimated_llm_calls`), así que el reparto
`ventanas × condiciones × réplicas` está verificado antes de gastar GPU.

#### Preflight (terminal SSH; solo `ls`, `cat`, `grep`, `ollama`)

1. **Código desplegado.** `git -C ~/data/proyectos/ACL2027 log --oneline -1`
   debe mostrar el commit que contiene el analizador con el estrato estricto, y
   `git status --short` debe salir vacío. El arranque imprime ahora
   `código: <commit>`: si en el `.out` no aparece, el job corrió otro build.
2. **Motor.** `ollama --version` debe dar **0.40.6**, el de los corpus
   publicados. A1 reanuda sobre el corpus del piloto y la guardia aborta
   (código 2) si `model`, `model_digest` u `ollama_version` difieren: es lo
   correcto, porque un build nuevo es indistinguible de la varianza que se mide.
   Comprobación directa:
   `cat ~/data/proyectos/ACL2027/results/output/WESAD/PHASE2/degradation_binary_schmidt_notemp_rep20/qwen2_5_7b/run_provenance.json`
3. **Corpus del piloto intacto.**
   `ls ~/data/proyectos/ACL2027/results/output/WESAD/PHASE2/degradation_binary_schmidt_notemp_rep20/qwen2_5_7b/`
   debe listar `S5/S6/S7.responses.jsonl` y `run_provenance.json`. Si falta,
   A1 generaría solo S8–S10 y el informe saldría con 3 sujetos en vez de 6.
4. **Modelos.** `ollama list | grep -E 'qwen2.5:7b|qwen3:14b'`. El barrido
   **aborta** si el modelo no está instalado (no escribe `timeout`s cacheados).

#### Generación (cuatro comandos, uno por brazo)

```bash
~/data/launch_lsi.sh --proc run_ACL.sh --time 02:00:00 -- --proc GENERATE --experiment degradation --subject WESAD --model qwen2.5:7b --representation numeric --decision-mode binary --nonstress-variant schmidt --temperature exclude --conditions C5_total_both --subjects S8,S9,S10 --sample-windows 12 --repetitions 20
```

```bash
~/data/launch_lsi.sh --proc run_ACL.sh --time 03:00:00 -- --proc GENERATE --experiment degradation --subject WESAD --model qwen2.5:7b --representation numeric --decision-mode binary --nonstress-variant schmidt --temperature exclude --conditions C5_total_both --repetitions 3
```

```bash
~/data/launch_lsi.sh --proc run_ACL.sh --time 03:00:00 -- --proc GENERATE --experiment degradation --subject WESAD --model qwen3:14b --representation numeric --decision-mode binary --nonstress-variant schmidt --temperature exclude --conditions C5_total_both --subjects S5,S6,S7 --sample-windows 12 --repetitions 20
```

```bash
~/data/launch_lsi.sh --proc run_ACL.sh --time 03:00:00 -- --proc GENERATE --experiment degradation --subject WESAD --model qwen2.5:7b --representation text --decision-mode binary --nonstress-variant schmidt --temperature exclude --conditions C5_total_both --repetitions 3
```

#### Análisis (16 s–1 min cada uno, sin LLM, en nodo de cálculo)

```bash
srun --partition=A5000 --gres=gpu:1 --cpus-per-task=8 --mem=16G --time=00:20:00 --pty bash
```

Dentro de la sesión (`cd ~/data/proyectos/ACL2027` una vez):

```bash
.venv/bin/python main.py --proc EVALUATE --experiment degradation --subject WESAD --model qwen2.5:7b --representation numeric --repetitions 20 --decision-mode binary --nonstress-variant schmidt --output results/output/WESAD/PHASE2/repetitions_rep20_qwen2_5_7b_6subjects.json
```

```bash
.venv/bin/python main.py --proc EVALUATE --experiment degradation --subject WESAD --model qwen2.5:7b --representation numeric --repetitions 3 --decision-mode binary --nonstress-variant schmidt --output results/output/WESAD/PHASE2/repetitions_rep3_qwen2_5_7b_c5.json
```

```bash
.venv/bin/python main.py --proc EVALUATE --experiment degradation --subject WESAD --model qwen3:14b --representation numeric --repetitions 20 --decision-mode binary --nonstress-variant schmidt --output results/output/WESAD/PHASE2/repetitions_rep20_qwen3_14b_c5.json
```

```bash
.venv/bin/python main.py --proc EVALUATE --experiment degradation --subject WESAD --model qwen2.5:7b --representation text --repetitions 3 --decision-mode binary --nonstress-variant schmidt --output results/output/WESAD/PHASE2/repetitions_rep3_qwen2_5_7b_text_c5.json
```

El despachador resuelve el directorio con `resolve_repetitions_dir` (nunca cae
al corpus de una pasada) y con `--output` distinto para cada brazo no se pisa
ningún informe anterior.

#### Lectura fijada **antes** de medir

| Brazo | Pregunta | Cierra si | No cierra si |
|---|---|---|---|
| A1 | ¿El +0,064 de AUROC al promediar (`confidence.auroc_single_mean` → `auroc_aggregated`) se sostiene con 6 sujetos? | El IC 95 % por sujeto de `delta_aggregated_minus_single.auroc` **excluye 0** y conserva el signo positivo → se cita con 6 sujetos. | El IC incluye 0 → se cita solo como piloto de 3 sujetos y el +0,064 queda como indicio. |
| A2 | ¿El `R = 3` predeclarado basta a escala completa (567 ventanas)? | `acuerdo` ≥ 0,98 y `k(2pp)` ≤ 3 → regla confirmada. | `acuerdo` < 0,98 → se aplica la misma regla sin cambiarla (más réplicas en ese brazo). |
| A3 | ¿La **dispersión** de confianza predice errores mejor que su nivel (14b, única confianza graduada)? | Se une `windows[].confidence_std` con la etiqueta por id opaco y la dispersión ordena aciertos con AUROC > el de `confidence_mean` de la misma tabla. | La dispersión no supera al nivel → H2a se queda en el nivel y se reporta el nulo. |
| A4 | ¿El brazo textual tiene otra varianza y establece las inválidas de formato? | `acuerdo` ≥ 0,98 → cerrado con nota, citando `invál` junto a `cov1`. | `acuerdo` < 0,98 → el texto introduce varianza de **decisión**, no solo de formato. |

El ΔAUROC con IC se publica desde 2026-11-29 en
`confidence.delta_aggregated_minus_single.auroc` (`point`, `ci95`,
`n_subjects`, `draws`, `includes_zero`), remuestreando **sujetos** con
`--bootstrap-draws` (2.000 por defecto): el piloto daba dos puntos sueltos
(0,761 → 0,825) y esa cifra no se podía citar con intervalo.

Criterio de parada común (ya predeclarado en §9.1 y §4): un brazo con acuerdo
modal ≥ 0,98 **se cierra con nota** y no se escala a más sujetos.

#### La repetición 0 de A2/A4 se **genera**, no se copia

§9.3 admitía copiar la rep 0 desde el corpus base (mismo prompt, semilla 42)
para ahorrar 567 llamadas por brazo (~20 min). Se descarta: generar la rep 0
cuesta 20 min y regala un **control de reproducibilidad** rep 0 ↔ corpus
publicado con el mismo motor, que es justo lo que §9.11 mide en DREAMT y
PhysioNet. Copiar el registro dejaría ese control sin hacer y mezclaría un
corpus editado a mano con uno generado.

#### Estado de ejecución

| Brazo | Estado | Resultado |
|---|---|---|
| A1 | **hecho** (job 16737, 2026-11-29) | Δ **+0,032 [0,002; 0,068]** · acuerdo 0,955 · `k(2pp)=3` → **cierra** (§8.2.1) |
| A2 | **hecho** (job 16739, 2026-11-29) | Δ **+0,021 [0,007; 0,036]** (12 sujetos) · acuerdo 0,976 · `k(2pp)=1` → **cierra con desviación declarada** (§8.2.2) |
| A3 | **hecho** (2026-11-29) | acuerdo **1,000** · clasificador nulo (balanced 0,500) · Δ +0,125 [0; 0,256] **no citable** (§8.2.3) |
| A4 | **hecho** (job 16757, 2026-11-29) | acuerdo **0,990** pero balanced 0,523 · Δ +0,009 [−0,005; 0,031] nulo · 89 inválidas (§8.2.4) |
| A5 | **hecho** (2026-12-08) | `qwen3:8b` numérico `C5`, R=3, 1.701 llamadas, 0 inválidas · acuerdo **0,983** · `k(2pp)=1` → **cierra** (§8.2.6) |
| A6 | **hecho** (2026-12-08) | `qwen2.5:14b` numérico `C5`, R=3, 1.701 llamadas, 2 inválidas · acuerdo **0,999** · `k(2pp)=1` → **cierra** (§8.2.6) |

La Fase A original (A1–A4) está **completa**: 4.842 llamadas, 0 errores de
llamada. La extensión A5–A6 añade 3.402 llamadas y cierra las dos celdas nuevas.
El total de la campaña WESAD con repeticiones es **8.244 llamadas**. Resumen
comparado de A1–A4 en §8.2.5 y de A5–A6 en §8.2.6.

La desviación de A2 es de **redacción del criterio**, no de resultado: el
`acuerdo ≥ 0,98` de §4 se calibró con R=20 y **no es comparable** con R=3 (una
ventana que cambia una vez ya da 2/3); la parte que protege al agregado
(`k(2pp) ≤ 3`) se cumple con `sd1` = 0,001. Detalle en §8.2.2.



---

## 10. Varianza de `J` y `R` en coherencia (2026-12-28)

El corpus primario usa una repetición; la auditoría de repeticiones permite
acotar la varianza de las métricas de coherencia sin nuevas llamadas LLM.
`scripts/analyze_repetition_coherence.py` recalcula la coherencia condicionada
estricta (misma máscara de canales y mismo patrón derivado de `C0` que el
informe primario) por semilla en los dos brazos 7B con tres repeticiones en
`C5` (12 sujetos, 424 ventanas cada uno):

| Brazo (C5) | Semillas | `J` media ± sd | `R` media ± sd | `V` media ± sd | Cobertura | Acierto balanceado |
|---|---:|---:|---:|---:|---:|---:|
| 7B numérico | 3 | 0,723 ± 0,010 | 0,778 ± 0,010 | 0,819 ± 0,001 | 1,000 ± 0,000 | 0,717 ± 0,004 |
| 7B textual | 3 | 0,605 ± 0,007 | 0,756 ± 0,005 | 0,734 ± 0,005 | 0,999 ± 0,001 | 0,524 ± 0,007 |

La desviación entre semillas es del orden de una centésima y muy inferior a las
caídas reportadas en `C4`/`C5`; en 14B `C5` (30 ventanas, 20 semillas) la
decisión es determinista (acuerdo 1,000), de modo que la varianza de `J`/`R`
no se midió allí ni en Gemma 2. Los resultados se guardan en
`results/output/WESAD/PHASE2/repetition_coherence_report.json` y se citan en
Limitaciones y en el Apéndice D.3 del manuscrito. Límite: no es una réplica
del factorial completo ni una paráfrasis del prompt principal.

---

## 11. Réplica acotada de coherencia (ejecutada el 2026-12-28)

Diseño acordado el 2026-12-28 para cerrar la objeción de robustez estocástica
en el brazo textual de 14B y en la condición de referencia, sin repetir el
factorial completo ni llamadas ya hechas. **Estado: ejecutada y analizada**
(servidor `sirius`, Ollama 0.40.6, semillas 42–44; 3.402 llamadas nuevas por
brazo, 0 errores de transporte; job 18732 de 14B completado en 6 h 33 min;
job del 7B completado antes). En el 7B las 281 salidas con formato inválido
(8,3 %) se recuperaron con `apply_recovery` igual que en el corpus primario.

- **Semilla 42 reutilizada** del corpus primario; se generan solo las semillas
  nuevas **43 y 44** (`--seed 43 --repetitions 2`).
- **Brazos:** `qwen2.5:7b` textual y `qwen3:14b` textual, sobre el diseño
  primario (`--decision-mode binary --nonstress-variant schmidt --temperature
  exclude`, *few-shot* base, temperatura 0,3).
- **Condiciones:** `C0_clean`, `C4_total_eda`, `C5_total_both`.
- **Sujetos y ventanas:** los 12 de evaluación (S5–S17 sin S12) y todas sus
  ventanas (567; 424 entran al análisis tras descartar `meditation`).
- **Coste:** 567 ventanas × 3 condiciones × 2 semillas nuevas × 2 brazos =
  **6.804 llamadas** (3.402 por brazo; ≈2 h para 7B y algo más para 14B).
- **Salida aislada:** `--output-dir` bajo `results/output/WESAD/PHASE2/` (p. ej.
  `replica_coherence/qwen2_5_7b` y `.../qwen3_14b`); el corpus primario y los
  directorios `_rep3`/`_rep20` no se tocan. `main.py` ya reenvía `--seed` y
  `--output-dir` en `GENERATE --experiment degradation` (test en
  `tests/test_pipelines.py` y `tests/test_cli_arguments.py`).
- **Análisis:** bloque `replica` de `scripts/analyze_repetition_coherence.py`,
  que combina la semilla 42 del corpus primario con las semillas 43 y 44 de la
  réplica agrupando por `seed` (no por `repetition`), con media ± sd, acuerdo
  modal por ventana e IC bootstrap agrupados por sujeto para `J`, `R`,
  cobertura, acierto, `V` y `K`. Informe:
  `results/output/WESAD/PHASE2/repetition_coherence_report.json` (bloque
  `replica`). El corpus primario queda congelado.
- **No cubre:** Gemma 2, 14B numérico, paráfrasis completa del prompt ni el
  factorial completo.

### 11.1 Resultados

424 ventanas por condición y semilla; métricas `strict` (canales disponibles),
media ± sd poblacional entre las semillas 42, 43 y 44.

| Brazo | Cond. | `J` (media ± sd) | `R` (media ± sd) | Cobertura | `A_d` | `V` | `K` | Unánimes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 7B textual | C0 | 0,690 ± 0,007 | 0,821 ± 0,007 | 1,000 | 0,865 | 0,752 | 0,125 | 0,972 |
| 7B textual | C4 | 0,585 ± 0,042 | 0,737 ± 0,018 | 1,000 | 0,565 | 0,761 | 0,283 | 0,960 |
| 7B textual | C5 | 0,600 ± 0,005 | 0,736 ± 0,017 | 0,999 | 0,520 | 0,733 | 0,276 | 0,972 |
| 14B textual | C0 | 0,731 ± 0,009 | 0,786 ± 0,004 | 0,998 | 0,879 | 0,787 | 0,176 | 0,993 |
| 14B textual | C4 | 0,259 ± 0,025 | 0,692 ± 0,012 | 0,393 | 0,617 | 0,841 | 0,271 | 0,868 |
| 14B textual | C5 | 0,285 ± 0,018 | 0,775 ± 0,004 | 0,388 | 0,512 | 0,836 | 0,195 | 0,856 |

Lectura:

- **7B textual:** la caída C0→C4/C5 se mantiene en las tres semillas; toda la
  dispersión de `J` en C4 (rango 0,526–0,620) es menor que la caída media
  (0,105) y ninguna semilla acerca C4/C5 a C0. Las desviaciones de `R` y `K`
  son ≤ 0,029; cobertura 1,000.
- **14B textual:** `J` en C4/C5 cae a 0,234–0,309 desde 0,719–0,741 en C0 en
  todas las semillas; `R` condicionada no cae en C5 (0,775 ± 0,004) y la caída
  de `J` es de cobertura (C4/C5: 0,393/0,388 ± ~0,03, con abstención), no de
  coherencia entre afirmaciones disponibles. La varianza entre semillas es
  pequeña frente a la caída de `J`.
- **Acuerdo modal:** en 7B es 0,960–0,972 en las tres condiciones; en 14B es
  0,993 en C0, pero en C4/C5 el 0,868/0,856 incluye sobre todo **abstención
  unánime** (0,538/0,540): la decisión válida es unánime solo en 0,330/0,316 y
  el 0,132/0,144 de las ventanas reparte la decisión entre semillas.
- **Sin cambio de lectura:** las cifras del corpus primario (semilla 42) no se
  sustituyen; esta réplica acota la varianza de generación en brazos
  textuales, condiciones C0/C4/C5.
