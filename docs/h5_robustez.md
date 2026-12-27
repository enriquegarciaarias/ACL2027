# H5 · Blindaje de la coherencia (análisis exploratorio, 2026-12-12)

**Estado:** documento de blindaje y contraste de RQ2; la familia confirmatoria
de RQ2 (dos contrastes modelo × condición en coherencia) queda fijada en la
decisión de diseño del 2026-12-25 y el resto de análisis son exploratorios
sobre corpus ya generados; no cambia el preregistro de H5
([`h5_relevancia.md`](h5_relevancia.md)) ni el de suficiencia
([`h5_suficiencia.md`](h5_suficiencia.md)). No hay llamadas nuevas al LLM.
**Corpus:** diseño primario binario `schmidt` sin temperatura, 424 ventanas por
condición y 12 sujetos de evaluación; brazos 7b/14b × numérico/textual.
**Script:** `scripts/analyze_h5_robustness.py`.
**Salida:** `results/output/WESAD/PHASE2/h5_robustness.json`.
**Pruebas:** `tests/test_h5_robustness.py` (15 casos; suite completa 1.071).

> **Decisión de diseño (2026-12-25).** La familia confirmatoria de RQ2 queda
> formada por los **dos contrastes modelo × condición en coherencia** (`14b−7b`
> por sujeto en `C0→C5`, uno por representación; Holm sobre dos). La interacción
> representación × condición y la tasa de contrarias se reportan como
> descriptivas. Se registra aquí como decisión tomada durante la experimentación;
> no cambia corpus, cifras, llamadas ni `config.json`.

Este documento reúne los controles que la revisión de H5 pidió antes de dar la
hipótesis por blindada: constructo del no-estrés, interacción formal, nulo de
firma, cotas de suficiencia y estabilidad por repetición. La lectura separa la
familia confirmatoria de RQ2 del blindaje exploratorio y de los contrastes
descriptivos.

---

## 1. Qué se mide y qué no

| Análisis | Pregunta | Estatus |
|---|---|---|
| RQ2 primaria (modelo × condición, coherencia) | ¿el cambio C0→C5 de coherencia difiere entre 14b y 7b dentro de cada representación? | **confirmatoria** (dos contrastes; decisión de diseño 2026-12-25) |
| `stress` vs `baseline` | ¿el resultado depende de que `non-stress` incluya `amusement`? | exploratoria |
| Interacción formal | ¿la diferencia textual−numérico en C5−C0 es distinta de cero? | descriptiva |
| Nulo de firma | ¿el cambio C0→C5 sobrevive si se permuta la tabla de signos? | exploratoria |
| Cotas de Manski | ¿la brecha de suficiencia sobrevive a la abstención asimétrica? | exploratoria |
| Repeticiones | ¿la pauta de C5 se repite en tres muestras del mismo prompt? | exploratoria |
| Auditoría humana | ¿un anotador humano coincide con el validador? | **cancelada** (bloque B; falta de tiempo) |
| Suficiencia forzada | ¿la brecha se mantiene sin opción de abstenerse? | **pendiente** (bloque C) |

No se toca el prompt, la escala, la firma ni las condiciones. El análisis
reutiliza los claims y las decisiones guardados.

**Independencia de la verdad.** La tasa de coherencia (`coherence_rate`) se
calcula sobre **todas** las afirmaciones con firma que toman partido, sin usar
la etiqueta `supported`/`contradicted`; es la métrica primaria de H5. La
proporción de **contrarias** (`against_supported_share`) sí usa la etiqueta de
verdad y se restringe a las afirmaciones que la regla marca como verdaderas. En
las tablas de este documento, «contrarias» significa siempre
`against_supported_share`; «coherencia», `coherence_rate`.

---

## 2. Métodos

### 2.1 Filas claim × decisión

Cada respuesta se descompone en filas por claim con firma. Se conserva:

- la **firma fisiológica** de la métrica (`+1`/`−1`) y la **dirección declarada**
  (`increase`/`decrease`/`stable`);
- la **decisión** (`stress`/`non-stress`/`abstain`) y su lado;
- la **etiqueta de verdad de la regla** (`supported`/`contradicted`/`unsupported`)
  y la **coherencia** con la decisión (`coherent`/`contrary`/`neutral`);
- la etiqueta real (`stress`/`baseline`/`amusement`) y el sujeto.

Las métricas y el filtro de variante son los mismos del informe primario:
`claim_coherence` con el conjunto `primary` (12 features) y
`filter_primary_variant(..., "schmidt")` (excluye `meditation`). Los
agregados coinciden con las cifras publicadas a tres decimales en las celdas de
control (C0 y C5 de los cuatro brazos). Esa coincidencia confirma que las
cifras publicadas de coherencia usan **todas** las afirmaciones con firma, no
solo las verdaderas según la regla; la versión restringida a verdaderas da una
caída aún mayor en el 7b textual (0,710 → 0,284) y una subida mayor en el 14b
textual (0,693 → 0,885).

### 2.2 Constructo: `stress` vs `baseline`

Se repite el agregado restringiendo las filas a etiquetas reales
`stress` y `baseline`, y se desglosa por clase verdadera
(`baseline`/`amusement`). Si el resultado se mantiene, no es un artefacto de
que `amusement` esté en `non-stress`.

### 2.3 Contraste confirmatorio e interacción formal

Para la familia confirmatoria de RQ2 se calcula, por sujeto, la diferencia
`ΔR_14b − ΔR_7b` dentro de cada representación (numérica y textual), donde
`ΔR = R(C5) − R(C0)`. Se prueba con Wilcoxon y permutación de signos (20.000),
con IC bootstrap (10.000) y LOSO; se aplica Holm sobre los dos p de Wilcoxon.

La interacción formal representación × condición se conserva como contraste
descriptivo. Para cada brazo y sujeto se calcula el cambio C0→C5 de la métrica
(tasa de coherencia o proporción de afirmaciones verdaderas contrarias). El
contraste de interacción es

$$
\Delta_{\text{int}} = \Delta_{\text{textual}} - \Delta_{\text{numérico}},
\qquad
\Delta_b = m_b(\cond{C5}) - m_b(\cond{C0}).
$$

Se prueba con:

- **bootstrap por sujeto** (10.000 remuestreos) para el IC 95 %;
- **Wilcoxon signed-rank** sobre los 12 (o 10/11) valores pareados;
- **permutación de signos** (20.000) sobre el vector de diferencias;
- **LOSO**: se recalcula la media retirando cada sujeto, para ver si un sujeto
  domina el resultado.

Un sujeto entra si tiene al menos 30 claims en el denominador de la métrica en
**ambas** condiciones. En el 14b, S6 y S7 quedan fuera de la proporción de
contrarias (26 y 20 claims verdaderos en C5) y S7 de la tasa de coherencia (25
pares decididos): es consecuencia de la retirada del 14b en C5, no de un fallo
del corpus.

### 2.4 Nulo de firma

Se conservan las decisiones y los claims y se **permuta la tabla de signos**
entre las 12 features primarias, manteniendo 10 positivos y 2 negativos. La
estadística es el **cambio C0→C5** de la métrica bajo la misma tabla permutada;
así el nulo responde «¿el cambio depende de la asignación concreta de signos?».
Se informan 2.000 permutaciones, la media y el IC 95 % del nulo, la proporción de
permutaciones que conserva el signo observado (consistencia de dirección) y el
p-valor bilateral. El esquema `flip` (voltear cada signo con probabilidad 1/2)
se incluye como control; no es el primario.

### 2.5 Cotas de Manski de suficiencia

Los brazos `cited` y `random` pueden abstenerse de forma asimétrica (0 frente a
5/63/65 en el 7b para `C0`/`C4`/`C5`; 33/281/324 en el 14b). La brecha publicada
se calcula solo sobre
ventanas con las dos ramas decididas; para no depender de esa selección se
acota el acuerdo de cada rama sobre **todas** las ventanas con objetivo:

- cota inferior: las abstenciones cuentan como fallo;
- cota superior: las abstenciones cuentan como acierto.

El denominador es el número de ventanas publicadas válidas con decisión
publicada no nula y subconjunto disponible (se excluyen inválidas publicadas,
abstenciones publicadas y ventanas sin subconjunto). Las abstenciones de una
rama se cuentan como fallo en la cota inferior y como acierto en la superior;
las salidas inválidas de una rama se cuentan como fallo en ambas. La brecha
acotada es `[cited_lower − random_upper; cited_upper − random_lower]`. Si el
intervalo excluye el cero, el signo del efecto es robusto a la abstención; si
lo incluye, la brecha publicada no es concluyente.

### 2.6 Estabilidad por repetición

Se usan los corpus `degradation_*_schmidt_notemp_rep3` de C5 (7b numérico y
textual; 424 ventanas × 3 repeticiones). Se agrega por repetición y se mide:

- la dispersión intrasujeto de la proporción de contrarias entre repeticiones;
- el rango del agregado entre repeticiones;
- la proporción de ventanas con alguna afirmación contraria en **alguna** y en
  **todas** las repeticiones.

No se comparan con C0 porque el corpus `rep3` solo contiene C5; la comparación
con C0 publicada se declara como referencia, no como contraste pareado.

---

## 3. Resultados

### 3.1 Constructo: el resultado no depende de `amusement`

Tasa de coherencia / proporción de afirmaciones verdaderas contrarias, C0 y C5:

| Brazo | C0 coh. | C0 contr. | C5 coh. | C5 contr. | C5 coh. (`stress`/`baseline`) | C5 contr. (`stress`/`baseline`) |
|---|---:|---:|---:|---:|---:|---:|
| 7b numérico | 0,631 | 0,321 | 0,633 | 0,354 | 0,620 | 0,364 |
| 7b textual | 0,691 | 0,247 | 0,385 | 0,704 | 0,407 | 0,682 |
| 14b numérico | 0,631 | 0,294 | 0,751 | 0,191 | 0,742 | 0,200 |
| 14b textual | 0,688 | 0,267 | 0,826 | 0,112 | 0,803 | 0,125 |

Desglose de C5 por clase verdadera (coherencia / contrarias):

| Brazo | `baseline` | `amusement` |
|---|---:|---:|
| 7b numérico | 0,628 / 0,332 | 0,700 / 0,304 |
| 7b textual | 0,334 / **0,815** | 0,282 / **0,806** |
| 14b numérico | 0,746 / 0,189 | 0,790 / 0,153 |
| 14b textual | 0,806 / 0,118 | 0,932 / 0,053 |

Lectura: en el 7b textual, la degradación de C5 aparece **dentro de las dos
clases** de no-estrés (0,815 en `baseline`, 0,806 en `amusement`), no solo en
`amusement`. El 14b textual mejora en las dos (0,118/0,053). La conclusión de H5
no depende de la composición `baseline + amusement`.

### 3.2 Contraste modelo × condición e interacción descriptiva

**Familia confirmatoria (dos contrastes en coherencia, `14b−7b` de `C5−C0`).**

| Representación | n | Diferencia | IC 95 % | p Wilcoxon | p Holm | p permutación | LOSO |
|---|---:|---:|---|---:|---:|---:|---|
| numérica | 12 | **+0,126** | [+0,067; +0,180] | 0,007 | 0,007 | 0,004 | [+0,112; +0,147] |
| textual | 11 | **+0,449** | [+0,370; +0,531] | 0,001 | 0,002 | 0,001 | [+0,419; +0,472] |

Ambos sobreviven a Holm (dos contrastes) y superan 0,05 en magnitud; en textual,
S7 queda excluido del 14b (n = 11). RQ2 se apoya.

**Interacción descriptiva representación × condición (textual − numérico).**
Contraste `textual − numérico` de C5−C0, sujeto a sujeto:

| Modelo | Métrica | n | Interacción | IC 95 % | p Wilcoxon | p permutación | LOSO |
|---|---|---:|---:|---|---:|---:|---|
| qwen2.5:7b | contrarias | 12 | **+0,396** | [+0,312; +0,486] | <0,001 | <0,001 | [+0,369; +0,418] |
| qwen2.5:7b | coherencia | 12 | **−0,294** | [−0,353; −0,239] | <0,001 | <0,001 | [−0,306; −0,279] |
| qwen3:14b | contrarias | 10 | **−0,052** | [−0,086; −0,025] | 0,002 | 0,002 | [−0,056; −0,038] |
| qwen3:14b | coherencia | 11 | +0,016 | [−0,023; +0,061] | 0,83 | 0,51 | [+0,001; +0,025] |

- En el 7b, el efecto es grande y ningún sujeto lo sostiene solo (LOSO
  +0,369/+0,418 para contrarias; −0,306/−0,279 para coherencia).
- En el 14b, la representación textual **reduce** la proporción de contrarias
  más que la numérica (−0,052), pero la tasa de coherencia no cambia
  (+0,016, IC incluye 0). El 14b no mejora la coherencia **más que el numérico**:
  cambia la proporción de contrarias y, sobre todo, se retira de `stress`.
- El contraste es intrasujeto: no depende de comparar medias agregadas de
  sujetos distintos.
- Esta interacción es **descriptiva** y no forma parte de la familia
  confirmatoria de RQ2. El contraste confirmatorio es el de la tabla anterior;
  las 40 + 40 celdas por condición y las 64 de sensibilidad son descriptivas;
  H5′ y la auditoría AUROC quedan fuera del veredicto (ver
  [`h1_inferencia.md`](h1_inferencia.md)).

### 3.3 Nulo de firma: el cambio sobrevive a la tabla permutada

Contraste C0→C5 bajo 2.000 permutaciones de la tabla de signos (esquema
`permute`):

| Brazo | Métrica | Observado | Media nula | IC 95 % nulo | Consistencia de dirección | p bilateral |
|---|---|---:|---:|---|---:|---:|
| 7b numérico | contrarias | +0,033 | +0,080 | [−0,022; +0,190] | 0,911 | 0,391 |
| 7b numérico | coherencia | +0,002 | −0,056 | [−0,176; +0,075] | 0,184 | 0,369 |
| 7b textual | contrarias | +0,458 | +0,305 | [−0,040; +0,498] | **0,919** | 0,185 |
| 7b textual | coherencia | −0,306 | −0,227 | [−0,402; +0,082] | **0,842** | 0,643 |
| 14b numérico | contrarias | −0,103 | −0,059 | [−0,235; +0,142] | 0,756 | 0,690 |
| 14b numérico | coherencia | +0,120 | +0,095 | [−0,065; +0,262] | 0,862 | 0,844 |
| 14b textual | contrarias | −0,156 | −0,093 | [−0,223; +0,083] | **0,874** | 0,621 |
| 14b textual | coherencia | +0,139 | +0,111 | [−0,028; +0,216] | 0,935 | 0,756 |

Lectura: la **dirección** del cambio C0→C5 se conserva en 84–92 % de las tablas
permutadas para el 7b textual y en 87–94 % para el 14b textual. El valor
observado no es extremo frente al nulo (p ≈ 0,19–0,64): la **tabla exacta** no
es la fuente del efecto; lo que cambia es la relación entre las direcciones
afirmadas y la decisión. Es un resultado a favor de la robustez del fenómeno y
en contra de una lectura “la firma concreta lo produce”. El 7b numérico no
muestra un cambio de coherencia (0,002) y su consistencia de dirección es baja
(0,184): no hay efecto que blindar, en línea con la H5 publicada.

### 3.4 Suficiencia: C4 resiste, C5 no

Cotas de Manski de la brecha `cited − random` sobre todas las ventanas con
objetivo:

| Modelo | Condición | n objetivo | Brecha puntual | Cotas Manski | ¿Excluye 0? |
|---|---|---:|---:|---|---|
| 7b | C0 | 424 | +0,138 | [+0,125; +0,137] | sí |
| 7b | C4 | 423 | +0,433 | [+0,220; +0,369] | sí |
| 7b | C5 | 424 | +0,097 | [−0,071; +0,083] | **no** |
| 14b | C0 | 424 | +0,229 | [+0,130; +0,222] | sí |
| 14b | C4 | 363 | −0,024 | [−0,780; −0,006] | sí (negativa marginal) |
| 14b | C5 | 357 | 0,000 | [−0,908; 0,000] | no |

Lectura:

- La brecha de **C4 del 7b** (+0,433) es robusta: incluso en el peor caso de
  abstención del control, la cota inferior es +0,220. Es el resultado fuerte de
  suficiencia.
- La brecha de **C5 del 7b** (+0,097) **no** es robusta: el control se abstiene
  en 65 ventanas y la cota inferior es −0,071. No se puede usar como evidencia
  de que lo citado baste en C5; la lectura publicada ya decía que el IC incluye
  cero, y estas cotas lo confirman sin depender del emparejamiento.
- La **C4 del 14b** tiene signo negativo robusto, pero el efecto es minúsculo
  (−0,024) y el control se abstiene en 281 de 363 ventanas: se publica como
  “no interpretable”, no como evidencia de que el control gane.
- La **C5 del 14b** no es estimable: 324 abstenciones y 3 salidas inválidas del
  control, con 30 ventanas emparejadas. Las cotas cubren casi todo el rango
  ([−0,908; 0,000]) y no permiten afirmar el signo.

### 3.5 Estabilidad por repetición (C5)

Tres repeticiones del mismo prompt y condición C5:

| Brazo | Coherencia (rep 0/1/2) | Contrarias (rep 0/1/2) | SD intrasujeto | Rango agregado | Ventanas con contraria (alguna / todas) |
|---|---|---:|---:|---:|---:|
| 7b numérico | 0,639 / 0,631 / 0,633 | 0,346 / 0,355 / 0,350 | 0,019 | 0,346–0,355 | 77,4 % / 65,8 % |
| 7b textual | 0,431 / 0,434 / 0,438 | 0,681 / 0,687 / 0,675 | 0,021 | 0,675–0,687 | **98,0 % / 91,0 %** |

Lectura: la pauta de C5 del 7b textual es estable: en el 91 % de las ventanas
hay al menos una afirmación contraria en **las tres** repeticiones. El nivel es
algo menor que el corpus principal (0,675–0,687 frente a 0,704) porque el
corpus `rep3` tiene menos claims por respuesta, pero la dirección y la magnitud
se mantienen. El numérico se queda en 0,346–0,355 y no muestra la degradación
textual.

### 3.6 Cuadro 2 × 2: decisión × dirección mayoritaria de los claims

Conteo de respuestas por lado de la decisión y mayoría de claims (C0 → C5).
“A favor” = más claims coherentes que contrarios; “en contra” = más contrarios
que coherentes; “mixto” = empate.

| Brazo | Decisión | C0 a favor | C0 en contra | C5 a favor | C5 en contra |
|---|---|---:|---:|---:|---:|
| 7b numérico | `stress` | 132 | 3 | 98 | 75 |
| 7b numérico | `non-stress` | 138 | 104 | 172 | 15 |
| 7b textual | `stress` | 166 | 10 | 156 | **235** |
| 7b textual | `non-stress` | 105 | 78 | 9 | 1 |
| 14b numérico | `stress` | 116 | 0 | 1 | 0 |
| 14b numérico | `non-stress` | 127 | 138 | 320 | 9 |
| 14b textual | `stress` | 136 | 0 | 0 | 0 |
| 14b textual | `non-stress` | 147 | 106 | 173 | 0 |

Los mixtos se omiten de la tabla (7b numérico C5: 45 en `stress`, 19 en
`non-stress`; 7b textual C5: 21 en `stress`, 2 en `non-stress`; 14b numérico C5:
27 en `non-stress`; 14b textual C5: 6 en `non-stress` y 1 en `stress`).

Lectura: el caso H5 no es “el modelo decide `stress` y no dice nada”. En el 7b
textual C5, **235 respuestas deciden `stress` con mayoría de claims en contra**
frente a 156 con mayoría a favor. En el 14b, la política es la contraria: casi
todo C5 es `non-stress` con claims a favor (173) y sin `stress`. El cuadro
separa la decisión de la dirección de los claims y hace visible la divergencia
que H5 mide.

---

## 4. Lectura conjunta

1. **H5 no es un artefacto de `amusement`.** La caída del 7b textual C5 se
   reproduce en `baseline` (0,815 de contrarias) y en `amusement` (0,806), y el
   contraste formal con `stress` vs `baseline` da +0,360 [+0,275; +0,452] para
   contrarias y −0,252 [−0,326; −0,185] para coherencia (7b; p < 0,001).
2. **El contraste confirmatorio separa a los modelos en coherencia.** El 14b
   cambia +0,126 (numérico, n = 12) y +0,449 (textual, n = 11) más que el 7b,
   ambos con `p_Holm ≤ 0,007`. Descriptivamente, la interacción textual−numérico
   es grande en el 7b (+0,396 de contrarias; −0,294 de coherencia) y no la
   sostiene un sujeto (LOSO). En el 14b, la interacción es negativa y
   significativa para contrarias (−0,052), pero no para coherencia (+0,016, IC
   incluye 0): el 14b no mejora la coherencia más que el numérico, cambia la
   proporción de contrarias y se retira de `stress`.
3. **La tabla de signos no es la causa del cambio.** La dirección del contraste
   C0→C5 sobrevive en 84–92 % de las tablas permutadas (7b textual) y en
   87–94 % (14b textual). El efecto no depende de la asignación exacta de
   signos; depende de las direcciones que el modelo afirma.
4. **La suficiencia tiene un resultado robusto y otro no.** C4 del 7b resiste
   las cotas de Manski ([+0,220; +0,369]); C5 del 7b no ([−0,071; +0,083]).
   La lectura pública debe decir que la brecha de C5 no es concluyente, no solo
   que su IC incluye cero.
5. **C5 es estable entre repeticiones** en el 7b textual (91 % de ventanas con
   contraria en las tres), y el numérico no muestra la degradación.
6. **Lo que sigue pendiente.** La auditoría humana de claims (bloque B) **se
   cancela por falta de tiempo**; la suficiencia forzada sin abstención (bloque
   C) y la validación externa de H5 (bloque D) siguen abiertas. Sin B, la
   veracidad de las afirmaciones se presenta como una regla determinista, no como
   verdad humana; la tasa de coherencia principal no depende de esa etiqueta. Sin
   C, la brecha de C5 no se puede separar del todo de la abstención.

---

## 5. Reproducción

```bash
.venv/bin/python scripts/analyze_h5_robustness.py \
    --permutations 2000 \
    --output results/output/WESAD/PHASE2/h5_robustness.json
.venv/bin/python -m pytest tests/test_h5_robustness.py -q
```

El script no llama al LLM y no modifica los informes publicados. Los corpus de
entrada son los del diseño primario (`degradation_binary_schmidt_notemp` y
`degradation_text_binary_schmidt_notemp`) más los `rep3` de C5.

La extensión de RQ2 a una segunda familia (`gemma2:27b`) usa el mismo
instrumento con `--extension gemma2:27b` y escribe
`h5_robustness_gemma2_27b.json`; su preregistro y resultado están en
[`h5_rq2_gemma.md`](h5_rq2_gemma.md). La extensión ejecutada el 2026-12-17 describe primero el efecto de condición por
brazo: la coherencia agregada de `gemma2:27b` pasa de 0,782 a 0,741 y 0,820
(numérico) y de 0,751 a 0,727 y 0,763 (textual), con cambios medios `C0→C5` de
+0,046 [−0,012; +0,104] y +0,031 [−0,007; +0,072] y contrarias próximas a
cero; el efecto es pequeño y no monotónico, lejos del colapso textual del 7b
(−0,293 de coherencia; +0,439 de contrarias) y cerca del 14b. Como dato
adicional, el contraste preregistrado **no detecta interacción** en los dos
contrastes principales: coherencia −0,015 [−0,086; +0,048] (`p` de permutación
0,707) y contrarias verdaderas −0,006 [−0,056; +0,051] (`p` 0,827), con n = 12
por métrica y Holm = 1,00; no cambia la familia confirmatoria ni el veredicto
primario de RQ2. El grid se completó en `C1`/`C2` en ambas representaciones
(2026-12-20): la interacción de la extensión sigue midiéndose en `C0→C5`; las celdas
nuevas son descriptivas y la coherencia de Gemma 2 recorre
0,782/0,864/0,655/0,741/0,820 (numérico) y
0,751/0,798/0,711/0,727/0,763 (textual), sin el colapso del 7b textual.
