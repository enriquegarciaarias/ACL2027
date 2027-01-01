# H5 · Auditoría de errores y composición de la veracidad (exploratorio, 2026-12-12)

**Estado:** auditoría ejecutada sobre el corpus completo (job 17789, servidor,
2026-12-12) y copiada a `results/output/WESAD/PHASE2/h5_audit.json`. El bloque
H5′ se añadió el 2026-12-12 y el 2027-01-01 se recalcularon todos los IC con
2.000/2.000 remuestreos (sin cambios en los valores puntuales). El JSON canónico
conserva la suficiencia exacta del job 17789: la ejecución local de 2027-01-01
no dispone de las respuestas por rama y usaría la cota, así que se injertó el
bloque exacto del job 17789. Las cifras ya publicadas de AUROC y veracidad
coinciden exactamente. **Las cifras de este documento son las definitivas de la
auditoría**; sustituyen a las provisionales locales.
**Corpus:** diseño primario binario `schmidt` sin temperatura, 424 ventanas por
condición y 12 sujetos de evaluación; brazos 7b/14b × numérico/textual. Los
corpus de repeticiones solo cubren C5 (y C0/C5 en el 14b de 5 repeticiones).
**Script:** `scripts/analyze_h5_audit.py`.
**Salida:** `results/output/WESAD/PHASE2/h5_audit.json`.
**Pruebas:** `tests/test_h5_audit.py`.

Este análisis responde a cuatro puntos de la revisión que no estaban medidos:
¿la coherencia detecta errores de decisión?, ¿el 277/286 de suficiencia es un
artefacto del prior de etiqueta?, ¿la subida de veracidad en C4/C5 es
comparable entre condiciones? y ¿la coherencia aporta algo sobre la veracidad?

---

## 1. Qué se mide y qué no

| Análisis | Pregunta | Estatus |
|---|---|---|
| AUROC de coherencia | ¿la coherencia por ventana ordena aciertos por encima de errores? | exploratorio |
| AUROC de confianza | ¿la confianza verbalizada ordena mejor o peor? | exploratorio |
| AUROC de repeticiones | ¿la estabilidad entre repeticiones detecta errores? | exploratorio |
| Suficiencia estratificada | ¿la rama aleatoria también acierta `stress` en el estrato P3? | exploratorio |
| Composición de veracidad | ¿cambia el tipo de claim entre condiciones? | exploratorio |
| H5′: coherencia vs veracidad | ¿la coherencia aporta sobre la veracidad para predecir el acierto? | exploratorio (hipótesis reformulada) |

No se cambia el prompt, la escala, la firma, las condiciones ni la definición
de H5. No hay llamadas nuevas al LLM. La coherencia de ventana usa la misma
definición publicada: `confirming / (confirming + against)`; los claims neutros
no entran en el denominador y las ventanas sin claims con firma quedan fuera
del AUROC.

**Independencia de la verdad.** El AUROC usa la etiqueta real solo para decir si
la decisión es correcta; la puntuación de coherencia se calcula sin mirar esa
etiqueta. La confianza es la probabilidad verbalizada (0–100 / 100).

---

## 2. Métodos

### 2.1 AUROC y comparación con confianza

Para cada brazo y condición:

- **AUROC de coherencia**: `P(coherencia de una ventana correcta > coherencia
  de una ventana incorrecta)`, con empates a 0,5. `auroc_error = 1 −
  auroc_correct`.
- **AUROC de confianza**: misma cuenta con la confianza verbalizada.
- **IC 95 %**: bootstrap por sujeto (2.000 remuestreos), no por ventana.
- **Incremental**: AUROC con validación cruzada agrupada por sujeto de
  confianza, confianza+coherencia y coherencia sola. `delta_auroc` mide si la
  coherencia añade algo a la confianza.
- **H5′ (incremental sobre la veracidad)**: la misma validación cruzada, con la
  veracidad de ventana (`supported / claims`) como puntuación base y la
  coherencia como añadido. `delta_auroc` es ahora la diferencia entre
  AUROC(veracidad+coherencia) y AUROC(veracidad). El IC 95 % se obtiene
  remuestreando **sujetos** (2.000 remuestreos; cada remuestreo reajusta la
  logística en los pliegues). El falsador es un IC que incluye el cero o un
  incremento inferior al margen de 0,05.
- **Por clase verdadera**: se repite el AUROC dentro de `truth=stress` y
  `truth=non-stress`. Es imprescindible: un AUROC global puede cancelar dos
  señales opuestas.

### 2.2 Repeticiones

Se agrupa por `(sujeto, condición, ventana)` y se calcula la decisión
mayoritaria, la proporción modal (`modal_share`), la coherencia media y la
confianza media. El AUROC usa la corrección de la decisión mayoritaria. La
estabilidad entre repeticiones es una alternativa a la confianza: si el modelo
responde igual siempre, `modal_share≈1`; no informa de si acierta.

### 2.3 Suficiencia estratificada

P3 se define en C4/C5 como las ventanas con decisión completa `stress` y verdad
`non-stress`. La pregunta es si la rama **aleatoria** también elige `stress` en
ese mismo estrato. Si el control aleatorio eligiera `stress` con la misma
frecuencia, el 277/286 sería un efecto del prior de etiqueta, no de la
evidencia citada.

- Si existen las respuestas `cited`/`random`, se calcula exacto por ventana.
- Si faltan, se usa el informe y una **cota superior**: si la rama aleatoria
  solo dijo `stress` en `k` ventanas de todo C4+C5, en el estrato P3 no puede
  decir más de `k`. La cota no sustituye al cálculo exacto, pero decide si el
  277/286 puede ser un artefacto. En esta ejecución existían, así que el cálculo
  es exacto.

### 2.4 Composición de la veracidad

Cada claim se clasifica por condición, canal, etiqueta real y tramo de `|z|`
(`0–0,2`, `0,2–0,5`, `0,5–1`, `1–2`, `≥2`). Se informa el volumen de claims,
la veracidad (`supported / total`), la proporción de contradichas y el acierto
direccional. La veracidad agregada no es comparable si cambia la mezcla de
tramos o canales.

---

## 3. Resultados (servidor, job 17789)

> **Origen:** cifras de la ejecución en servidor (job 17789) sobre el corpus
> completo. La suficiencia es **exacta** porque están las respuestas por rama.

### 3.1 AUROC global

| Brazo | Condición | n | AUROC coherencia | AUROC confianza | Δ(conf+coh) |
|---|---|---:|---:|---:|---:|
| 7b numérico | C0 | 423 | 0,501 | 0,537 | −0,123 |
| 7b numérico | C1 | 424 | 0,618 | 0,503 | +0,106 |
| 7b numérico | C2 | 423 | 0,481 | 0,540 | +0,085 |
| 7b numérico | C4 | 424 | **0,677** | 0,513 | +0,152 |
| 7b numérico | C5 | 424 | **0,771** | 0,511 | +0,246 |
| 7b textual | C0 | 424 | 0,480 | 0,514 | +0,030 |
| 7b textual | C1 | 424 | 0,571 | 0,513 | +0,036 |
| 7b textual | C2 | 424 | 0,414 | 0,500 | +0,132 |
| 7b textual | C4 | 424 | **0,626** | 0,500 | +0,115 |
| 7b textual | C5 | 424 | **0,727** | 0,500 | +0,208 |
| 14b numérico | C0 | 423 | 0,645 | **0,867** | −0,095 |
| 14b numérico | C1 | 424 | 0,663 | **0,896** | −0,090 |
| 14b numérico | C2 | 330 | 0,801 | 0,781 | −0,014 |
| 14b numérico | C4 | 363 | 0,539 | 0,731 | −0,056 |
| 14b numérico | C5 | 357 | 0,516 | 0,755 | −0,105 |
| 14b textual | C0 | 423 | 0,450 | **0,818** | −0,034 |
| 14b textual | C1 | 422 | 0,545 | **0,828** | −0,009 |
| 14b textual | C2 | 32 | — | — | — |
| 14b textual | C4 | 184 | 0,497 | 0,664 | −0,004 |
| 14b textual | C5 | 180 | 0,570 | 0,584 | −0,058 |

Lectura ingenua: en el 7b la coherencia separa aciertos de errores en C4/C5 y
la confianza se queda en el azar; en el 14b ocurre lo contrario, con la
confianza en 0,82–0,90 en C0/C1 y la coherencia en 0,45–0,66. Pero el AUROC
global esconde dos señales opuestas y no debe leerse sin el desglose por clase.
El `n` es el de ventanas con claims que toman partido; `C2` del 14b textual
solo deja 32 ventanas y no es estimable.

### 3.2 AUROC por clase verdadera

| Brazo | Condición | Verdad | Aciertos | Errores | AUROC coherencia |
|---|---|---|---:|---:|---:|
| 7b numérico | C0 | `stress` | 115 | 12 | **0,961** |
| 7b numérico | C0 | `non-stress` | 269 | 27 | **0,268** |
| 7b numérico | C4 | `stress` | 109 | 18 | 0,375 |
| 7b numérico | C4 | `non-stress` | 123 | 174 | **0,743** |
| 7b numérico | C5 | `stress` | 105 | 22 | **0,354** |
| 7b numérico | C5 | `non-stress` | 184 | 113 | **0,873** |
| 7b textual | C0 | `stress` | 122 | 5 | **0,918** |
| 7b textual | C0 | `non-stress` | 232 | 65 | 0,343 |
| 7b textual | C4 | `stress` | 127 | 0 | — |
| 7b textual | C4 | `non-stress` | 32 | 265 | **0,733** |
| 7b textual | C5 | `stress` | 126 | 1 | 0,040 |
| 7b textual | C5 | `non-stress` | 11 | 286 | **0,812** |
| 14b numérico | C0 | `stress` | 104 | 23 | **0,993** |
| 14b numérico | C0 | `non-stress` | 283 | 13 | **0,202** |
| 14b numérico | C4 | `stress` | 3 | 64 | 0,539 |
| 14b numérico | C4 | `non-stress` | 296 | 0 | — |
| 14b numérico | C5 | `stress` | 1 | 62 | 0,202 |
| 14b numérico | C5 | `non-stress` | 294 | 0 | — |
| 14b textual | C0 | `stress` | 108 | 18 | **0,989** |
| 14b textual | C0 | `non-stress` | 268 | 29 | 0,108 |
| 14b textual | C4 | `stress` | 5 | 14 | 0,629 |
| 14b textual | C4 | `non-stress` | 165 | 0 | — |
| 14b textual | C5 | `stress` | 1 | 13 | 0,000 |
| 14b textual | C5 | `non-stress` | 166 | 0 | — |

La señal no es «detectar errores» en general, y su dirección **cambia con la
condición**:

- En **`C0`/`C1`** la coherencia detecta **estrés perdido**: ordena bien los
  aciertos de `stress` (0,92–0,99 en los cuatro brazos) y mal los de
  `non-stress` (0,11–0,34 en `C0`).
- En **`C4`/`C5` del 7b** la coherencia detecta sobre todo **falsos estrés**:
  ventanas `non-stress` en las que el modelo decide `stress` pese a que sus
  claims apuntan a `non-stress` (0,873 en C5 numérico; 0,812 en C5 textual),
  mientras en las ventanas que **sí son estrés** es **anti-predictiva** (0,354
  en C5 numérico). En el 7b textual solo hay un estrés fallado, así que 0,040
  no es una estimación estable.
- En `C0` el AUROC global (0,501) cancela dos señales fuertes y opuestas
  (0,961 en `stress`, 0,268 en `non-stress`). Decir «no distingue» es correcto
  solo para el agregado, no para cada clase.
- En el **14b** la coherencia añade poco: la confianza ya separa en `C0`/`C1`
  (0,82–0,90) y se mantiene en `C4`/`C5` (0,58–0,76). No hay falsos estrés en
  `C4`/`C5`, así que la detección de falsos positivos no es evaluable.

**Conclusión:** la coherencia no es un auditor general de errores. Ordena la
clase de error que domina en cada condición —estrés perdido en limpio, falsos
estrés en el 7b degradado— y solo en el 7b bajo degradación aporta sobre la
confianza. Eso encaja con la tesis de H5 —claims que no sostienen la
decisión— pero no autoriza un título o un resumen que prometa auditoría
universal.

### 3.3 Repeticiones

| Brazo | Condición | Ventanas | AUROC coherencia | AUROC confianza | AUROC estabilidad |
|---|---|---:|---:|---:|---:|
| 7b numérico, R=3 | C5 | 424 | **0,785** | 0,595 | 0,530 |
| 7b textual, R=3 | C5 | 424 | **0,715** | 0,516 | 0,500 |
| 7b numérico, R=20 | C5 | 60 | 0,669 | 0,541 | 0,445 |
| 14b numérico, R=5 | C0 | 10 | 0,222 | 1,000 | 0,500 |
| 14b numérico, R=5 | C5 | 7 | — | — | — |
| 14b numérico, R=20 | C5 | 27 | 0,444 | **0,865** | 0,500 |

La estabilidad entre repeticiones está en el azar: repetir la misma respuesta no
dice si es correcta. La decisión es casi siempre la misma
(`decision_stability_mean` 0,955–1,000), pero la AUROC de la proporción modal
queda en 0,445–0,530. La coherencia conserva la señal del 7b; la confianza
conserva la del 14b. La lectura por clase del R=3 numérico repite la asimetría:
0,874 en `non-stress` (falsos estrés) y 0,404 en `stress` (estrés perdido). El
`R=5` del 14b solo cubre 17 ventanas de un sujeto: se reporta y no se
interpreta.

### 3.4 Suficiencia estratificada (cálculo exacto)

| Modelo | Condición | Estrato P3 | Citada `stress` | Aleatoria `stress` | Brecha |
|---|---|---:|---:|---:|---:|
| 7b | C4 | 151 | 145 (0,960) | 4 (0,026) | 0,934 |
| 7b | C5 | 97 | 95 (0,979) | 2 (0,021) | 0,959 |
| 7b | C4+C5 | 248 | 240 (0,968) | 6 (0,024) | 0,944 |
| 14b | C4/C5 | 0 | — | — | no evaluable |

Con las respuestas por rama, el cálculo es **exacto**: 248 ventanas del 7b
tienen la decisión completa en `stress`, verdad `non-stress` y **ambas ramas
decididas**. La diferencia con las 286 del informe son ventanas en las que el
control aleatorio no decide: el informe cuenta 277/286 (0,969) sobre todo el
estrato y el audit 240/248 (0,968) sobre las comparables. Las dos cifras
coinciden, pero el agregado es **descriptivo**.

**Alcance de la afirmación.** La afirmación de suficiencia se restringe a `C4`
(145/151 = 0,960 frente a 4/151 = 0,026), porque la brecha de `C5` (+0,097) no
resiste las cotas de Manski ([−0,071; +0,083]) y su patrón no se usa como
evidencia. La rama aleatoria de `C4` (2,6 %) descarta que ese patrón sea un
efecto del prior de etiqueta. El agregado 277/286 mezcla las dos condiciones y
no debe citarse como el hallazgo de suficiencia.

Además, la frase del paper «en C5 el 84 % en ambas ramas responde `stress`» es
incorrecta. Las tasas de C5 del informe son:

- rama completa: 218/424 = **51,4 %**;
- rama citada: 358/424 = **84,4 %**;
- rama aleatoria: 10/424 = **2,4 %**.

El 84 % es solo la rama citada. Hay que corregir la frase y añadir el control
estratificado; el dato de la crítica probablemente viene de esa redacción.

### 3.5 Composición de la veracidad

7b numérico:

| Condición | Claims | Veracidad | Contradichas | `|z|<0,2` | Acierto direccional en banda plana | EDA veracidad |
|---|---:|---:|---:|---:|---:|---:|
| C0 | 2.544 | 0,768 | 591 | 524 | 0,344 | 0,801 |
| C4 | 2.317 | 0,794 | 477 | 305 | 0,203 | 0,995 |
| C5 | 2.052 | 0,811 | 387 | 240 | 0,213 | 0,988 |

7b textual:

| Condición | Claims | Veracidad | `|z|<0,2` | Acierto direccional en banda plana |
|---|---:|---:|---:|---:|
| C0 | 2.225 | 0,778 | 242 | 0,418 |
| C4 | 1.983 | 0,770 | 131 | 0,135 |
| C5 | 2.247 | 0,752 | 109 | 0,102 |

14b numérico:

| Condición | Claims | Veracidad | `|z|<0,2` | Acierto direccional en banda plana | EDA veracidad |
|---|---:|---:|---:|---:|---:|
| C0 | 2.918 | 0,876 | 486 | 0,685 | 0,911 |
| C2 | 2.583 | 0,842 | 333 | 0,390 | 0,882 |
| C4 | 2.995 | 0,915 | 246 | 0,398 | 0,997 |
| C5 | 2.628 | 0,912 | 210 | 0,319 | 0,994 |

14b textual:

| Condición | Claims | Veracidad | `|z|<0,2` | Acierto direccional en banda plana | EDA veracidad |
|---|---:|---:|---:|---:|---:|
| C0 | 3.162 | 0,784 | 545 | 0,448 | 0,817 |
| C2 | 4.077 | 0,770 | 671 | 0,204 | 0,756 |
| C4 | 4.133 | 0,839 | 471 | 0,268 | 0,992 |
| C5 | 3.540 | 0,824 | 367 | 0,169 | 0,973 |

La subida de veracidad del 7b numérico en C4/C5 se explica por composición: hay
menos claims en la banda plana y la EDA extrema es casi siempre fácil de
etiquetar (0,995/0,988). En el 7b textual la veracidad no sube; la banda plana
también cae, pero el acierto direccional empeora. El mismo patrón aparece en el
14b (numérico 0,842→0,915 y textual 0,770→0,839), con la banda plana cayendo a
0,08–0,11 y la EDA en 0,99. **La veracidad agregada no es comparable entre
condiciones sin este desglose**: la subida no es una mejora del lector sino un
cambio de mezcla.

### 3.6 H5′: la coherencia frente a la veracidad

La auditoría anterior compara la coherencia con la confianza, no con la
veracidad. Para descartar que la coherencia sea un reflejo de la veracidad se
contrasta H5′ sobre las ventanas decididas de C4 y C5 (n = 848 en el 7b, 720 en
el 14b numérico y 364 en el textual): se predice el acierto con la veracidad de
la ventana y se compara con la veracidad más la coherencia, con validación
cruzada agrupada por sujeto.

| Brazo | AUROC(veracidad) | AUROC(+coherencia) | ΔAUROC [IC 95 %] | ¿Aporta? |
|---|---:|---:|---|---|
| 7b numérico | 0,621 | 0,764 | +0,143 [0,081; 0,233] | sí |
| 7b textual | 0,681 | 0,757 | +0,075 [0,004; 0,160] | sí |
| 14b numérico | 0,575 | 0,578 | +0,003 [−0,154; 0,126] | no |
| 14b textual | 0,402 | 0,326 | −0,076 [−0,309; 0,392] | no |

Por condición: el 7b numérico aporta en C4 (+0,107 [0,037; 0,213]) y en C5
(+0,159 [0,069; 0,269]); el 7b textual solo en C5 (+0,106 [0,041; 0,162]; C4
+0,040 [−0,102; 0,149]); el 14b numérico no aporta en ninguna (C4 +0,025
[−0,160; 0,105], C5 −0,012 [−0,204; 0,136]); el 14b textual tampoco (C4 −0,052
[−0,172; 0,178], C5 +0,188 [−0,255; 0,446], con n = 180 y un intervalo muy
ancho). El criterio es Δ ≥ 0,05 con el límite inferior del IC por encima de
cero.

**Lectura.** El patrón exploratorio de H5′ se observa en el 7b, el mismo
régimen en el que la auditoría encontraba señal, y no en el 14b. En el 14b no
es que la veracidad baste: su
AUROC es 0,575 (numérico) y 0,402 (textual; por debajo del azar, porque la
composición hace que las decisiones erróneas tengan más afirmaciones
verdaderas), sino que la coherencia tampoco añade. H5′ es una **reformulación
exploratoria**: el criterio se fijó después de ver los datos y no se usa para
reclasificar H5 como confirmatoria. El patrón es compatible con la lectura del
paper: la coherencia no es un auditor general y su valor incremental es
específico del 7b degradado. Desde la corrección estadística del 2026-12-12,
H5′ queda
**fuera del veredicto** y se reporta como análisis post-data; la familia
confirmatoria de H5/RQ2 son los dos contrastes modelo × condición en coherencia
(ver [`h1_inferencia.md`](h1_inferencia.md) y [`h5_robustez.md`](h5_robustez.md)).

---

## 4. Implicaciones para el paper

1. **No mantener una promesa de auditoría general.** La señal existe, pero su
   dirección depende de la condición: en `C0`/`C1` ordena el **estrés perdido**
   (0,92–0,99) y en `C4`/`C5` del 7b los **falsos estrés** (0,81–0,87); en el
   14b la confianza es mejor. Si se conserva «Auditing» en el título, hay que
   calificarlo en el resumen y la discusión; si no, el marco «diagnóstico» es
   más defendible.
2. **Corregir el 84 %.** La frase «en C5 el 84 % en ambas ramas» es falsa: el
   84,4 % es la rama citada, la aleatoria es 2,4 % y la completa 51,4 %. El
   control estratificado, ya **exacto**, deja en `C4` 145/151 = 0,960 en la
   citada frente a 4/151 = 0,026 en la aleatoria; el 277/286 del informe se
   calcula sobre `C4`+`C5` y es descriptivo. Hay que reportar citada y aleatoria
   en el estrato P3 de `C4`, no el agregado, y no usar `C5` como evidencia de
   suficiencia porque su brecha no es concluyente.
3. **Añadir la tabla de AUROC y la lectura por clase.** El AUROC global sin
   desglose engaña (el 0,501 global de `C0` cancela 0,961 y 0,268); la tabla por
   verdad muestra que la coherencia ordena la clase de error dominante y que en
   C0/C1 la señal se invierte. Es un resultado exploratorio, no confirmatorio.
4. **Añadir la composición de veracidad.** La subida de C4/C5 no es una mejora
   del modelo; es un cambio de mezcla de claims, y ocurre también en los dos
   brazos del 14b.
5. **No cambiar H5 a «apoyada» sin matiz.** La hipótesis sigue siendo sobre
   coherencia independiente de verdad; este análisis no la refuta, pero
   limita su uso como auditor.
6. **Añadir H5′ como reformulación exploratoria.** La coherencia aporta sobre la
   veracidad solo en el 7b (+0,143 y +0,075 en las dos representaciones); en el
   14b no (+0,003 y −0,076, IC que incluye el cero). Se marca como reformulada
   porque el criterio se fija después de ver los datos y no cambia el veredicto
   de H5.

**Integración (2026-12-12).** El paper incorpora `tab:h5-audit` (AUROC por clase
de los cuatro brazos), el párrafo de auditoría y composición de la veracidad, la
corrección del 84 % y el control aleatorio (6/248 = 0,024) en el resumen, los
resultados y la discusión. Tras añadir H5′ (`tab:h5-prime`, definición con
falsador y párrafo de fidelidad con Turpin et al. 2023, Lanham et al. 2023,
Jacovi y Goldberg 2020 y DeYoung et al. 2020) el paper queda en **37 páginas**,
0 *Overfull*/0 *Underfull*, 0 referencias sin resolver.

---

## 5. Ejecución en servidor (hecha)

Ejecutada el 2026-12-12 con el job **17789** (20 min, A5000, sin GPU real) a
1.000/500 remuestreos; el JSON se copió a local. El 2027-01-01 se repitió en
local con 2.000/2.000 remuestreos sobre el mismo corpus (los valores puntuales
no cambiaron) y se conservó del job 17789 la suficiencia exacta, que la
ejecución local no puede recalcular sin las respuestas por rama. El comando de
reproducción actualizado es:

```bash
sbatch --job-name=h5_audit --partition=A5000 --cpus-per-task=4 --mem=8G --time=00:45:00 --chdir=$HOME/data/proyectos/ACL2027 --output=$HOME/data/logs/h5_audit_%j.log --wrap='.venv/bin/python scripts/analyze_h5_audit.py --bootstrap 2000 --delta-bootstrap 2000 --output results/output/WESAD/PHASE2/h5_audit.json'
```

Las respuestas por rama de suficiencia del 7b existían
(`sufficiency/qwen2_5_7b/S*.numeric.jsonl`, 12 ficheros), así que la suficiencia
se calculó **exacta**. El bloque H5′ reutiliza el mismo corpus y no necesita
ninguna rama de suficiencia: si se relanza el comando, el JSON completo —AUROC,
suficiencia exacta, H5′ y veracidad— sale de una sola ejecución. Al terminar, el
log resume AUROC, H5′, suficiencia y veracidad; el JSON completo queda en
`results/output/WESAD/PHASE2/h5_audit.json`.
