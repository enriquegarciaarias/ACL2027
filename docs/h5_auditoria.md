# H5 · Auditoría de errores y composición de la veracidad (exploratorio, 2026-12-12)

**Estado:** pre-experimento local de validación. Las cifras de este documento
sirven para decidir qué se mide y cómo se redacta; **las cifras definitivas del
paper se generan en el servidor** con el mismo script y el corpus completo.
**Corpus:** diseño primario binario `schmidt` sin temperatura, 424 ventanas por
condición y 12 sujetos de evaluación; brazos 7b/14b × numérico/textual. Los
corpus de repeticiones solo cubren C5 (y C0 en el 14b de 5 repeticiones).
**Script:** `scripts/analyze_h5_audit.py`.
**Salida:** `results/output/WESAD/PHASE2/h5_audit.json` (servidor).
**Pruebas:** `tests/test_h5_audit.py`.

Este análisis responde a tres puntos de la revisión que no estaban medidos:
¿la coherencia detecta errores de decisión?, ¿el 277/286 de suficiencia es un
artefacto del prior de etiqueta?, ¿la subida de veracidad en C4/C5 es
comparable entre condiciones?

---

## 1. Qué se mide y qué no

| Análisis | Pregunta | Estatus |
|---|---|---|
| AUROC de coherencia | ¿la coherencia por ventana ordena aciertos por encima de errores? | exploratorio |
| AUROC de confianza | ¿la confianza verbalizada ordena mejor o peor? | exploratorio |
| AUROC de repeticiones | ¿la estabilidad entre repeticiones detecta errores? | exploratorio |
| Suficiencia estratificada | ¿la rama aleatoria también acierta `stress` en el estrato P3? | exploratorio |
| Composición de veracidad | ¿cambia el tipo de claim entre condiciones? | exploratorio |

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
- **IC 95 %**: bootstrap por sujeto (1.000 remuestreos), no por ventana.
- **Incremental**: AUROC con validación cruzada agrupada por sujeto de
  confianza, confianza+coherencia y coherencia sola. `delta_auroc` mide si la
  coherencia añade algo a la confianza.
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
- Si faltan (caso local del 7b), se usa el informe y una **cota superior**: si
  la rama aleatoria solo dijo `stress` en `k` ventanas de todo C4+C5, en el
  estrato P3 no puede decir más de `k`. La cota no sustituye al cálculo exacto,
  pero decide si el 277/286 puede ser un artefacto.

### 2.4 Composición de la veracidad

Cada claim se clasifica por condición, canal, etiqueta real y tramo de `|z|`
(`0–0,2`, `0,2–0,5`, `0,5–1`, `1–2`, `≥2`). Se informa el volumen de claims,
la veracidad (`supported / total`), la proporción de contradichas y el acierto
direccional. La veracidad agregada no es comparable si cambia la mezcla de
tramos o canales.

---

## 3. Resultados provisionales (local)

> **Aviso:** estas cifras son la validación local. El servidor debe regenerar
> `h5_audit.json` con el corpus completo antes de tocar el paper.

### 3.1 AUROC global

| Brazo | Condición | n | AUROC coherencia | AUROC confianza | Δ(conf+coh) |
|---|---|---:|---:|---:|---:|
| 7b numérico | C0 | 423 | 0,501 | 0,537 | −0,123 |
| 7b numérico | C4 | 424 | **0,677** | 0,513 | +0,152 |
| 7b numérico | C5 | 424 | **0,771** | 0,511 | +0,246 |
| 7b textual | C0 | 424 | 0,480 | 0,514 | +0,030 |
| 7b textual | C4 | 424 | **0,626** | 0,500 | +0,115 |
| 7b textual | C5 | 424 | **0,727** | 0,500 | +0,208 |
| 14b numérico | C4 | 363 | 0,539 | 0,731 | −0,056 |
| 14b numérico | C5 | 357 | 0,516 | 0,755 | −0,105 |

Lectura ingenua: en el 7b la coherencia separa aciertos de errores en C4/C5 y
la confianza no; en el 14b ocurre lo contrario. Pero el AUROC global esconde
dos señales opuestas.

### 3.2 AUROC por clase verdadera

| Brazo | Condición | Verdad | Aciertos | Errores | AUROC coherencia |
|---|---|---|---:|---:|---:|
| 7b numérico | C0 | `stress` | 115 | 12 | **0,961** |
| 7b numérico | C0 | `non-stress` | 269 | 27 | **0,268** |
| 7b numérico | C5 | `stress` | 105 | 22 | **0,354** |
| 7b numérico | C5 | `non-stress` | 184 | 113 | **0,873** |
| 7b textual | C5 | `stress` | 126 | 1 | 0,040 |
| 7b textual | C5 | `non-stress` | 11 | 286 | **0,812** |
| 14b numérico | C5 | `stress` | 1 | 62 | 0,202 |
| 14b numérico | C5 | `non-stress` | 294 | 0 | — |

La señal no es «detectar errores» en general:

- En el **7b**, la coherencia detecta sobre todo **falsos estrés**: ventanas
  `non-stress` en las que el modelo decide `stress` pese a que sus claims
  apuntan a `non-stress` (AUROC 0,873 en C5 numérico; 0,812 en C5 textual).
- En las ventanas que **sí son estrés**, la coherencia es **anti-predictiva**
  (0,354 en C5 numérico): cuando el modelo acierta el estrés, sus claims no
  son más coherentes que cuando lo falla. En el 7b textual solo hay un estrés
  fallado, así que 0,040 no es una estimación estable.
- En C0 el AUROC global (0,501) cancela dos señales fuertes y opuestas
  (0,961 en `stress`, 0,268 en `non-stress`). Decir «no distingue» es correcto
  solo para el agregado, no para cada clase.
- En el **14b** la coherencia no añade nada; la confianza sí (0,755 en C5).
  No hay falsos estrés en C5, así que la detección de falsos positivos no es
  evaluable.

**Conclusión:** la coherencia no es un auditor general de errores. Es, como
mucho, un detector **asimétrico de falsos estrés** en el 7b bajo degradación.
Eso encaja con la tesis de H5 —claims que no sostienen la decisión— pero no
autoriza un título o un resumen que prometa auditoría universal.

### 3.3 Repeticiones

| Brazo | Condición | Ventanas | AUROC coherencia | AUROC confianza | AUROC estabilidad |
|---|---|---:|---:|---:|---:|
| 7b numérico, R=3 | C5 | 424 | **0,785** | 0,595 | 0,530 |
| 7b textual, R=3 | C5 | 424 | **0,715** | 0,516 | 0,500 |
| 7b numérico, R=20 | C5 | 60 | 0,669 | 0,541 | 0,445 |
| 14b numérico, R=20 | C5 | 27 | 0,444 | **0,865** | 0,500 |

La estabilidad entre repeticiones está en el azar: repetir la misma respuesta no
dice si es correcta. La coherencia conserva la señal del 7b; la confianza
conserva la del 14b. La lectura por clase del R=3 numérico repite la asimetría:
0,874 en `non-stress` (falsos estrés) y 0,404 en `stress` (estrés perdido).

### 3.4 Suficiencia estratificada

| Modelo | Estrato P3 | Citada `stress` | Aleatoria `stress` | Brecha |
|---|---:|---:|---:|---:|
| 7b | 286 | 277 (0,969) | ≤21 (≤0,073) | ≥0,895 |
| 14b | 0 en C4/C5 | — | — | no evaluable |

La cota del 7b no es un cálculo exacto: faltan las respuestas por rama en el
corpus local. Pero el informe tiene 11 `stress` aleatorios en C4 y 10 en C5; en
el estrato P3 no puede haber más de 21, es decir, ≤7,3 %. El 277/286 **no se
explica por el prior de etiqueta**.

Además, la frase del paper «en C5 el 84 % en ambas ramas responde `stress`» es
incorrecta. Las tasas de C5 son:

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

La subida de veracidad del 7b numérico en C4/C5 se explica por composición: hay
menos claims en la banda plana y la EDA extrema es casi siempre fácil de
etiquetar (0,995/0,988). En el 7b textual la veracidad no sube; la banda plana
también cae, pero el acierto direccional empeora. La veracidad agregada no es
comparable entre condiciones sin este desglose.

---

## 4. Implicaciones provisionales para el paper

1. **No mantener una promesa de auditoría general.** La señal existe, pero es
   asimétrica y solo en el 7b: detecta falsos estrés, no estrés perdido; en el
   14b la confianza es mejor. Si se conserva «Auditing» en el título, hay que
   calificarlo en el resumen y la discusión; si no, el marco «diagnóstico» es
   más defendible.
2. **Corregir el 84 %.** La frase actual es falsa; el control estratificado
   muestra que la rama aleatoria es ~2,4 % en C5 y que el 277/286 no es un
   artefacto del prior. Hay que reportar citada/aleatoria en el estrato P3.
3. **Añadir la tabla de AUROC y la lectura por clase.** El AUROC global sin
   desglose engaña; la tabla por verdad muestra la asimetría. Es un resultado
   exploratorio, no confirmatorio.
4. **Añadir la composición de veracidad.** La subida de C4/C5 no es una mejora
   del modelo; es un cambio de mezcla de claims.
5. **No cambiar H5 a «apoyada» sin matiz.** La hipótesis sigue siendo sobre
   coherencia independiente de verdad; este análisis no la refuta, pero
   limita su uso como auditor.

---

## 5. Ejecución en servidor

El script no requiere GPU ni Ollama. Debe ejecutarse en un nodo de cálculo, no
en el login, y con el proyecto del servidor. Primero se comprueba si están las
respuestas por rama del 7b (rápido, en el login):

```bash
ls ~/data/proyectos/ACL2027/results/output/WESAD/PHASE2/sufficiency/qwen2_5_7b/*.numeric.jsonl
```

Si aparecen los `S*.numeric.jsonl`, la suficiencia del 7b se calcula exacta. Si
no, el informe dejará la cota superior y habrá que regenerar solo la rama
aleatoria del estrato. El análisis se lanza con:

```bash
sbatch --job-name=h5_audit --partition=A5000 --cpus-per-task=4 --mem=8G --time=00:20:00 --chdir=$HOME/data/proyectos/ACL2027 --output=$HOME/data/logs/h5_audit_%j.log --wrap='.venv/bin/python scripts/analyze_h5_audit.py --bootstrap 1000 --output results/output/WESAD/PHASE2/h5_audit.json'
```

Al terminar, el log resume AUROC, suficiencia y veracidad; el JSON completo queda
en `results/output/WESAD/PHASE2/h5_audit.json`.
