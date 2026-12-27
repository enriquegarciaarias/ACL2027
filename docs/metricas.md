# Métricas y reglas de lectura

Este documento es la **política operativa de métricas** del proyecto: qué se
calcula, con qué denominador, qué encabeza cada hipótesis y qué no se puede
afirmar con cada número. La definición formal para la tesis está en
`paper/hipotesis/secciones/05_metricas.tex`; aquí se recoge la versión que usan
los análisis, los informes y el resto de `docs/`.

Regla transversal: **ninguna métrica se informa sola**. El panel de corrección
se lee junto, la confianza se lee con el número de valores distintos, la
abstención se cruza con la clase real y las afirmaciones se leen en veracidad y en
coherencia.

---

## 1. Panel obligatorio

Para una condición con $n$ ventanas, de las cuales el modelo responde a $D$
(decididas) y acierta $C$:

| Métrica | Fórmula | Denominador | Qué añade |
|---|---|---|---|
| `cov` | $D/n$ | todas | cuánto responde |
| `acc` | $C/D$ | decididas | acierto bruto, solo contexto |
| `acc*` | $C/n$ | todas | acierto con la abstención como error |
| `bal` | $\tfrac12(\text{recall}_+ + \text{recall}_-)$ | decididas | corrige el desbalance |
| `bal*` | $\tfrac12(\text{recall}_+^* + \text{recall}_-^*)$ | todas | recall macro: corrige desbalance y retirada |
| `recall_+*` | $TP_+/(TP_+ + FN_+)$ | todas | recall de `stress` con retirada como error |
| `recall_-*` | $TN_-/(TN_- + FN_-)$ | todas | recall de `non-stress` con retirada como error |
| `F1` | $\tfrac12(F1_+ + F1_-)$ | decididas | añade precisión |
| `F1*` | $\tfrac1K\sum_k F1_k$ | todas | F1 macro con abstención como error |
| `F1+*` | $F1$ de la clase positiva | todas | sobrerreclamo de `stress` |

Para la tarea binaria, $K=2$ y `F1*` es la media de `F1+*` y `F1-*`. En tareas
con $K>2$ clases **balanceadas por diseño** —como DREAMT, 120 ventanas de cada
estadio— el análogo de `bal*` es `acc*`: con clases equiprobables la exactitud no
premia al clasificador degenerado y coincide en expectativa con el recall macro.
Si el reparto no está balanceado, se cita `bal` junto a `acc*`; nunca `acc` sola.

Para $K$ clases:

$$
\mathrm{F1}_k=\frac{2TP_k}{2TP_k+FP_k+FN_k},
\qquad
\mathrm{F1}^{*}=\frac1K\sum_{k=1}^{K}\mathrm{F1}_k .
$$

### Reglas de conteo

1. **Una abstención no es una decisión.** Cuenta como error: `FN` de la clase
   verdadera. No cuenta como `FP` de las demás clases.
2. **`invalid_output` y `timeout` se tratan igual que la abstención**: error,
   nunca una clase predicha. Una salida inválida no se reinterpreta como
   `non-stress` ni como `abstain` para maquillar el denominador.
3. **Las etiquetas `UNKNOWN` se excluyen del macro** y se cuentan aparte en
   `n_unknown_label`; no se inventa una clase.
4. **Una clase sin positivos verdaderos no entra en el macro.** Se declara; no
   se le asigna un `0` que baje artificialmente la media.
5. **Si una clase tiene apoyo pero ninguna predicción, su `F1` es 0**, no `NaN`.
6. **Si todo se abstiene, `F1* = 0`**, no `NaN`: es un resultado, no un dato
   perdido.
7. **El bootstrap recalcula la métrica en cada remuestra de clústeres**; no
   promedia valores ya calculados. La unidad es el sujeto cuando existe (12 en
   WESAD y 12 en la cohorte DREAMT); en PhysioNet se remuestrean los **403
   registros**. Nunca la ventana.
8. **IC 95 % por bootstrap agrupado**, 2.000 remuestreos y semilla fija. Con
   menos de dos clústeres el intervalo se declara no disponible.
9. **El IC no es la prueba confirmatoria.** H1 se decide sobre una familia
   explícita de cuatro excesos de `bal*` con permutación pareada y Holm; H5/RQ2,
   sobre los dos contrastes modelo × condición en coherencia (Holm sobre dos).
   El LOSO y la MDE acompañan, y las celdas descriptivas (incluidas las
   interacciones representación × condición) no se corrigen como pruebas
   independientes. Ver [`h1_inferencia.md`](h1_inferencia.md).

Las métricas `acc`, `bal` y `F1` (sin asterisco) existen por compatibilidad
histórica y como diagnóstico. **No encabezan ninguna tabla** cuando la
cobertura difiere entre modelos.

---

## 2. Qué encabeza cada eje

| Eje | Métrica principal | Acompañantes obligatorias |
|---|---|---|
| H1 · corrección | `Δbal*` **preregistrada** | `ΔF1*` como robustez declarada, exceso de `recall_+*`/`recall_-*` (descomposición), `acc*`, cobertura |
| H2a · confianza | AUROC de la confianza y sobreconfianza | número de valores distintos, ECE, Brier |
| H2b · certeza | índice de certeza | cambios dentro de la condición, cobertura |
| H3 · representación | `Δbal*` y `ΔF1*` | `acc*`, cobertura, F1 por clase |
| H4 · abstención | cobertura y brecha error–abstención | abstención por clase, `acc*`, `bal*` |
| H5 · coherencia | tasa de coherencia (principal; todas las afirmaciones con firma), tasa de veracidad y tasa de afirmaciones en contra (controles rule-based) y suficiencia (contraprueba) | **no** F1: es otro eje |
| H6 · calidad | AUROC/`ΔSQI` | cobertura, confianza sola como base |
| DREAMT 4 clases | `F1*` | `bal*`, `acc*`, cobertura, F1 por clase |

> **Nomenclatura (2026-12-12).** Los informes y el código usan `supported_rate` y
> `coherence_rate`; en el paper se presentan como **tasa de veracidad** y
> **tasa de coherencia**. El estado `supported` se presenta como **verdadera
> según la regla**: es la categoría operativa del validador y no implica
> anotación humana. La tasa de coherencia usa todas las afirmaciones con firma y
> no la etiqueta de verdad; la definición no cambia.

**H1 conserva `Δbal*` como primaria preregistrada.** `ΔF1*` se añadió después
de fijar el criterio y se publica como **robustez**, no como primaria ni como
«co-primaria» retroactiva. Si las dos discrepan, se publican las dos y la
discrepancia es el resultado.

Para el contraste de constructo **cero vs ausencia** (`C4_missing_eda`,
`C5_missing_both`, E13), `F1*` se fijó como **primaria** antes de ejecutarlo
(2026-12-07), con `bal*`, `acc*` y cobertura obligatorias, y no se cambió al ver
los resultados; el contraste está en
[`degradacion_llm.md`](degradacion_llm.md) §3.1.1.

---

## 3. `F1*` y `bal*` no son intercambiables

`bal` promedia los dos recalls por clase; `F1` añade **precisión**. Por eso
distinguen modos de fallo distintos, y en `C4` los tres brazos lo muestran:

| Brazo (`C4_total_eda`) | `cov` | `acc` | `bal*` | `F1*` | `F1+*` |
|---|---:|---:|---:|---:|---:|
| `qwen2.5:7b` | 1,000 | 0,547 | 0,636 | 0,547 | 0,532 |
| `qwen3:14b` | 0,856 | 0,824 | 0,510 | 0,474 | 0,046 |
| `llama3.1:8b` | 0,304 | 0,798 | 0,365 | 0,416 | 0,717 |

- El **14b** tiene la `acc` más alta (0,824) y el `F1+*` más bajo (0,046):
  acierta el no-estrés y abandona el estrés. La `acc` es un artefacto de la
  abstención.
- El **7b** sobrerreclama estrés: `bal*` 0,636 pero `F1*` 0,547.
- **`llama`** abandona el no-estrés: `F1+*` 0,717, el más alto, con `bal*` 0,365.

Valores agregados sobre las 424 ventanas (`resultados_jerarquia.md` §6.2). Las
tablas por sujeto pueden diferir ≤0,003; ver §5.

### 3.1 Los dos recalls con la abstención como error

`recall_+*` y `recall_-*` son los dos recalls que promedia `bal*`:
$\mathrm{bal}^{*}=(\mathrm{recall}_{+}^{*}+\mathrm{recall}_{-}^{*})/2$. No son
la sensibilidad ni la especificidad clínicas (`recall_stress` y `specificity`
sin asterisco), que se miden sobre decididas: con cobertura completa coinciden,
y con retirada el recall estrella es menor porque su denominador incluye las
ventanas de su clase que el modelo no resolvió. Los dos recalls separan el modo
de fallo sin cambiar de escala. Valores agregados sobre las 424 ventanas; en
`C4`:

- el **7b** conserva el recall de estrés (0,906 → 0,858) y pierde el de
  no-estrés (0,909 → 0,414): sobrerreclama `stress`;
- el **14b** pierde el de estrés (0,819 → 0,024) y conserva el de no-estrés
  (0,956 → 0,997): abandona la clase positiva;
- **`llama`** pierde los dos (0,992 → 0,669 y 0,758 → 0,061), sobre todo el de
  no-estrés.

El **exceso por clase** se calcula con la misma resta que el de `bal*`:
(caída del LLM desde `C0`) − (caída de la referencia desde `C0`). Su media es
el exceso de `bal*`; la tabla, los IC por sujeto y la lectura están en
`resultados_jerarquia.md` §5.1 y en la Tabla II.1.3 del paper. No se compara
`recall_+*` con `recall_-*` entre sí: son errores de clases distintas.

---

## 4. Nulos y comparabilidad

- **`bal` y `bal*` tienen nulo 0,500** con dos clases, independientemente de la
  prevalencia.
- **`F1*` no tiene nulo 0,500.** Su cero depende de la prevalencia: con
  prevalencia de estrés 0,300 (WESAD), el clasificador que responde siempre
  `non-stress` obtiene **0,412** y el que responde siempre `stress`, **0,230**.
  Para una clase de prevalencia $p$, el macro binario al predecirla siempre es
  $p/(1+p)$.
- Por eso **no se compara `F1*` con 0,5** ni se comparan valores absolutos de
  `F1*` entre datasets con distinta prevalencia. Se compara el **cambio** dentro
  de la misma tarea y la **brecha** frente a la referencia.
- `acc`, `ECE` y `Brier` dependen de la prevalencia: se informan con la tasa
  base.
- `F1*` es sensible a la cobertura. Un `F1*` alto con `cov` baja no es una
  mejora: es una retirada selectiva.

---

## 5. Agregación: media por sujeto frente a agregado por ventana

La unidad de generalización es el **sujeto**, pero no todas las tablas publican
la misma agregación. Las tres cifras siguientes son correctas y **no son
intercambiables**:

| Agregación | Ejemplo (`qwen2.5:7b`, `C4`, `bal*`) | Dónde aparece |
|---|---:|---|
| media por sujeto | **0,638** | `tab:h1-acc` / bootstrap por sujeto |
| agregado sobre ventanas | **0,636** | `tab:factorial`, `resultados_jerarquia.md` §6.1.1 |
| agregado sobre decididas | **0,637** | `resultados_jerarquia.md` §2 |

Las diferencias son ≤0,003 y no cambian ninguna lectura, pero **no se mezclan en
la misma comparación**. Cada tabla declara su agregación en la nota; si no la
declara, se asume agregado sobre ventanas.

---

## 6. Qué no mide el panel

1. **La verdad es interna al *prompt*.** El validador compara la afirmación con
   el `z` que el modelo recibió, no con la fisiología. Si la representación
   codifica la ausencia como cero y la estandariza, una afirmación puede ser
   verdadera respecto de la entrada y falsa como fisiología. Eso es un problema
   de **validez de constructo**, no una prueba de que el modelo lea mal la
   señal. El contraste `C4_missing_eda`/`C5_missing_both` (E13) se ejecutó el
   2026-12-07: el exceso no desaparece al declarar la ausencia, **cambia de
   clase** ([`degradacion_llm.md`](degradacion_llm.md) §3.1.1). Por eso `C4`/`C5`
   se leen como condición de robustez de la representación, no como competencia
   fisiológica.
2. **La abstención está inducida en parte por el prompt.** La instrucción de
   abstenerse y la existencia o no de una clase comodín cambian la tasa. H4
   informa la abstención por clase y la brecha; la ablación de la regla es una
   línea abierta.
3. **El panel mide decisiones, no mecanismos.** Que `bal*` caiga no dice por sí
   solo si falla la lectura, la política o la representación. Para eso están la
   veracidad y la coherencia de las afirmaciones (H5) y el análisis de deriva.
4. **La calidad del texto generado no se mide aquí.** El índice de certeza es
   léxico y depende del idioma, del dominio y de la plantilla.

---

## 7. Suficiencia, necesidad y «fidelidad»

Son tres cosas distintas y conviene no confundirlas:

- **Suficiencia** (medida): dar **solo** las características citadas reproduce
  la decisión publicada más que un subconjunto aleatorio del mismo tamaño. Es
  una **cota inferior**: el subconjunto lo eligió el propio modelo.
- **Necesidad** (no medida): quitar las características citadas y comprobar si
  la decisión cambia. Exige regenerar la respuesta sin ellas y **no se ha
  ejecutado**.
- **Fidelidad causal** (no medida): exige intervenir sobre la justificación y
  observar el efecto. No se usa la etiqueta «fidelidad» en sentido causal ni
  «infidelidad inferencial» hasta que exista la prueba de necesidad.

La formulación correcta del resultado de H5 es: **lo citado basta para
reproducir la decisión, también cuando es errónea; no se ha medido si es
necesario.** La tasa de coherencia agrupada de `C0` **no es** la tasa por lado de `C0`:
mezcla los dos lados y está dominada por `non-stress` (0,45–0,57 frente a
0,84–0,94 en `stress`). El desglose por acierto (2026-12-08, exploratorio)
muestra que la disociación también aparece en las decisiones correctas y se
concentra en `non-stress`; no cambia el panel ni la jerarquía de H1.

---

## 8. Implementación y reproducción

- Núcleo: `sources/phase3/records.py` (`evaluate_records`,
  `evaluate_binary_records`, `_f1_from_counts`, `_class_f1_stats`, `_macro_f1`).
- Jerarquía binaria y bootstrap: `sources/phase3/binary_hierarchy.py`.
- Comparaciones pareadas: `scripts/compare_models.py`.
- Analizadores: `scripts/analyze_binary_hierarchy.py`,
  `scripts/analyze_degradation.py`, `scripts/run_p4_dreamt.py`.
- Los informes se regeneran desde las respuestas cacheadas: **no se relanza
  `GENERATE`** para cambiar una métrica de análisis.

Validación de la implementación: reproduce los valores publicados sin regenerar
respuestas —`qwen2.5:7b` 0,894/0,547/0,670; `qwen3:14b` 0,896/0,474/0,458;
`llama3.1:8b` 0,818/0,416/0,356 en `C0`/`C4`/`C5`— y la suite cubre el conteo de
abstenciones, inválidas, clases ausentes y el bootstrap (`tests/test_records.py`,
`tests/test_binary_hierarchy.py`, `tests/test_model_comparison.py`).

---

## 9. Documentos relacionados

- [`resultados_jerarquia.md`](resultados_jerarquia.md) — tablas del diseño
  primario y notas de agregación.
- [`modelos.md`](modelos.md) — regla de lectura entre modelos.
- [`experimentos.md`](experimentos.md) — E10 (jerarquía binaria) y E13
  (constructo cero vs ausencia).
- [`repetitions.md`](repetitions.md) — estabilidad de las métricas agregadas.
- [`piloto_dreamt.md`](piloto_dreamt.md) y
  [`escala_dreamt.md`](escala_dreamt.md) — métricas de la tarea de 4 clases.
- [`h5_relevancia.md`](h5_relevancia.md) y
  [`h5_suficiencia.md`](h5_suficiencia.md) — ejes de H5.
- [`degradacion_llm.md`](degradacion_llm.md) — condiciones y constructo del
  fallo total.
