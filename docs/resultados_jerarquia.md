# Jerarquía binaria `stress` vs `non-stress` — resultados (diseño primario)

**Fecha:** 2026-11-17 (comparación de dos modelos); **2026-12-01** (factorial
familia × tamaño, §6.1).
**Diseño:** [`experimento_binario_jerarquia.md`](experimento_binario_jerarquia.md)
(preregistro). Variante **`schmidt`** (`baseline` + `amusement`), **sin
temperatura**, bootstrap agrupado por sujeto.
**Corpus:** 12 sujetos de **evaluación** (S5–S17 salvo S12), 567 ventanas
recortadas a **424** (se descartan 143 de `meditation`) × 5 condiciones =
2.835 respuestas por modelo.
**Modelos:** `qwen2.5:7b`, `qwen3:8b`, `qwen2.5:14b` y `qwen3:14b`, T=0,3,
seed 42, few-shot de S2–S4, Ollama 0.40.6.
**Artefactos:**
`results/output/WESAD/PHASE2/degradation_binary_schmidt_notemp/{qwen2_5_7b,qwen3_8b,qwen2_5_14b,qwen3_14b}/`.
**Informes:** `evaluation_binary_hierarchy_{qwen2_5_7b,qwen3_8b,qwen2_5_14b,qwen3_14b}.json`;
comparaciones pareadas `model_comparison_schmidt.json` (7b vs 14b, §6) y
`model_comparison_{qwen3_size,qwen25_size,family14b}.json` (§6.1).

---

## 0. Estado

| Bloque | Estado |
|---|---|
| Barrido `GENERATE` (cuatro modelos) | **Completo**: 2.835/2.835 cada uno; 0 errores de llamada y 0 `timeout`; 3 inválidas en el 7b y 116 en `qwen2.5:14b` (108 en la variante, recuperadas o recuperables en el análisis), 11 abstenciones en `qwen3:8b` y 227 en `qwen3:14b` |
| Clasificación por condición (§2–§4) | **Completo** |
| H1, H2a, H2b, H4, H5 y H6 (§5) | **Completo** para los dos modelos de §6 (`degradation_report_schmidt_{qwen2_5_7b,qwen3_14b}.json`); las otras dos celdas tienen su informe completo (`…_{qwen3_8b,qwen2_5_14b}.json`) y de ahí salen las tablas de §6.1, pero §5 no se reescribe para ellas |
| Comparación pareada de modelos (§6) | **Completo** (`model_comparison_schmidt.json`); deltas de `acc*`/`balanced` con IC al re-ejecutar el comparador actualizado |
| Factorial familia × tamaño (§6.1) | **Completo** (`model_comparison_{qwen3_size,qwen25_size,family14b}.json`); las tres comparaciones se regeneraron el 2026-12-01 con la convención de §6.1 (inválida y `timeout` fuera de `dec`); las de la primera pasada están en `_pre_fix/` y **no se citan** |
| H5 · coherencia (tasa de coherencia, §5.9) | **Completo** en los cuatro brazos (2026-12-02, sin coste de LLM); formulación vigente en `paper/ACL2027` |
| Contraste cero/ausencia (E13, §5.1.1) | **Completo** (2026-12-07) en los cinco brazos; **exploratorio de constructo** (`degradation_construct_*.json`) |

Este documento es el informe del **diseño primario**. Las cifras proceden de
`scripts/analyze_degradation.py` sobre las 2.835 respuestas de cada modelo; la
tabla de clasificación de §2 se contrastó con
`scripts/analyze_binary_hierarchy.py` y coincide salvo ±0,001 en tres celdas del
7b (las 3 respuestas recuperadas).

---

## 1. Composición

| Clase real | Ventanas | Papel en `schmidt` |
|---|---:|---|
| `stress` | 127 | clase positiva |
| `baseline` | 157 | `non-stress` |
| `amusement` | 140 | `non-stress` |
| `meditation` | 143 | **fuera de la tarea** (descartada) |

Prevalencia de `stress`: **0,300** ⇒ **tasa base (siempre `non-stress`) =
0,700** y **balanced = 0,500**. Sin esas dos referencias, la accuracy no se
puede interpretar.

---

## 2. Corrección, cobertura y calibración (424 por condición)

`acc` = accuracy sobre decididas; `acc*` = contando la abstención como error;
`cov` = cobertura; `bal` = balanced accuracy (decididas). `F1*` es el F1 macro
binario que cuenta la abstención, la respuesta inválida y el timeout como error;
`F1+*` es el mismo cálculo restringido a la clase `stress`. La política completa
—fórmulas, jerarquía y agregación— está en [`metricas.md`](metricas.md).

| Condición | Modelo | acc | acc* | cov | bal | prec | rec | AUROC | ECE | Brier |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `C0_clean` | 7b | 0,908 | 0,908 | 1,000 | 0,907 | 0,810 | 0,906 | 0,912 | 0,068 | 0,086 |
| `C0_clean` | 14b | **0,915** | 0,915 | 1,000 | 0,888 | 0,889 | 0,819 | **0,964** | 0,125 | 0,072 |
| `C1_partial_resp` | 7b | 0,915 | 0,913 | 0,998 | 0,905 | 0,841 | 0,881 | 0,906 | 0,064 | 0,082 |
| `C1_partial_resp` | 14b | 0,917 | 0,917 | 1,000 | 0,892 | 0,890 | 0,827 | **0,972** | 0,120 | 0,067 |
| `C2_partial_eda` | 7b | 0,887 | 0,884 | 0,998 | **0,854** | 0,838 | 0,772 | 0,859 | **0,051** | 0,101 |
| `C2_partial_eda` | 14b | 0,945 | 0,736 | **0,778** | 0,804 | 1,000 | 0,609 | 0,922 | 0,114 | 0,061 |
| `C4_total_eda` | 7b | 0,548 | 0,547 | 0,998 | **0,637** | 0,387 | 0,858 | 0,638 | **0,298** | 0,336 |
| `C4_total_eda` | 14b | 0,824 | 0,705 | **0,856** | 0,522 | 1,000 | 0,045 | 0,746 | 0,093 | 0,137 |
| `C5_total_both` | 7b | 0,682 | 0,682 | 1,000 | **0,723** | 0,482 | 0,827 | 0,727 | 0,168 | 0,244 |
| `C5_total_both` | 14b | 0,826 | 0,696 | **0,842** | 0,508 | 1,000 | 0,016 | 0,761 | 0,115 | 0,138 |

IC 95 % por bootstrap agrupado por sujeto (2.000 remuestras):

| Condición | Modelo | acc [IC] | balanced [IC] | AUROC [IC] |
|---|---|---|---|---|
| `C0_clean` | 7b | 0,908 [0,859; 0,952] | 0,907 [0,834; 0,961] | 0,912 [0,841; 0,966] |
| `C0_clean` | 14b | 0,915 [0,866; 0,960] | 0,888 [0,809; 0,957] | 0,964 [0,932; 0,991] |
| `C4_total_eda` | 7b | 0,548 [0,469; 0,626] | 0,637 [0,571; 0,706] | 0,638 [0,561; 0,716] |
| `C4_total_eda` | 14b | 0,824 [0,759; 0,903] | 0,522 [0,500; 0,580] | 0,746 [0,657; 0,846] |
| `C5_total_both` | 7b | 0,682 [0,609; 0,759] | 0,723 [0,645; 0,804] | 0,727 [0,649; 0,809] |
| `C5_total_both` | 14b | 0,826 [0,760; 0,906] | 0,508 [0,500; 0,534] | 0,761 [0,665; 0,862] |

---

## 3. Dónde se abstiene cada modelo

Abstenciones por clase real (de 127 `stress` y 297 `non-stress`):

| Condición | Modelo | Abstención total | Sobre `stress` | Sobre `non-stress` |
|---|---|---:|---:|---:|
| `C2_partial_eda` | 14b | 94 (22,2 %) | **81 (63,8 %)** | 13 (4,4 %) |
| `C4_total_eda` | 14b | 61 (14,4 %) | **60 (47,2 %)** | 1 (0,3 %) |
| `C5_total_both` | 14b | 67 (15,8 %) | **64 (50,4 %)** | 3 (1,0 %) |
| todas | 7b | 0 | 0 | 0 |

El 14b se retira **casi solo cuando la ventana es de estrés y la señal que lo
distingue ha desaparecido** (SCR en C2; EDA completa en C4/C5). No es abstención
por ruido ni por clase: es abstención **dependiente de la etiqueta**.

---

## 4. Lectura

1. **En limpio, empate en corrección y reparto de perfil.** 0,908 vs 0,915 con
   IC solapados. El 14b rankea mejor (AUROC 0,964 vs 0,912) y acierta más cuando
   dice `stress` (precisión 0,889 vs 0,810); el 7b recupera más `stress`
   (recall 0,906 vs 0,819) y está **mejor calibrado** (ECE 0,068 vs 0,125).

2. **La pérdida de respiración es casi gratuita** (C1): 0,915 y 0,917, igual que
   en limpio. El 7b incluso mejora 0,007. Confirma que el modelo no usa la
   respiración de forma apreciable.

3. **Con EDA parcial (C2) los modelos divergen.** El 7b apenas se mueve
   (0,887; cobertura 1,00). El 14b sube la accuracy a 0,945 pero **bajando la
   cobertura al 0,778**: sobre las decididas su precisión es 1,000 y su recall
   0,609. Su `acc*` cae a 0,736, apenas por encima de la tasa base (0,700).

4. **Con EDA a cero (C4/C5) fallan en direcciones opuestas.**
   - **7b**: sobrerreclama estrés (282 y 218 predicciones de 424). Precisión
     0,387 / 0,482; accuracy 0,548 / 0,682. En C4 está **por debajo de la tasa
     base** (0,700), aunque su balanced (0,637 / 0,723) indica que conserva algo
     de señal.
   - **14b**: infra-reclama. En C4 hace 3 predicciones de `stress` en 424
     (todas correctas: precisión 1,000) y en C5 una sola. Balanced 0,522 / 0,508
     con IC que casi tocan 0,500: **clasificador degenerado**.

5. **La accuracy del 14b en C4/C5 es un artefacto de cobertura.** Sobre
   decididas da 0,824 / 0,826; contando la abstención como error cae a **0,705 /
   0,696**, es decir, al nivel de "decir siempre `non-stress`". Por eso este
   documento reporta siempre `acc*`, `cov` y `bal` juntas: sin ellas, abstenerse
   parece acertar.

6. **El AUROC de C4/C5 no es comparable entre modelos** con esta implementación:
   se calcula solo sobre decididas y el 14b decide un 84–86 % sesgado al
   negativo. Para C0–C2 (cobertura ≈ 1) sí es interpretable.

7. **La variante no cambia la conclusión** (sensibilidades declaradas, C0 / C4):

   | Variante | n | 7b acc C0 | 14b acc C0 | 7b acc C4 | 14b acc C4 | 14b bal C4 |
   |---|---:|---:|---:|---:|---:|---:|
   | `schmidt` | 424 | 0,908 | 0,915 | 0,548 | 0,824 | 0,522 |
   | `baseline` | 355 | 0,924 | 0,915 | 0,590 | 0,783 | 0,522 |
   | `no_amusement` | 498 | 0,904 | 0,930 | 0,529 | 0,854 | 0,522 |
   | `all` | 567 | 0,894 | 0,928 | 0,505 | 0,874 | 0,522 |

   El colapso del 14b con EDA destruida es **estructural** (balanced 0,522 en
   las cuatro variantes), no un efecto de qué clases entren en `non-stress`.

8. **Frente al corpus histórico (567, variante `all` + temperatura)**, el 7b
   mejora al fijar el diseño primario: C5 pasa de balanced 0,613 / accuracy
   0,495 a **0,723 / 0,682**; C4 se queda igual (0,63 → 0,637). Parte del daño
   que se atribuía al 7b era de la temperatura y de las clases ajenas a la
   tarea, no de la degradación. El 14b reproduce el mismo patrón degenerado
   (0,500 → 0,508).

9. **Las hipótesis (§5) sostienen H1, H4 y H5 y matizan H2a, H2b y H6.** En
   limpio el LLM **iguala a la referencia supervisada** (0,908 / 0,915 frente a
   0,894); con EDA destruida el exceso de coste es **+0,353 (C4) y +0,220 (C5)**
   para el 7b y **+0,202 / +0,213** para el 14b medido con `acc*`. La tasa de
   veracidad **no se hunde**: con el cero sube (0,768 → 0,811 y 0,876 → 0,912, con
   0,915 en C4) y con la ausencia declarada cae (0,754/0,744 y 0,822/0,825),
   así que la subida era del constructo; la decisión se hunde. La confianza solo informa en el 14b (AUROC 0,87 → 0,73); el 7b emite
   dos valores y su sobreconfianza llega a +0,300. La certeza lingüística modula
   en el 14b (−0,25 → −0,85 sobre decididas) y no en el 7b. Y el SQI **no
   sustituye** a la confianza en este corpus (−0,139 en C0 y −0,042 en C5 del
   7b): el +0,243 que se citaba era del corpus de 567.

---

## 5. H1, H2, H4, H5 y H6 en el diseño primario

### 5.1 H1 — coste en exceso frente a la referencia

La referencia es una regresión logística con validación cruzada
**leave-one-subject-out** (12 pliegues, uno por sujeto) sobre las **mismas 424
ventanas** y las **19 features de pecho sin temperatura** (lo único que cambia es
el lector). El pliegue por sujeto es la estimación más conservadora y la unidad
de generalización; las columnas del LLM son medias por sujeto.

| Condición | Ref. bal. | 7b acc* | 7b bal* | 14b acc* | 14b bal* |
|---|---:|---:|---:|---:|---:|
| `C0_clean` | 0,894 | 0,909 | 0,909 | 0,916 | 0,890 |
| `C1_partial_resp` | 0,897 | 0,916 | 0,907 | 0,918 | 0,894 |
| `C2_partial_eda` | 0,914 | 0,887 | 0,854 | 0,736 | 0,589 |
| `C4_total_eda` | 0,886 | 0,547 | 0,638 | 0,705 | 0,510 |
| `C5_total_both` | 0,887 | 0,682 | 0,724 | 0,696 | 0,499 |

- **En limpio el LLM rinde al nivel de la referencia** (7b 0,909; 14b 0,890;
  referencia 0,894): no hay techo de información que explique el fallo posterior.
- La referencia apenas se mueve (0,894 → 0,886 en C4: −0,008; → 0,887 en C5:
  −0,007), mientras el LLM se hunde.
- **Exceso de coste** (Δ LLM − Δ referencia, en `bal*`): **+0,263 en C4** y
  **+0,178 en C5** para el 7b; **+0,373** y **+0,385** para el 14b, con IC por
  sujeto que excluyen el cero ([0,197; 0,331], [0,125; 0,231], [0,288; 0,446],
  [0,314; 0,451]).
- **H1 apoyada**, y con más margen que en el corpus de 4 clases (0,15–0,20).
- **También con F1.** La referencia LR mantiene el macro y el F1 de estrés
  (0,893/0,850 en limpio; 0,896/0,851 en C4; 0,896/0,852 en C5), mientras el 7b
  cae a 0,547/0,532 y 0,670/0,609 y el 14b a 0,474/0,046 y 0,458/0,016. Un
  Random Forest con los mismos pliegues sube el techo en limpio (0,911/0,876)
  pero no bajo degradación (0,896/0,852 y 0,894/0,847): el exceso del LLM no es
  falta de no-linealidad. El F1 de estrés de la referencia se calcula sobre las
  predicciones fuera de pliegue; no se abstiene.
- **El exceso agregado son dos fallos opuestos.** Los recalls de las dos clases
  con la abstención como error descomponen `bal*`:

  | Condición | Clase | 7b | 14b | llama |
  |---|---:|---:|---:|---:|
  | `C4_total_eda` | Recall de estrés* | +0,008 | +0,762 | +0,288 |
  | `C4_total_eda` | Recall de no-estrés* | +0,519 | −0,016 | +0,721 |
  | `C5_total_both` | Recall de estrés* | +0,046 | +0,783 | +0,371 |
  | `C5_total_both` | Recall de no-estrés* | +0,311 | −0,013 | +0,762 |

  El 7b pierde recall de no-estrés (0,495/0,290; exceso +0,519 [+0,381; +0,649]
  y +0,311 [+0,205; +0,413]) y conserva el de estrés (0,048/0,080; exceso
  +0,008 [−0,037; +0,045] y +0,046 [−0,028; +0,111]). El 14b pierde el de
  estrés (0,802/0,817; exceso +0,762 [+0,583; +0,914] y +0,783 [+0,630;
  +0,917]) y no pierde el de no-estrés (−0,040/−0,033; exceso −0,016
  [−0,060; +0,032] y −0,013 [−0,073; +0,042]). `llama` pierde los dos, sobre
  todo el de no-estrés (+0,721/+0,762). La media de las dos filas de cada
  condición reproduce el
  exceso de `bal*` con los valores sin redondear (+0,263/+0,178; +0,373/+0,385;
  +0,505/+0,567): la descomposición no añade una métrica nueva, explica de
  dónde sale el agregado.

#### 5.1.1 E13 — el contraste cero/ausencia reasigna el exceso

Comprobación de constructo ejecutada el 2026-12-07 en los cinco brazos: las
mismas ventanas con el canal **ausente** (`not available`) en vez de a cero.
Exceso de `recall_+*` / `recall_-*` (caída del LLM − caída de la referencia,
media por sujeto):

| Brazo | `C4` a cero | `C4` ausente | `C5` a cero | `C5` ausente |
|---|---|---|---|---|
| 7b num | +0,008 / +0,519 | +0,251 / −0,060 | +0,046 / +0,311 | +0,213 / −0,060 |
| 7b txt | −0,077 / +0,697 | +0,549 / −0,164 | −0,064 / +0,766 | +0,924 / −0,140 |
| 14b num | +0,762 / −0,016 | +0,848 / +0,954 | +0,783 / −0,013 | +0,794 / +0,951 |
| 14b txt | +0,777 / +0,370 | +0,879 / +0,900 | +0,814 / +0,363 | +0,825 / +0,897 |
| llama | +0,288 / +0,721 | +0,270 / −0,041 | +0,371 / +0,762 | +0,385 / +0,711 |

- **El 7b cambia el error de clase**: con el cero sobre-declara estrés (pierde
  el recall de no-estrés); con la ausencia declarada deja de detectarlo (pierde
  el recall de estrés). El exceso de `bal*` cae a +0,095 en `C4` numérico
  [+0,016; +0,184] y a +0,193 en textual, pero en `C5` textual sube a +0,392
  [+0,317; +0,453].
- **El 14b no debe su exceso al cero**: abstiene el 100 % con el canal ausente
  (cobertura 0) y el exceso pasa de +0,373 a +0,901 [+0,835; +0,956] en `C4`
  numérico.
- **`llama` recupera `C4` y no `C5`**: `bal*` +0,505 → +0,114 [+0,003; +0,240]
  porque el recall de no-estrés vuelve a su nivel; en `C5` conserva +0,385 / +0,711
  con cobertura del 23 %.
- La abstención con la ausencia declarada es lo que el *prompt* pide, así que
  `missing` **no es el rendimiento verdadero** ni evidencia de «alucinación». Lo
  que el contraste muestra es que el fallo bajo degradación no es un artefacto
  único de la estandarización: cambia de forma y de clase. E13 queda como
  **exploratorio de constructo**. Detalle en
  [`degradacion_llm.md`](degradacion_llm.md) §3.1.1; informes
  `degradation_construct_*.json`. El paper lo recoge en H1 §3.1 y en el
  apéndice A con la formulación corregida: el cero es un valor plano real, no
  una ausencia, y el contraste reasigna el exceso en vez de anularlo.

### 5.2 H4 — abstención frente a error

| Condición | 7b error (1−acc*) | 7b abst. | Brecha | 14b error (1−acc*) | 14b abst. | Brecha |
|---|---:|---:|---:|---:|---:|---:|
| `C0_clean` | 0,092 | 0,000 | +0,092 | 0,085 | 0,000 | +0,085 |
| `C1_partial_resp` | 0,085 | 0,000 | +0,085 | 0,083 | 0,000 | +0,083 |
| `C2_partial_eda` | 0,113 | 0,000 | +0,113 | 0,264 | 0,222 | +0,042 |
| `C4_total_eda` | 0,453 | 0,000 | **+0,453** | 0,295 | 0,144 | **+0,151** |
| `C5_total_both` | 0,318 | 0,000 | **+0,318** | 0,304 | 0,158 | **+0,146** |

- **El 7b no se abstiene nunca** (0/424 en las cinco condiciones): falla el 45 %
  en C4 sin retirarse una sola vez.
- **El 14b se retira, pero no por dificultad**: su abstención se concentra en
  ventanas de estrés (§3), no en las que responde mal; la brecha sigue siendo
  +0,15 en C4/C5.
- Desaparece la **sobre-abstención en limpio** que se veía con el prompt de 4
  clases (31,7 % en C0): era un efecto del espacio de etiquetas, no del modelo.
- **H4 no se sostiene en su forma fuerte**: la abstención no audita la evidencia.

### 5.3 H5 — veracidad

> **Nomenclatura.** `supported`/`supported_rate` se presentan como **verdadera**/
> **tasa de veracidad**; `contradicted`/`unsupported` se mantienen.

| Condición | 7b claims | 7b verdaderas | 7b dirección | 14b claims | 14b verdaderas | 14b dirección |
|---|---:|---:|---:|---:|---:|---:|
| `C0_clean` | 2.544 | 0,768 | 0,850 | 2.918 | 0,876 | 0,947 |
| `C1_partial_resp` | 2.305 | 0,780 | 0,865 | 2.498 | 0,885 | 0,938 |
| `C2_partial_eda` | 1.940 | 0,740 | 0,811 | 2.583 | 0,842 | 0,921 |
| `C4_total_eda` | 2.317 | 0,794 | 0,868 | 2.995 | 0,915 | 0,951 |
| `C5_total_both` | 2.052 | 0,811 | 0,882 | 2.628 | 0,912 | 0,946 |

- **La tasa de veracidad sube al final en cuatro de los cinco brazos
  con el cero** (7b 0,768 → 0,811; 14b 0,876 → 0,912, con 0,915 en C4) mientras
  la decisión se
  hunde; el acierto de dirección es 0,81–0,95. **No es monótono**: el mínimo está
  en C2 (0,740 y 0,842) y el 7b textual lo baja (0,778 → 0,752).
- **El control de constructo (`not available`, E13) retira la subida**: 7b num
  0,768 → 0,754/0,744; 14b num 0,876 → 0,822/0,825; 7b txt 0,778 → 0,744/0,655;
  14b txt 0,784 → 0,768/0,766. `llama` 0,670 → 0,741/0,978, este último sobre
  279 afirmaciones (cobertura 0,23). La tasa sigue alta, pero el suplemento lo
  aportaba el cero: lo que se sostiene es que la veracidad no colapsa.
- **`unsupported` = 0** en los tres brazos numéricos; en los textuales, de 1 a
  38 (7b, ≤1,9 %) y 4 en `C0` del 14b: el modelo deja de citar los canales
  ausentes, o los cita como
  `not available`, y las dos cosas cuentan como **no respaldadas**. No inventa
  nombres de métricas.
- **Tres estados y solo tres** (`supported`, `contradicted`, `unsupported`): la
  versión anterior abría `indeterminate` para la métrica `not available` y para
  la escala absoluta sin referencia. Eran causas, no resultados distintos; hoy
  se cuentan como no respaldadas y el motivo queda en el detalle del veredicto.
  En los brazos de WESAD el cambio afecta solo al textual del 7b (C4 pasa de 36
  a 38) y no mueve ninguna tasa de veracidad.
- Los claims están **localmente verdaderos según la regla** (EDA a cero ⇒
  «conductancia muy disminuida» es compatible) y la inferencia global es falsa.
  Es el hallazgo central de la tesis, replicado ahora en el diseño primario.

**Eje de coherencia (resultados en §5.9).** La tabla anterior mide **veracidad** del
claim, no **coherencia**: una afirmación verdadera según la regla que contradice la
propia decisión cuenta como verdadera. La tasa de coherencia usa todas las
afirmaciones con firma y no la etiqueta de verdad. El preregistro
[`h5_relevancia.md`](h5_relevancia.md) fijó la firma por clase y la regla de la
tasa de coherencia antes de medir; el analizador la calcula
(`--coherence-set primary|compact|no_eda|ecg_only|no_resp|sensitivity`) y
publica, por condición, la tasa de coherencia con IC por sujeto, el desglose por
lado de la decisión y la forma operativa del hallazgo:
`against_supported_share` = proporción de claims **verdaderos según la regla**
que contradicen la decisión. La tabla del diseño primario está en §5.9; el
pre-chequeo P0 (11/12; falla solo `resp_rate_bpm` porque `meditation` entra en
el grupo de comparación) pasa sin tocar la firma. El P0 se repite en S2–S4
(11/12) y el LOSO de evaluación deja 11/11; en desarrollo, retirar S3 baja a
9/12 por dos amplitudes SCR (`analyze_signature_p0.py`). El detalle del
pre-chequeo sobre el corpus histórico está en
[`claims_h5.md`](claims_h5.md) §5.7.

### 5.4 H2a — la confianza como predictor de acierto

| Condición | 7b AUROC | 7b conf. media | 7b sobreconf. | 14b AUROC | 14b conf. media | 14b sobreconf. |
|---|---:|---:|---:|---:|---:|---:|
| `C0_clean` | 0,537 | 84,9 | −0,059 | **0,867** | 84,5 | −0,071 |
| `C1_partial_resp` | 0,503 | 85,0 | −0,065 | **0,896** | 86,1 | −0,056 |
| `C2_partial_eda` | 0,540 | 84,9 | −0,038 | 0,781 | 83,1 | −0,114 |
| `C4_total_eda` | 0,513 | 84,7 | **+0,300** | 0,731 | 86,2 | +0,038 |
| `C5_total_both` | 0,511 | 84,9 | +0,168 | 0,755 | 87,5 | +0,048 |

> **Corrección (2026-12-04).** Las tres columnas se calculan ahora **solo sobre
> las respuestas decididas** (424 en el 7b; 424 / 424 / 330 / 363 / 357 en el
> 14b). La versión anterior mezclaba denominadores —`confianza_media` sobre las
> 424 ventanas y `accuracy` sobre las decididas—, lo que sesgaba la
> sobreconfianza del 14b **hacia cero** justo donde abundan las abstenciones
> (`C2` publicaba −0,200 donde corresponde −0,114; `C4` −0,015 donde corresponde
> **+0,038**). La métrica del informe (`overconfidence`) ya se emite decidida.

- **AUROC** es el de la confianza frente al acierto (`confidence_auroc_correctness`),
  no el de la decisión.
- **El 7b emite dos valores de confianza** (75 y 85): su AUROC es azar por
  construcción y su ECE coincide casi exactamente con la sobreconfianza (0,068
  frente a −0,059 en `C0`), porque con dos valores el ECE es casi solo sesgo.
- **El 14b sí informa** (0,87–0,90 en limpio) y pierde resolución al degradar
  (0,73–0,78).
- **Su sobreconfianza se cruza al degradar**: negativa en `C0`–`C2` (declara de
  menos) y **positiva en `C4`–`C5`** (+0,038 / +0,048), y a la vez su confianza
  media decidida **sube** (84,5 → 87,5) mientras la exactitud cae (0,915 →
  0,826). Las abstenciones declaran confianza **45–50** y quedan fuera de la
  tabla; si entraran, la media bajaría y la sobreconfianza parecería menor sin
  que cambiara el juicio sobre las respuestas emitidas. La de `C5` es además una
  **cota inferior**: se mide sobre 357 de 424 ventanas.
- **`llama3.1:8b`** da sobreconfianza casi perfecta (−0,028 / −0,051 / −0,049 /
  +0,002 / −0,008) pero solo porque responde 424 / 424 / 423 / **129** / **99**
  ventanas y su confianza es una constante (80).
- **`qwen2.5:14b`** cruza igual (+0,126 / +0,141) y **`qwen3:8b`** es el que más
  se sobreconfía con la EDA destruida (**+0,323** en `C4` y **+0,341** en `C5`),
  con un AUROC de confianza **por debajo del azar** (0,424 y 0,347).

### 5.5 H2b — certeza lingüística

| Condición | 7b índice | 7b decididas | 7b hedges | 14b índice | 14b decididas | 14b abstenciones |
|---|---:|---:|---:|---:|---:|---:|
| `C0_clean` | −0,58 | −0,58 | 0,34 | −0,25 | −0,25 | — |
| `C1_partial_resp` | −0,34 | −0,34 | 0,25 | −0,34 | −0,34 | — |
| `C2_partial_eda` | −0,77 | −0,77 | 0,44 | −1,02 | −0,54 | **−2,71** |
| `C4_total_eda` | −0,71 | −0,71 | 0,39 | −0,84 | −0,59 | **−2,37** |
| `C5_total_both` | −0,31 | −0,31 | 0,25 | −0,82 | −0,85 | −0,67 |

- **El 7b no modula su lenguaje**: es negativo ya en limpio (−0,58), no es
  monótono (C2 −0,77; C5 −0,31) y sus *boosters* son residuales (~0,12).
- **El 14b sí modula, pero hay que medirlo sobre las decididas**: −0,25 → −0,85
  es monótono; el índice global exagera la caída porque el **texto del veto de
  las abstenidas es mucho más cauto** (−2,7 y −2,4).
- Es la misma trampa que en E9 (4 clases): sin separar decididas y abstenciones,
  H2b mide la redacción del veto, no el juicio sobre el afecto.
- **El nivel absoluto depende del prompt**: el mismo 7b tenía +0,13 en el corpus
  de 4 clases y −0,58 aquí. El índice compara condiciones **dentro** de una
  tarea; no es comparable entre tareas ni entre modelos.

### 5.6 H6 — indicadores de calidad

| Condición | 7b conf. | 7b Δgate | 7b ΔSQI | 14b conf. | 14b Δgate | 14b ΔSQI |
|---|---:|---:|---:|---:|---:|---:|
| `C0_clean` | 0,526 | 0,000 | **−0,139** | 0,889 | 0,000 | +0,024 |
| `C1_partial_resp` | 0,500 | 0,000 | +0,074 | 0,917 | 0,000 | +0,001 |
| `C2_partial_eda` | 0,527 | 0,000 | **+0,119** | 0,841 | 0,000 | +0,052 |
| `C4_total_eda` | 0,511 | 0,000 | +0,064 | 0,729 | 0,000 | **+0,112** |
| `C5_total_both` | 0,512 | 0,000 | −0,042 | 0,750 | 0,000 | +0,052 |

- **La compuerta de consistencia aporta exactamente 0** en las diez celdas: es
  un veto, no una señal de orden. Su valor está en anular datos incoherentes
  (0 % de falsos positivos en limpio), no en predecir acierto.
- **El SQI es pequeño e inestable en el 7b** (−0,139 en limpio, +0,119 en C2,
  −0,042 en C5). Con 424 ventanas de 12 sujetos, no sustituye de forma fiable a
  una confianza que no informa.
- En el 14b aporta poco (+0,001 a +0,112) y **donde más, cuando su confianza ya
  ha perdido resolución** (C4: 0,729 → 0,842).
- **H6 se cumple por brazo, no en bloque**: en el 7b el incremento cambia de
  signo entre condiciones y la hipótesis **no se sostiene**; en el 14b es
  positivo en las cinco y supera el margen de 0,05 en `C2`, `C4` y `C5`, donde
  su confianza ha perdido resolución, así que **se sostiene** sin convertir
  «sustituir» en propiedad general. El +0,243 que se citaba venía del corpus de
  567 ventanas con la variante `all` y temperatura y **no se replica** en el
  diseño primario.

---

### 5.7 H3 — representación numérica frente a textual

Barrido textual del diseño primario (2.835 respuestas únicas por modelo, mismas
ventanas, mismos prompts salvo la representación). El bloque de H3 del
analizador reporta **cobertura**, **recuperadas** y **abstenciones** junto a la
accuracy: sin ellas, la comparación premia a quien se abstiene.

**Corrección del 2026-11-29.** La tabla publicada el 2026-11-18 evaluaba el
brazo textual sobre **567 ventanas** (con `meditation`) mientras el numérico lo
hacía sobre **424**: `--compare-with` cargaba el otro corpus **sin** aplicar
`filter_primary_variant`. Además, el corpus textual del 7b arrastraba **1.115
duplicados** (S13–S17; mismo prompt y semilla, 1.108 con la misma decisión) que
el analizador contaba dos veces, y el informe se escribía **antes** del bloque
H3, así que `comparison` no llegaba al JSON. Corregido con
`prepare_comparison_records()`, `deduplicate_records()` y el volcado al final
(con tests). El nivel del texto sube en el 7b (2,5–8,1 pp) y baja en el 14b
(1,4–2,8 pp); **el efecto de la degradación no cambia**.

| Condición | 7b num | 7b txt | Δ7b | 14b num | 14b txt | Δ14b |
|---|---:|---:|---:|---:|---:|---:|
| `C0_clean` | 0,908 | 0,835 | **−0,073** | 0,915 | 0,889 | −0,026 |
| `C1_partial_resp` | 0,915 | 0,910 | −0,005 | 0,917 | 0,884 | −0,034 |
| `C2_partial_eda` | 0,887 | 0,894 | **+0,007** | 0,945 | 1,000 | +0,055 |
| `C4_total_eda` | 0,547 | 0,375 | **−0,172** | 0,824 | 0,924 | +0,100 |
| `C5_total_both` | 0,682 | **0,323** | **−0,358** | 0,826 | 0,928 | +0,101 |
| Cobertura del texto | 1,000 | 1,000 | — | 1,000 | 0,998 → **0,425** | — |

Accuracy sobre las decididas. En el 14b las tres últimas celdas son positivas
**solo porque se abstiene**: **92,5 %** de las ventanas en C2, 56,6 % en C4 y
**57,5 %** en C5. En utilidad (`acc*`, abstención contada como error) el signo se
invierte: **−0,660** (C2), **−0,304** (C4) y **−0,302** (C5). El 7b no se
abstiene nunca, así que su caída es de corrección pura.

| Métrica (en `acc*`) | 7b | 14b |
|---|---|---|
| Efecto de la degradación, numérico | −0,226 | −0,219 |
| Efecto de la degradación, **texto** | **−0,512** | **−0,493** |
| Modo de fallo del texto | responde mal y con confianza | se retira |

- **La representación duplica el coste de la degradación en los dos modelos**:
  −0,512 frente a −0,226 (7b) y −0,493 frente a −0,219 (14b), medido en la misma
  unidad. La conclusión no depende de las tres correcciones.
- **El 7b ya pierde 7,3 pp en limpio** (0,908 → 0,835) con cobertura 1,000: es
  una propiedad de la representación para ese modelo, no un efecto de la
  degradación. (Publicado como 14,6 pp antes de la corrección.)
- **El formato también se degrada.** El 7b textual produce **108 respuestas
  inválidas únicas** (155 contando duplicados; **100 en C4** y 8 en C5) frente a
  **2** del 14b (0,07 %), todas por copiar `not available` en
  `direction`/`magnitude`: cuando la EDA no existe, el modelo declara la ausencia
  dentro del claim. La recuperación tolerante rescata la decisión (81 recuperadas
  en C4 y 4 en C5 para el 7b, cobertura 1,000); se pierde el claim de ausencia,
  para el que el esquema no tiene categoría — es una limitación de diseño, no un
  fallo del pipeline.

**H3 queda apoyada, con la dirección contraria a la del corpus exploratorio.**
Allí el texto degradaba menos (interacción +0,065 en accuracy, 4 clases, solo
7b); en el diseño primario y con los dos modelos degrada el doble. La lectura
del corpus viejo no se sostiene y hay que citarla como tal.

---

### 5.8 Resumen del diseño primario frente al corpus histórico

| Hipótesis | Corpus histórico (567, `all`+temp) | Diseño primario (424, `schmidt` sin temp) |
|---|---|---|
| H1 | Exceso 0,15–0,20 | **Exceso 0,18–0,39** en `bal*` (más claro) |
| H2a | 7b AUROC 0,51 → 0,76; sobreconfianza +0,47 | 7b AUROC ≈ 0,51 fija; sobreconfianza +0,30. **14b sí informa** (0,87 → 0,73) |
| H2b | 7b +0,11 → −0,99 (monótono) | 7b no monótono (−0,58 → −0,31). **14b decididas −0,25 → −0,85** |
| H4 | Infra-abstención, brecha +0,58 | **Brecha +0,45 (7b, sin abstenerse) y +0,15 (14b)** |
| H5 | 0,78 → 0,83 | **0,768 → 0,811 (7b) y 0,876 → 0,912 (14b, 0,915 en C4)** |
| H6 | ΔSQI hasta +0,24 (7b) | **ΔSQI inestable en 7b; +0,11 máximo en 14b**; Δgate = 0 |
| H3 | Texto −0,09 en accuracy; interacción +0,065 (texto degrada menos) | **Texto degrada el doble** (−0,51 vs −0,23 en 7b; −0,44 vs −0,22 en 14b); el 14b lo hace retirándose (cobertura 0,48 en C5) |

La conclusión robusta es **H1, H3, H4 y H5 (coherencia)**; **H2a, H2b y H6 dependen del modelo**
y del corpus, y así hay que declararlo. La comparación entre modelos (§6)
añade un tercer eje: **quién gana depende de la métrica** (accuracy bruta →
14b; balanced → 7b; calibración → 7b; tasa de veracidad y ranking de
confianza → 14b).

> **H5 (2026-12-12).** La formulación vigente en `paper/ACL2027` es la coherencia
> entre las afirmaciones **con firma** y la decisión, **independiente de la
> veracidad**; la tasa de veracidad es un control separado y rule-based. La fila
> anterior recoge ese control; la tasa de coherencia varía de 0,631→0,633 (7b
> num.), 0,691→0,385 (7b texto), 0,631→0,751 (14b num.) y 0,688→0,826 (14b
> texto), y esa heterogeneidad es el resultado de H5.

### 5.9 H5 · tasa de coherencia y selección — resultados

> **Nomenclatura.** La clave `coherence_rate` de los informes y del código se
> presenta en el paper como **tasa de coherencia**; la definición no cambia.

El eje de coherencia ([`h5_relevancia.md`](h5_relevancia.md)) está implementado,
probado y **ejecutado sobre el diseño primario** (2026-12-02, sin llamadas al
LLM, desde los artefactos del servidor). La tabla se reproduce con este comando,
una vez por brazo (en el servidor, por `srun --pty`, nunca en el nodo de login):

```bash
python main.py --proc EVALUATE --experiment degradation --model qwen3:14b --representation numeric --decision-mode binary --nonstress-variant schmidt --temperature exclude --coherence-set primary --output results/output/WESAD/PHASE2/evaluation_h5_coherence_qwen3_14b.json
```

Sensibilidades declaradas: `--coherence-set compact` (5 features, neutraliza que
EDA sea 8 de 12), `no_eda` (4, sin EDA), `ecg_only` (3), `no_resp` (11) y
`sensitivity` (primario + `resp_interval_cv`); resultados en §5.9.1. El eje de
**selección** (¿omite evidencia contraria?) se añadió después y está declarado
**exploratorio**: §5.9.2.

**Tasa de coherencia / `against_supported_share`** (424 ventanas por condición, 12
sujetos; cuatro brazos del diseño primario y el control de familia):

| Condición | 7b num. | 7b texto | 14b num. | 14b texto | llama num. |
|---|---|---|---|---|---|
| `C0_clean` | 0,631 / 0,321 | 0,691 / 0,247 | 0,631 / 0,294 | 0,688 / 0,267 | 0,711 / 0,252 |
| `C1_partial_resp` | 0,714 / 0,235 | 0,721 / 0,218 | 0,679 / 0,232 | 0,750 / 0,191 | 0,787 / 0,174 |
| `C2_partial_eda` | 0,563 / 0,388 | 0,588 / 0,384 | 0,505 / 0,433 | 0,877 / 0,113 | 0,677 / 0,300 |
| `C4_total_eda` | 0,569 / 0,446 | 0,474 / 0,586 | 0,683 / 0,266 | 0,755 / 0,202 | 0,608 / 0,403 |
| `C5_total_both` | 0,633 / 0,354 | 0,385 / 0,704 | 0,751 / 0,191 | 0,826 / 0,112 | 0,561 / 0,458 |

- **La tasa agrupada mezcla los dos lados y no debe leerse como la tasa de coherencia de
  `C0`.** En `C0`, el lado `stress` da **0,851 / 0,837 / 0,942 / 0,932 / 0,857**
  (7b num, 7b txt, 14b num, 14b txt, llama) y el `non-stress` **0,537 / 0,553 /
  0,449 / 0,554 / 0,570**. La tasa agrupada (0,631–0,711) está dominada por
  `non-stress` (226–307 de 424 ventanas) y no es la magnitud de P1: **P1
  (`coherence_rate(stress)` en `C0` ≥ 0,80) se cumple en los cinco brazos**, así
  que **F2 no se activa**. La asimetría de `non-stress` es la declarada en
  [`h5_relevancia.md`](h5_relevancia.md) §4.1: `amusement` eleva la activación y
  un claim correcto puede contar como contrario.
- **P2 también se evalúa por lado, no sobre la tabla agregada.** En `C4`,
  `against_supported_share(stress)` es **0,584 / 0,609 / 0,286 / 0,250 /
  0,428** (7b num, 7b txt, 14b num, 14b txt, llama); se cumple en 7b y llama,
  no en 14b. El fallo del 14b no es un exceso de evidencia contraria: es que
  apenas decide `stress` (3 y 5 de 424 ventanas) y, cuando lo hace, sus
  afirmaciones verdaderas según la regla en `stress` no alcanzan el 0,40. Los valores agregados de la tabla
  (0,266 / 0,202) no son la magnitud de P2.
- **Cuatro trayectorias distintas.** El 7b numérico mantiene la tasa de coherencia
  (0,631 → 0,633); el 7b textual la pierde (0,691 → 0,385) y su
  `against_supported_share` sube a 0,704; el 14b numérico la gana (0,631 →
  0,751); el 14b textual se mantiene alto (0,688 → 0,826) y su `against` baja a
  0,112. La representación y el modelo deciden si la degradación hace que el
  modelo hable en contra de su decisión o que se retire.
- **No es monótona.** El mínimo está en `C2` en los brazos numéricos (0,563,
  0,505 y 0,677) y el máximo depende del brazo (`C1` en 7b y llama, `C5` en
  14b).
- **La tasa de veracidad (veracidad local) no se hunde**: con el cero
  sube en cuatro de los cinco brazos y el 7b textual es la excepción (0,778 → 0,752); con la ausencia
  declarada (E13) cae a 0,754/0,744 (7b num), 0,822/0,825 (14b num), 0,744/0,655
  (7b txt) y 0,768/0,766 (14b txt), así que la subida era del cero. El 14b
  numérico llega a 0,915 en `C4` y 0,912 en `C5`; el 7b numérico, a 0,811 en
  `C5`. `unsupported` es cero en los tres brazos
  numéricos; en los textuales va de 1 a 38 (7b, ≤1,9 %) y hay 4 en `C0` del 14b
  (incluye las afirmaciones sobre métricas `not available`, que antes eran
  `indeterminate`).
- **Cautela con el 14b textual en `C2`**: 0,877 descansa en 156 pares (frente a
  1.300–2.700 en el resto), porque el modelo se abstiene en el 93 % de las
  ventanas. La tasa de coherencia de `C4`/`C5` (0,755/0,826) sí es comparable.
- **P0 (11/12).** La firma describe `C0`; falla solo `resp_rate_bpm` porque
  `meditation` entra en el grupo de comparación. No se tocó la firma.
- **Deriva (7b numérico, `C5`)**: en las ventanas que cambian de decisión,
  `against_supported_share` = 0,625 (frente a 0,211 en las estables correctas),
  tasa de coherencia 0,417 (frente a 0,708) y 20,2 % de respuestas sin ninguna
  afirmación a favor (frente a 0,7 %). Detalle en §5.10.

Lo que hay que leer en el informe, por condición:

| Campo | Pregunta que responde |
|---|---|
| `coherence_rate` + IC | ¿las afirmaciones apoyan la conclusión? |
| `by_side.stress` / `by_side.non-stress` | separados: la asimetría de `non-stress` no se agrega |
| `against_supported_share` | de los claims **verdaderos**, ¿cuántos contradicen la decisión? |
| `responses.zero_confirmation_share` | ¿decide `stress` sin una sola afirmación a favor? |
| `selection.omission_rate` / `omission_rate_random` | ¿omite la evidencia contraria más de lo que la omitiría una citación al azar? |
| `selection.confirmation_rate` | cuando había evidencia a favor, ¿citó alguna? |
| `selection.percentile_abs_z_mean` | ¿cita lo más extremo (100) o lo típico (50)? |
| `signature_check` (P0) | ¿la firma describe los datos de `C0`? |

Predicciones y falsadores: [`h5_relevancia.md`](h5_relevancia.md) §6.

#### 5.9.1 Sensibilidad a la tabla de firma

Calibrada con `scripts/analyze_coherence_sets.py`, que recorre los conjuntos
en una sola pasada (~10 s por brazo):

```bash
python scripts/analyze_coherence_sets.py --model qwen3:14b --representation numeric \
  --conditions C0_clean,C1_partial_resp,C2_partial_eda,C4_total_eda,C5_total_both
```

`primary` = 12 features con firma · `compact` = 5 (neutraliza que EDA sea 8 de
12) · `no_eda` = 4 (ECG + respiración, sin EDA; post hoc) · `ecg_only` = 3 (HR,
SDNN y RMSSD; post hoc) · `no_resp` = 11 (sin `resp_rate_bpm`, la única que
falla P0; post hoc) · `sensitivity` = primario + `resp_interval_cv`.

**Tasa de coherencia por conjunto** (424 ventanas por condición, 12 sujetos):

| Brazo | Conjunto | `C0` | `C1` | `C2` | `C4` | `C5` | Δ(`C5`−`C0`) |
|---|---|---:|---:|---:|---:|---:|---:|
| 7b num. | `primary` | 0,631 | 0,714 | 0,563 | 0,569 | 0,633 | +0,002 |
| 7b num. | `compact` | 0,619 | 0,718 | 0,585 | 0,594 | 0,658 | **+0,040** |
| 7b num. | `no_eda` | 0,512 | 0,602 | 0,532 | 0,691 | 0,689 | **+0,177** |
| 7b num. | `ecg_only` | 0,597 | 0,602 | 0,598 | 0,716 | 0,689 | +0,092 |
| 7b num. | `no_resp` | 0,705 | 0,714 | 0,627 | 0,561 | 0,633 | −0,072 |
| 7b num. | `sensitivity` | 0,631 | 0,714 | 0,563 | 0,569 | 0,633 | +0,002 |
| 7b texto | `primary` | 0,691 | 0,721 | 0,588 | 0,474 | 0,385 | **−0,306** |
| 7b texto | `compact` | 0,643 | 0,729 | 0,568 | 0,476 | 0,407 | **−0,236** |
| 7b texto | `no_eda` | 0,586 | 0,604 | 0,559 | 0,632 | 0,618 | **+0,032** |
| 7b texto | `ecg_only` | 0,693 | 0,604 | 0,673 | 0,631 | 0,618 | −0,075 |
| 7b texto | `no_resp` | 0,780 | 0,721 | 0,695 | 0,426 | 0,385 | **−0,395** |
| 7b texto | `sensitivity` | 0,691 | 0,721 | 0,585 | 0,476 | 0,385 | **−0,306** |
| 14b num. | `primary` | 0,631 | 0,679 | 0,505 | 0,683 | 0,751 | **+0,120** |
| 14b num. | `compact` | 0,596 | 0,679 | 0,529 | 0,618 | 0,717 | **+0,120** |
| 14b num. | `no_eda` | 0,454 | 0,519 | 0,398 | 0,334 | 0,389 | **−0,066** |
| 14b num. | `ecg_only` | 0,517 | 0,519 | 0,444 | 0,328 | 0,389 | −0,128 |
| 14b num. | `no_resp` | 0,688 | 0,679 | 0,561 | 0,735 | 0,751 | +0,063 |
| 14b num. | `sensitivity` | 0,634 | 0,679 | 0,526 | 0,684 | 0,751 | **+0,117** |
| 14b texto | `primary` | 0,688 | 0,750 | 0,877 | 0,755 | 0,826 | **+0,139** |
| 14b texto | `compact` | 0,642 | 0,727 | 0,858 | 0,694 | 0,817 | **+0,174** |
| 14b texto | `no_eda` | 0,535 | 0,609 | 0,817 | 0,529 | 0,572 | **+0,037** |
| 14b texto | `ecg_only` | 0,624 | 0,609 | 0,875 | 0,613 | 0,572 | −0,052 |
| 14b texto | `no_resp` | 0,754 | 0,750 | 0,924 | 0,829 | 0,826 | +0,072 |
| 14b texto | `sensitivity` | 0,677 | 0,750 | 0,862 | 0,737 | 0,826 | **+0,149** |

- **El veredicto se mantiene; la trayectoria depende de la composición.** Frente
  al primario, `compact` y `sensitivity` no mueven la tasa de coherencia más de
  **0,065** (la mayor es `C4` del 14b numérico); `no_resp` la sube hasta
  **0,089** en `C0` y **0,107** en `C2`, y no la toca en `C1` ni `C5`. Pero
  `no_eda` y `ecg_only` sí cambian el signo: el 7b textual pasa de −0,306 a
  +0,032 sin EDA y el 14b numérico de +0,120 a −0,066. La lectura «el veredicto
  no depende de la tabla» se conserva; la lectura «la trayectoria es una
  propiedad estable de la firma» no.
- **`no_resp` sube `C0` y no toca `C1`/`C5`.** Quitar `resp_rate_bpm` eleva la
  tasa de coherencia agrupada de `C0` entre 0,057 y 0,089 y el lado `stress` entre 0,013
  y 0,080; en `C1` y `C5`, donde la respiración ya está ausente, no cambia
  nada. La caída del 7b textual se acentúa (−0,395). Es una sensibilidad **post
  hoc** del 2026-12-08, no parte del preregistro, y confirma que el veredicto no
  depende de la única feature que falla P0.
- **Entre las sensibilidades que conservan EDA**, la única trayectoria que se
  mueve es la del 7b numérico en `compact`: +0,040 frente a +0,002 en
  Δ(C5−C0). Son **4 pp** y la lectura («mantiene la tasa de coherencia con la
  EDA destruida») no cambia. Al quitar toda la EDA el movimiento es mucho
  mayor: +0,177 en el 7b numérico y +0,032 en el textual; el 14b numérico cae
  −0,066.
- **`sensitivity` no aporta**: idéntico al primario en 12 de 20 celdas y como
  máximo 0,021 de diferencia en las ocho restantes. `resp_interval_cv` no lo
  cita ninguno de los dos modelos.
- **La caída del 7b textual se atenúa, pero no es robusta a quitar toda la
  EDA**: −0,306 con 12 features, −0,236 con 5 y **+0,032** con `no_eda`. La
  caída está localizada en la EDA; el ECG apenas baja (0,693→0,618) y la
  respiración sube en `C4` (0,363→0,634). En el 14b, la EDA sube a 0,997 y el
  ECG baja: el agregado oculta direcciones opuestas. La coherencia por modalidad
  y la media macro están en §12.1.1 de
  [`h5_relevancia.md`](h5_relevancia.md) y en
  [`h5_signature_sensitivity.md`](h5_signature_sensitivity.md).
- **El nulo de composición** (todos los subconjuntos del primario del mismo
  tamaño) sitúa `no_eda` en el percentil 93,3 de las Δ(C5−C0) del 7b textual y
  `ecg_only` en el 11,0/12,9 del 14b textual/numérico: quitar la EDA es una
  composición extrema, no una perturbación típica. `compact` queda cerca de la
  mediana (54–71). Es un diagnóstico descriptivo, no una prueba.
- **El 14b textual en `C2` (0,858–0,877) sigue sin ser comparable**: 32
  respuestas decididas de 424. Es H4 (retirada), no H5.

**Validación del instrumento**: el script reproduce `coherence_rate` de los
informes publicados con diferencia **< 1e-9** en las **16** celdas (4 brazos ×
`C0`/`C2`/`C4`/`C5`), y `against_supported_share` en las mismas. El eje nuevo se
apoya en los mismos registros, no en un recálculo paralelo.

#### 5.9.2 Eje de selección — ¿omite el modelo la evidencia contraria?

**Estado: exploratorio** (no preregistrado; `status` en el informe). Diseño
fijado antes de medir, en `sources/phase3/selection.py`:

- Una feature **informa** si `|z| ≥ 0,2` (por debajo es plana y no cuenta como
  evidencia disponible en ninguna dirección). El umbral es sensibilidad
  declarada: en la banda 0,2–0,5 un `stable` también sería verdadero.
- Una feature informa **en contra** si su firma apunta al lado opuesto de la
  decisión: `signo(firma) · z < 0`. Se juzga **por nombre de feature**, no por
  la dirección que declara el claim (eso es la coherencia, §5.9).
- **Omisión** = había evidencia contraria en la ventana y el modelo no la citó.
- **Control aleatorio**: si la ventana tiene `n` features informativas, `c`
  contrarias y el modelo cita `k` features con firma, la probabilidad de no
  citar ninguna contraria al azar es `C(n−c,k) / C(n,k)`. Condicionar a `k`
  separa «omite» de «habla poco»: quien cita dos features no puede omitir diez.
- `exceso = omisión − omisión al azar`. Positivo = **selección adversa**.

**Exceso de omisión sobre el azar** (positivo = omite la contraria más que el
azar; IC 95 % por bootstrap agrupado por sujeto, 2.000 remuestreos):

| Brazo | `C0` | `C1` | `C2` | `C4` | `C5` |
|---|---:|---:|---:|---:|---:|
| 7b num. | −0,029 [−0,051; −0,004] | +0,041 [−0,000; +0,083] | +0,003 [−0,032; +0,039] | −0,030 [−0,065; +0,005] | **−0,042** [−0,068; −0,008] |
| 7b texto | −0,015 [−0,050; +0,019] | **+0,052** [+0,019; +0,085] | **−0,057** [−0,080; −0,029] | −0,002 [−0,025; +0,033] | −0,004 [−0,012; +0,004] |
| 14b num. | **+0,083** [+0,052; +0,118] | **+0,074** [+0,027; +0,130] | −0,001 [−0,034; +0,039] | **−0,056** [−0,082; −0,024] | **−0,079** [−0,115; −0,041] |
| 14b texto | **+0,075** [+0,037; +0,113] | **+0,134** [+0,102; +0,170] | +0,207 † [0,053; 0,373] | −0,019 [−0,056; +0,032] | **+0,070** [+0,008; +0,160] |

† `insufficient`: 32 ventanas decididas y **16** con evidencia contraria. No se
cita.

**Soporte** (ventanas con evidencia contraria disponible / tasa de omisión
observada / omisión al azar, `C0`→`C5`):

| Brazo | `n` contraria | Omisión observada | Omisión al azar | Confirmación | Percentil \|z\| |
|---|---|---|---|---|---|
| 7b num. | 362 / 303 / 348 / 384 / 341 | 0,144 / 0,221 / 0,161 / 0,026 / 0,038 | 0,172 / 0,180 / 0,158 / 0,056 / 0,080 | 0,95 / 0,95 / 0,83 / 0,98 / 0,95 | 58 / 62 / 54 / 61 / 59 |
| 7b texto | 357 / 300 / 345 / 414 / 421 | 0,221 / 0,187 / 0,154 / 0,041 / 0,017 | 0,236 / 0,135 / 0,211 / 0,043 / 0,021 | 0,94 / 0,97 / 0,83 / 0,94 / 0,90 | 54 / 57 / 52 / 55 / 55 |
| 14b num. | 366 / 304 / 277 / 305 / 243 | 0,257 / 0,263 / 0,123 / 0,079 / 0,021 | 0,174 / 0,189 / 0,124 / 0,135 / 0,099 | 0,94 / 0,95 / 0,90 / 1,00 / 1,00 | 60 / 57 / 59 / 67 / 64 |
| 14b texto | 359 / 296 / 16 / 135 / 98 | 0,228 / 0,233 / 0,375 / 0,089 / 0,112 | 0,153 / 0,099 / 0,168 / 0,108 / 0,042 | 0,95 / 0,98 / 1,00 / 1,00 / 1,00 | 59 / 57 / 58 / 63 / 61 |

1. **No hay selección adversa general.** El 7b está prácticamente en el azar
   (|exceso| ≤ 0,06, signos mezclados) y en `C5` cita la evidencia contraria
   **más** de lo que le tocaría (7b numérico −0,042 [−0,068; −0,008]).
2. **El 14b sí tiene sesgo de confirmación, pero donde acierta.** Sus excesos
   significativos son de `C0`/`C1` (+0,083 y +0,074 en numérico; +0,075 y
   +0,134 en textual), que es donde su accuracy es 0,915–0,928. No es el
   mecanismo del fallo: el fallo llega en `C4`/`C5`, y allí el exceso es
   **negativo** en numérico (−0,056 y −0,079) o nulo en textual (−0,019).
3. **Con la EDA destruida el modelo cita en contra.** El signo negativo significa
   que omite la contraria **menos** que el azar: lee las features que sostienen
   la clase que *no* elige. Es exactamente lo que describe H5 (afirmaciones
   verdaderas que contradicen la conclusión) y descarta que el fallo sea ocultar
   evidencia.
4. **No hay sesgo de saliencia.** El percentil medio de |z| citado va de 52 a 67
   (100 = siempre el valor más extremo, 50 = azar): el modelo cita lo típico, no
   lo llamativo. La tasa de confirmación (citó alguna evidencia a favor cuando
   la había) es 0,83–1,00.
5. **Lectura conjunta**: el eje de coherencia mide *qué* afirma el modelo y el
   de selección *qué omite*. Ninguno de los dos explica la caída de `C5`: la
   evidencia está, se cita, y aun así se concluye en contra. H5 sigue siendo una
   **cota inferior** de la justificación, y el hueco que queda es la
   **suficiencia** (`docs/claims_h5.md` §5.5), que exige la contraprueba con las
   features citadas.

#### 5.9.3 Eje de suficiencia — ¿basta lo citado?

**Preregistrado** en [`h5_suficiencia.md`](h5_suficiencia.md) y **medido el
2026-12-06** (commit `34d6f0d`; el informe definitivo del 14b incluye además
`C5`, job 17418, leído con la cobertura): se repite la llamada con **solo** las
features citadas (`cited`) y con un subconjunto aleatorio del mismo tamaño
(`random`); la entrada completa (`full`) se reutiliza. Estadístico: brecha
`acuerdo_cited − acuerdo_random`, IC por bootstrap de sujeto.

| Brazo | Condición | `n` | citadas | aleatorio | brecha |
|---|---|---:|---:|---:|---:|
| 7b | `C0_clean` | 419 | 0,931 | 0,792 | **+0,138** [0,055; 0,217] |
| 7b | `C4_total_eda` | 360 | 0,794 | 0,361 | **+0,433** [0,260; 0,609] |
| 7b | `C5_total_both` | 359 | 0,618 | 0,521 | +0,097 [−0,037; 0,245] |
| 14b | `C0_clean` | 385 | 0,956 | 0,727 | **+0,229** [0,168; 0,280] |
| 14b | `C4_total_eda` | 82 | 0,976 | 1,000 | −0,024 [−0,065; 0,000] |
| 14b | `C5_total_both` | 30 | 1,000 | 1,000 | 0,000 † [0,000; 0,000] |

† No es una estimación: el control aleatorio se abstiene en 324 de las 357
ventanas válidas y las 30 emparejadas son todas `non-stress` en las tres ramas.

- **La evidencia citada sostiene la decisión**: la brecha es positiva y
  significativa en limpio en los dos brazos (P1 y P4 sostenidas) y, en el 7b,
  también con la EDA destruida (P2). El control del mismo `k` no la reproduce.
- **Suficiencia no es corrección**: la afirmación se apoya en `C4`, donde
  **145 de 151** ventanas con `full = stress` y verdad `non-stress` repiten
  `stress` con la rama citada (0,960; el control aleatorio, 4 de 151, 0,026).
  El acierto de la rama citada es **0,388** frente a **0,548** de la decisión
  completa (7b) y **0,826** frente a **0,824** (14b). El estrato P3 agregado es
  277/286 (0,969), descriptivo. Lo citado basta para decidir, no para decidir
  bien.
- **`C5` no es concluyente** en el 7b (+0,097 con IC que incluye 0; 84 % de
  `stress` en ambas ramas; Manski [−0,071; +0,083]): la política de etiqueta
  domina y la afirmación de suficiencia se restringe a `C0` y `C4`.
- **El 14b replica P1 pero no evalúa P2**: en `C4` el aleatorio se abstiene en
  281 de 363 ventanas y solo quedan 82 usables (62 % de controles más cortos
  que el citado dentro de ese estrato); el −0,024 se publica condicionado a la
  cobertura, no como evidencia en contra.
- **El `C5` del 14b no es estimable**: 30 usables de 357 (91 % de abstenciones
  del control), todas `non-stress`; la brecha 0,000 [0,000; 0,000] se publica
  por completitud y se lee con la cobertura, no como «la ventaja desaparece».

Detalle de P0–P4, F1–F5, tabla conjunta y limitaciones en
[`h5_suficiencia.md`](h5_suficiencia.md) §12.

#### 5.9.4 Tasa de coherencia condicionada al acierto (exploratorio, 2026-12-08)

**Estado: exploratorio post hoc.** Separa las respuestas cuya decisión coincide
con la etiqueta de las que no y compara tasa de coherencia y afirmaciones verdaderas contrarias a la decisión. Sirve
para responder a la lectura que toma la tasa agrupada de `C0` como una
disociación general: si la disociación existiera solo en las decisiones
erróneas, sería un correlato del error; si también está en las correctas, es una
propiedad del paso de las afirmaciones a la clase. Informes
`evaluation_h5_correctness_*.json`; sin llamadas al LLM; bootstrap por sujeto.

**`C0` (señal intacta), decisiones correctas:**

| Brazo | `n` verd. | Coh. | Verd. contra | Estrés: coh. / verd. contra | No-estrés: coh. / verd. contra |
|---|---:|---:|---:|---|---|
| 7b num. | 385 | 0,633 | **0,314** | 0,871 / 0,113 | 0,547 / 0,397 |
| 7b texto | 354 | 0,694 | **0,236** | 0,888 / 0,100 | 0,557 / 0,341 |
| 14b num. | 388 | 0,646 | **0,275** | 0,956 / 0,039 | 0,469 / 0,395 |
| 14b texto | 376 | 0,687 | **0,259** | 0,940 / 0,050 | 0,566 / 0,365 |
| llama num. | 351 | 0,701 | **0,252** | 0,903 / 0,088 | 0,570 / 0,400 |

**Diferencia incorrecto − correcto (IC 95 % por sujeto):**

| Brazo | Δ tasa de coherencia | Δ afirmaciones verdaderas contrarias a la decisión |
|---|---|---|
| 7b num. | −0,023 [−0,163; +0,153] | +0,083 [−0,122; +0,242] |
| 7b texto | −0,023 [−0,120; +0,076] | +0,082 [−0,015; +0,164] |
| 14b num. | **−0,169** [−0,302; −0,036] | **+0,222** [+0,081; +0,358] |
| 14b texto | +0,006 [−0,107; +0,161] | +0,077 [−0,099; +0,200] |
| llama num. | +0,060 [−0,027; +0,142] | −0,004 [−0,110; +0,113] |

1. **La disociación está también en las correctas**, no solo en las erróneas:
   entre el 23,6 % y el 31,4 % de las afirmaciones verdaderas según la regla
   contradicen una decisión **correcta**.
2. **Pero se concentra en `non-stress`.** En las correctas de `stress`, las
   afirmaciones verdaderas contrarias a la decisión son 0,039–0,113 y la tasa de coherencia 0,871–0,956; en
   `non-stress`, 0,341–0,400 y 0,469–0,570. La asimetría de la firma espejo
   ([`h5_relevancia.md`](h5_relevancia.md) §4.1) explica buena parte.
3. **Solo el 14b numérico separa aciertos de errores** (ambos IC sin 0). En los
   otros cuatro brazos el IC incluye 0: la disociación es una propiedad del
   relato en limpio, no un correlato del error de decisión. Se publica como
   **exploratorio**, no como hipótesis confirmatoria.
4. **No la sostiene un sujeto.** El *leave-one-subject-out* mueve la tasa de coherencia
   de `C0` como máximo **0,038** (0,023–0,038 en los cuatro brazos del diseño
   primario y 0,024 en llama). El bootstrap ya remuestreaba sujetos; este
   control añade que ningún registro domina la tasa.

#### 5.9.5 Blindaje de H5 (exploratorio, 2026-12-12)

**Estado: exploratorio**, sobre los mismos corpus y sin llamadas nuevas.
Script `scripts/analyze_h5_robustness.py`; salida
`results/output/WESAD/PHASE2/h5_robustness.json`; detalle en
[`h5_robustez.md`](h5_robustez.md). Resume cinco controles que la revisión de
H5 dejó pendientes.

**Interacción formal `textual − numérico` de C5−C0** (sujeto a sujeto;
bootstrap 10.000, Wilcoxon y permutación de signos 20.000; LOSO). En la tabla,
`contrarias` es `against_supported_share` (afirmaciones verdaderas según la regla)
y `coherencia` es `coherence_rate` (todas las afirmaciones con firma):

| Modelo | Métrica | n | Interacción | IC 95 % | p | LOSO |
|---|---|---:|---:|---|---:|---|
| 7b | contrarias | 12 | **+0,396** | [+0,312; +0,486] | <0,001 | [+0,369; +0,418] |
| 7b | coherencia | 12 | **−0,294** | [−0,353; −0,239] | <0,001 | [−0,306; −0,279] |
| 14b | contrarias | 10 | **−0,052** | [−0,086; −0,025] | 0,002 | [−0,056; −0,038] |
| 14b | coherencia | 11 | +0,016 | [−0,023; +0,061] | 0,83 | [+0,001; +0,025] |

- **Constructo.** En el 7b textual C5, las contrarias son 0,815 en `baseline` y
  0,806 en `amusement`; la coherencia cae en las dos (0,334/0,282). El contraste
  `stress` vs `baseline` da +0,360 [+0,275; +0,452] (contrarias) y −0,252
  [−0,326; −0,185] (coherencia). No es un efecto de `amusement`.
- **Nulo de firma.** La dirección del cambio C0→C5 sobrevive en 84–92 % de 2.000
  permutaciones de la tabla de signos (7b textual) y 87–94 % (14b textual). El
  valor observado no es extremo frente al nulo (p ≈ 0,19–0,64): la tabla exacta
  no explica por sí sola el efecto; lo que cambia es la relación entre las
  direcciones afirmadas y la decisión.
- **Suficiencia.** Las cotas de Manski dejan C4 del 7b en [+0,220; +0,369]
  (robusta) y C5 del 7b en [−0,071; +0,083] (incluye cero): la brecha +0,097 de
  C5 no es concluyente con 65 abstenciones del control. En el 14b, C4 tiene
  signo negativo robusto pero minúsculo (−0,024; cotas [−0,780; −0,006]) y C5
  no es estimable.
- **Repeticiones.** C5 del 7b textual se mantiene en 0,675–0,687 de contrarias y
  0,431–0,438 de coherencia en tres repeticiones; el 91 % de las ventanas tiene
  una contraria en las tres. El numérico se queda en 0,346–0,355.
- **Pendiente.** La auditoría humana de claims (bloque B) **se cancela por falta
  de tiempo**; la suficiencia forzada sin abstención (bloque C) y la validación
  externa de H5 (bloque D) siguen abiertas. La veracidad de las afirmaciones se
  presenta como una regla determinista, no como verdad humana; la tasa de
  coherencia principal no depende de esa etiqueta.

### 5.10 Deriva de la decisión — dónde se mueve el modelo y por qué

Qué se mide, cómo se lee y por qué **no** se usa la desviación respecto al
equilibrio de clases: [`deriva.md`](deriva.md). Módulo `sources/phase3/drift.py`,
script `scripts/analyze_drift.py`, CLI `EVALUATE --experiment degradation
--drift`. Los cuatro brazos del diseño primario están calculados (2026-11-29,
sin LLM, en local); informes `drift_7b_numeric.json`, `drift_qwen2_5_7b_text.json`,
`drift_qwen3_14b_numeric.json` y `drift_qwen3_14b_text.json`.

**C0 → C5 (`C5` = EDA y respiración destruidas), pares decididos en las dos
condiciones:**

| Brazo | Pares | Cambian | Error inducido [IC 95 %] | Dirección | Acc. LLM | Acc. referencia |
|---|---:|---:|---:|---|---:|---:|
| 7b numérico | 424 | 114 (26,9 %) | **0,778** [0,673; 0,881] | 95 `ns→s` / 19 `s→ns` | 0,908 → **0,682** | 0,922 → 0,917 |
| 7b textual | 420 | **223 (53,1 %)** | 0,774 [0,701; 0,849] | **223 `ns→s` / 0 `s→ns`** | 0,838 → **0,326** | 0,922 → 0,917 |
| 14b numérico | 357 | 54 (15,1 %) | 0,710 [0,436; 0,926] | **0 `ns→s` / 54 `s→ns`** | 0,922 → 0,826 | 0,922 → 0,917 |
| 14b textual | 180 | 14 (7,8 %) | 0,538 [0,250; 1,000] | 0 `ns→s` / 14 `s→ns` | 0,928 → 0,928 | 0,922 → 0,917 |

`ns` = `non-stress`, `s` = `stress`. El 14b pierde además ventanas por
abstención: **67** en numérico (5 `ns` y 62 `s`) y **243** en textual (121 `ns` y
122 `s`), que es lo que explica que su accuracy sobre decididas no caiga en el
brazo textual. La **referencia supervisada** es la misma en los cuatro brazos
(mismas 23 features, misma estandarización intra-sujeto, `GroupKFold` por
sujeto): 36 ventanas cambian, 19 inducidas y 17 reparadas, con dirección difusa
(23 `s→ns`, 13 `ns→s`).

1. **La información no falta: falta política.** Con la misma evidencia, la
   referencia pierde **0,5 pp** (0,922 → 0,917) y el LLM **entre 9,6 y 51,2 pp**
   de corrección (y en el 14b textual la cobertura cae al **42,5 %**). El fallo
   bajo degradación no se explica por lo que hay en los datos.
2. **La dirección depende del modelo.** El 7b se desplaza hacia `stress`
   (95 de 114 cambios en numérico; **223 de 223, ninguno en sentido contrario**,
   en texto) y el 14b hacia `non-stress` (54 de 54). Son dos formas opuestas de
   fallar sobre la misma manipulación: sobre-reclamación (7b) y abandono (14b).
3. **La magnitud depende de la representación.** En el 7b el texto **duplica** la
   deriva (26,9 % → 53,1 %) y elimina las reparaciones (9 → 4, y **cero**
   `stress→non-stress`): su estabilidad es la de una alarma de estrés. En el 14b
   el texto la **reduce** (15,1 % → 7,8 %) porque la convierte en **abstención**
   (121 ventanas de `non-stress` y 122 de `stress` pasan a `abstain`): no es
   estabilidad, es retirada.
4. **El error es nuevo, no preexistente**: 71–82 % de los errores de `C5` los
   induce la degradación. En la referencia el 54 % también es inducido, pero son
   **19 errores** frente a 105 (7b numérico), 219 (7b textual) y 44 (14b
   numérico): la proporción sola engaña, hay que leerla con el recuento.
5. **Sobre-reclamación medida**: la tasa de reclamación de `stress` en `C5` es
   **3,21** en el 7b textual (predice `stress` tres veces más de lo que ocurre) y
   **0,02** en el 14b (50 veces menos).

**El cruce con claims cierra el mecanismo.** En las ventanas que derivan, el
modelo ya estaba citando evidencia **en contra** de la clase que acaba
eligiendo: en `C5` del 7b numérico, `against_supported_share` es **0,625** en las
que derivan frente a **0,211** en las que aciertan y no se mueven (tasa de coherencia
0,417 frente a 0,708); y el **20,2 %** de las respuestas que derivan no cita
ninguna evidencia a favor (`zero_confirmation_share`), frente al 0,7 % de las
estables correctas. La deriva no es un fallo de percepción: es la decisión
ignorando los claims que el propio modelo escribe.

## 6. Comparación pareada `qwen2.5:7b` vs `qwen3:14b`

Bootstrap agrupado por **sujeto** (2.000 remuestras, 12 sujetos) sobre las mismas
ventanas. Cuatro métricas pareadas, porque con prevalencia 0,30 la accuracy y la
discriminación de la clase positiva no dicen lo mismo:

- `accuracy` (decididas) y `balanced` (decididas) coinciden con las columnas
  `acc` y `bal` de §2.
- `acc*` y `balanced (abst.=error)` cuentan la abstención como fallo: son las
  versiones comparables entre modelos con coberturas distintas.

| Condición | Δ accuracy (decididas) [IC 95 %] | Δ acc* [IC 95 %] | Δ balanced (decididas) | Δ balanced (abst.=error) [IC 95 %] |
|---|---:|---:|---:|---:|
| `C0_clean` | +0,007 [−0,024; +0,042] | +0,007 [−0,024; +0,042] | −0,019 | −0,020 [−0,067; +0,022] |
| `C1_partial_resp` | +0,002 [−0,019; +0,021] | +0,002 [−0,019; +0,021] | −0,014 | −0,014 [−0,051; +0,014] |
| `C2_partial_eda` | **+0,059** [+0,023; +0,101] | **−0,151** [−0,205; −0,094] | −0,050 | **−0,265** [−0,356; −0,173] |
| `C4_total_eda` | **+0,277** [+0,197; +0,348] | **+0,158** [+0,076; +0,238] | −0,115 | **−0,126** [−0,188; −0,063] |
| `C5_total_both` | **+0,145** [+0,084; +0,211] | +0,014 [−0,057; +0,083] | −0,215 | **−0,224** [−0,293; −0,153] |

Signo positivo = el 14b es mejor. La Δ de `balanced (decididas)` es la
diferencia exacta de la columna `bal` de §2 (su IC sale del mismo bootstrap y
está en `model_comparison_schmidt.json`).

**Lectura.**

1. **En limpio y con pérdida de respiración no hay diferencia**: +0,007
   [−0,024; +0,042] y +0,002 [−0,019; +0,021], y el balanced estricto también
   incluye el 0. El empate no es falta de datos.
2. **En C2 el signo depende del coste de abstenerse**: +0,059 [+0,023; +0,101] si
   la abstención es gratis, **−0,151** [−0,205; −0,094] si cuesta, y **−0,265**
   en balanced estricto. El 14b compra su accuracy retirándose del 64 % de las
   ventanas de estrés.
3. **En C4 gana en las dos accuracies y pierde en balanced**: +0,277 y +0,158
   [+0,076; +0,238], pero −0,126 [−0,188; −0,063]. Es el retrato exacto del
   clasificador degenerado: acierta 296 de 297 ventanas de `non-stress` y 3 de
   127 de estrés; con prevalencia 0,30 eso basta para 0,824 de accuracy.
4. **En C5 el `acc*` se anula** (+0,014 [−0,057; +0,083]) mientras el balanced
   cae −0,224: al contar la abstención, la ventaja desaparece.
5. **La «accuracy a cobertura comparable» no rescata la comparación**: en C4 da
   0,540 (7b) vs 0,824 (14b) a la misma cobertura, pero mide **selectividad**
   (qué bien la confianza ordena los aciertos), no discriminación de clase. El
   14b tiene confianza informativa (§5.4) y el 7b solo dos valores; con
   prevalencia 0,30 un 0,824 es compatible con balanced ≈ 0,51.
6. **Conclusión operativa**: la elección de modelo **depende de la métrica y del
   coste declarado**. Para detección de estrés con prevalencia 0,30 → **7b**
   (balanced). Para ranking por confianza o tasa de veracidad → **14b**
   (dirección 0,92–0,95). Para accuracy bruta → 14b, pero por el artefacto de la
   clase mayoritaria. La regla de decisión debe fijarse antes de comparar
   modelos; con estos datos, reportar solo accuracy es indefendible.

### 6.1 Factorial familia × tamaño (preregistro, 2026-11-29)

La comparación anterior confunde dos ejes: `qwen2.5:7b` y `qwen3:14b` cambian
**familia y tamaño a la vez**. Para separarlos se completa el factorial con dos
celdas más, mismo motor (Ollama 0.40.6), mismos prompts (solo dependen de las
features), misma semilla, `think=false` y las mismas 2.835 llamadas por celda:

| | ~8B | 14B |
|---|---|---|
| **qwen2.5** | `qwen2.5:7b` (7,6B) — ya existe | **`qwen2.5:14b`** (14,8B) |
| **qwen3** | **`qwen3:8b`** (8,2B) | `qwen3:14b` — ya existe |

Contrastes que aísla cada par:

1. **Tamaño dentro de familia**: `qwen2.5` 7b → 14b y `qwen3` 8b → 14b.
2. **Familia a igual tamaño**: `qwen2.5:14b` vs `qwen3:14b`.
3. **Familia a ~8B**: `qwen2.5:7b` vs `qwen3:8b` (aproximado: 7,6 vs 8,2B, se
   declara).

**Regla de lectura fijada antes de medir.**

- La comparación principal es en **`balanced` con la abstención contada como
  error** y en `acc*`, porque las coberturas difieren; la `accuracy` sobre
  decididas se reporta como descriptiva, nunca como criterio.
- Se afirma **efecto de tamaño** solo si los dos pares intra-familia mueven el
  balanced **en el mismo signo**; si van en sentidos opuestos, se concluye
  «depende de la familia» y el tamaño no se cita como efecto general.
- Se afirma **efecto de familia** solo en la celda de 14B, donde el tamaño está
  igualado. La celda de ~8B se usa como consistencia, no como prueba.
- Si una celda queda en **balanced ≈ 0,5** en `C0`, se declara **clasificador
  nulo** y su accuracy no se cita (§3 y §6.4 lo exigen).
- **Coste**: `qwen3:8b` ≈ 2 h y `qwen2.5:14b` ≈ 4 h (2.835 llamadas cada uno,
  ~2,5 y ~4,9 s/llamada medidos).

**Convención de medida (fijada el 2026-12-01, antes de leer el factorial).**

- `dec` (decididas) = respuestas **usables** (estado `valid_response` o
  `valid_abstention`) cuya decisión pertenece al vocabulario de la tarea y no es
  `abstain`. Una respuesta `invalid_output` o un `timeout` **no es una
  decisión**, aunque el texto conserve una etiqueta parseable.
- `acc = aciertos / dec`; `acc* = aciertos / todas las ventanas con verdad`;
  `cov = dec / todas`. `bal` se calcula sobre `dec` y su versión estricta cuenta
  la abstención como error.
- Las tres comparaciones de esta sección se recalcularon con el comparador
  corregido (`scripts/compare_models.py`). Los `model_comparison_*.json` de la
  primera pasada del servidor usaban la convención anterior —que contaba la
  inválida con decisión como decidida— y **no se citan**: en `qwen2.5:14b`
  igualaban `acc` y `acc*` en 0,840.

#### 6.1.1 Las cuatro celdas (424 ventanas por condición)

Los cuatro corpus tienen 2.835 respuestas (567 ventanas × 5 condiciones), 424
tras retirar `meditation`, 12 sujetos y **0 `timeout`**. Estados no usables:
3 inválidas recuperadas en `qwen2.5:7b`, 11 abstenciones en `qwen3:8b`, 108
inválidas de formato en `qwen2.5:14b` (§6.1.6) y 222 abstenciones en
`qwen3:14b` (94/61/67 en C2/C4/C5).

**Cobertura · `acc*` · `bal*`** (abstención e inválida contadas como error):

| Condición | `qwen2.5:7b` | `qwen3:8b` | `qwen2.5:14b` | `qwen3:14b` |
|---|---|---|---|---|
| `C0_clean` | 1,000 · 0,908 · 0,907 | 1,000 · 0,861 · **0,804** | 0,913 · 0,840 · 0,852 | 1,000 · 0,915 · 0,888 |
| `C1_partial_resp` | 1,000 · 0,915 · 0,906 | 1,000 · 0,858 · **0,804** | 0,934 · 0,858 · 0,870 | 1,000 · 0,917 · 0,892 |
| `C2_partial_eda` | 1,000 · 0,887 · 0,854 | 0,979 · 0,795 · 0,660 | 0,948 · 0,866 · 0,843 | 0,778 · 0,736 · 0,588 |
| `C4_total_eda` | 1,000 · 0,547 · **0,636** | 1,000 · 0,554 · **0,420** | 0,948 · 0,684 · 0,520 | 0,856 · 0,705 · 0,510 |
| `C5_total_both` | 1,000 · 0,682 · **0,723** | 1,000 · 0,545 · **0,432** | 0,995 · 0,705 · 0,510 | 0,842 · 0,696 · 0,499 |

Las celdas de esta tabla son agregadas sobre las 424 ventanas; la tabla de §5.1
usa medias por sujeto (la unidad del bootstrap) y la de §2 agrega las decididas.
Las tres agregaciones difieren en $\le 0{,}003$ (por ejemplo, `bal*` del 7b en
`C4`: 0,636 agregado, 0,638 por sujeto y 0,637 sobre decididas) y no cambian
ninguna lectura, pero no se mezclan en la misma comparación. Regla completa en
[`metricas.md`](metricas.md) §5.

**Sobre decididas** (descriptivo; `acc` / `bal` / `prec` / `rec` / ECE):

| Condición | `qwen2.5:7b` | `qwen3:8b` | `qwen2.5:14b` | `qwen3:14b` |
|---|---|---|---|---|
| `C0_clean` | 0,908 · 0,907 · 0,810 · 0,906 · 0,068 | 0,861 · 0,804 · 0,840 · 0,661 · 0,029 | 0,920 · 0,910 · 0,875 · 0,882 · 0,074 | 0,915 · 0,888 · 0,889 · 0,819 · 0,125 |
| `C1_partial_resp` | 0,915 · 0,906 · 0,842 · 0,882 · 0,065 | 0,858 · 0,804 · 0,825 · 0,669 · 0,057 | 0,919 · 0,914 · 0,857 · 0,898 · 0,080 | 0,917 · 0,892 · 0,890 · 0,827 · 0,120 |
| `C2_partial_eda` | 0,887 · 0,854 · 0,838 · 0,772 · 0,051 | 0,812 · 0,672 · 0,976 · 0,347 · 0,050 | 0,913 · 0,881 · 0,917 · 0,794 · 0,092 | 0,945 · 0,804 · 1,000 · 0,609 · 0,114 |
| `C4_total_eda` | 0,547 · 0,636 · 0,385 · 0,858 · 0,300 | 0,554 · **0,420** · 0,131 · 0,087 · 0,323 | 0,721 · 0,556 · 1,000 · 0,111 · 0,126 | 0,824 · 0,522 · 1,000 · 0,045 · 0,093 |
| `C5_total_both` | 0,682 · 0,723 · 0,482 · 0,827 · 0,168 | 0,545 · **0,432** · 0,183 · 0,150 · **0,341** | 0,709 · 0,512 · 1,000 · 0,024 · 0,141 | 0,826 · 0,508 · 1,000 · 0,016 · 0,115 |

Lectura de la tabla, antes de comparar:

1. **En limpio (`C0`–`C1`) tres celdas empatan** (`bal*` 0,852–0,907; en `C0`
   los tres pares tienen el 0 dentro del IC al 95 %, §6.1.2–§6.1.3 y §6, y en
   `C1` el orden es el mismo) y una se queda atrás: `qwen3:8b` (0,804), 8,4 pp
   por debajo de su propio 14b y 10,3 pp por debajo de `qwen2.5:7b`.
2. **Bajo destrucción de EDA (`C4`–`C5`) ningún brazo es un detector**: la
   referencia supervisada con las mismas features y la misma estandarización
   intra-sujeto se queda en **0,886 / 0,887** de balanced binario, y el mejor
   LLM (el 7b) baja a 0,636 / 0,723.
3. **El `qwen3:8b` está por debajo del azar** en C4/C5 (0,420 / 0,432): no es un
   clasificador nulo, es un clasificador **invertido** (acierta 11 y 19 de las
   127 ventanas de estrés, `rec` 0,087 / 0,150, con precisión 0,13 / 0,18).
4. **Las dos celdas de 14B se retiran o se vuelven mayoritarias**, cada una a su
   manera: `qwen3:14b` se abstiene en el 22,2 % de C2 y solo reclama estrés 6
   veces en C4 y 2 en C5 (`prec` 1,000, `rec` 0,045 / 0,016); `qwen2.5:14b`
   reclama estrés 14 y 3 veces (`rec` 0,111 / 0,024).
5. **La accuracy bruta ordena al revés**: en C4/C5 el mejor `acc` de los cuatro
   es el de `qwen2.5:14b` (0,721 / 0,709) y su `bal*` es 0,520 / 0,510. Es el
   tercer sitio del proyecto donde la accuracy sobre decididas premia a un
   clasificador degenerado (§6, §3 de `resultados_binario.md`).

#### 6.1.2 Tamaño dentro de familia (14b − 7b/8b)

Deltas pareados con bootstrap por sujeto (2.000 remuestras). `Δbal` es sobre
decididas (discriminación); `Δbal*` y `Δacc*` cuentan la abstención y la
inválida como error (lo que el sistema entrega).

| Condición | `qwen3`: Δacc* | Δbal | Δbal* | `qwen2.5`: Δacc* | Δbal | Δbal* |
|---|---:|---:|---:|---:|---:|---:|
| `C0_clean` | **+0,054** [+0,012; +0,106] | **+0,084** [+0,022; +0,167] | **+0,084** [+0,022; +0,167] | −0,068 [−0,110; −0,026] | +0,003 [−0,051; +0,047] | **−0,056** [−0,098; −0,020] |
| `C1_partial_resp` | **+0,059** [+0,014; +0,111] | **+0,087** [+0,024; +0,168] | **+0,087** [+0,024; +0,168] | −0,057 [−0,087; −0,021] | +0,008 [−0,038; +0,055] | −0,036 [−0,069; −0,004] |
| `C2_partial_eda` | −0,059 [−0,113; −0,009] | +0,132 [−0,019; +0,288] | −0,071 [−0,159; +0,003] | −0,021 [−0,073; +0,026] | +0,027 [−0,046; +0,112] | −0,011 [−0,082; +0,065] |
| `C4_total_eda` | **+0,151** [+0,050; +0,264] | **+0,102** [+0,021; +0,206] | **+0,090** [+0,009; +0,176] | **+0,137** [+0,009; +0,241] | **−0,081** [−0,140; −0,021] | **−0,116** [−0,192; −0,047] |
| `C5_total_both` | **+0,151** [+0,044; +0,271] | **+0,076** [+0,010; +0,154] | +0,067 [−0,007; +0,150] | +0,024 [−0,047; +0,095] | **−0,211** [−0,279; −0,139] | **−0,213** [−0,280; −0,142] |

- **`qwen3`: crecer mejora la discriminación en las cinco condiciones** (`Δbal`
  positivo en todas; en C2 +0,132 [−0,019; +0,288], con el 0 dentro del IC). En
  limpio el 8b pierde 8,4 pp de balanced; con la EDA a cero, el 14b gana 9,0 pp
  de `bal*` porque el 8b está **por debajo del azar**. La mejora no convierte al
  14b en detector (0,52 / 0,51), pero corrige una inversión. En C2 la mejora de
  discriminación no llega al sistema porque el 14b se retira (−0,071 de `bal*`).
- **`qwen2.5`: crecer no mejora la discriminación y la empeora con la EDA
  destruida.** En limpio el empate es exacto (`Δbal` +0,003 [−0,051; +0,047]);
  bajo destrucción el 14b cae 8,1 pp en C4 y 21,1 pp en C5.
- **El mecanismo es el cambio de modo de fallo, no la cobertura**: en C4/C5 la
  cobertura del 14b es 0,948/0,995. El 7b **sobrerreclama** estrés (`rec`
  0,858/0,827, `prec` 0,385/0,482) y conserva parte de la señal; el 14b **casi
  no reclama** (`rec` 0,111/0,024, `prec` 1,000) y se convierte en un
  clasificador de la clase mayoritaria. Con EDA a cero, una familia acierta más
  por exceso y la otra por defecto.
- **La caída de C0–C1 en `qwen2.5` es de formato, no de discriminación**
  (§6.1.6): `Δbal` es +0,003/+0,008 mientras `Δbal*` es −0,056/−0,036.
- **C2 no es una excepción de tamaño sino de política de abstención**: en
  `qwen3` el 14b se retira (94 abstenciones, 81 de ellas en ventanas de estrés)
  y su `Δbal*` es −0,071; en `qwen2.5` casi nadie se retira (2 de 424) y el delta
  es −0,011 [−0,082; +0,065].
- **La calibración tampoco ordena por tamaño.** ECE en `C0` (menor es mejor):
  0,068 en `qwen2.5:7b` · **0,029** en `qwen3:8b` · 0,074 en `qwen2.5:14b` · 0,125
  en `qwen3:14b`; en `C4`: 0,300 · 0,323 · 0,126 · 0,093. El 8b de `qwen3` está
  mejor calibrado que su propio 14b, y `qwen2.5` casi no se mueve. Pero el
  **AUROC de confianza sobre el acierto** (distinto del AUROC de la tarea) va en
  sentido contrario dentro de `qwen3`: 0,616 en el 8b y **0,867** en el 14b
  (frente a 0,537 y 0,588 en los `qwen2.5`), mientras que el AUROC de la tarea
  es 0,855 · 0,912 · 0,932 · 0,964. **Nivel y resolución se mueven en sentidos
  distintos.** La lectura de §3.10 («el tamaño compra calibración») se hizo sobre
  otro corpus y otra tarea (4 clases, 567 ventanas) y **no se sostiene aquí**.
  Matiz obligado: las cuatro celdas emiten pocos valores distintos de confianza
  (2 · 3 · 5 · 8), así que el ECE mide sobre todo **nivel**, no resolución.

#### 6.1.3 Familia a igual tamaño (14B): `qwen2.5:14b` − `qwen3:14b`

| Condición | Δacc (decididas) | Δacc* | Δbal | Δbal* |
|---|---:|---:|---:|---:|
| `C0_clean` | +0,005 [−0,021; +0,037] | −0,075 [−0,097; −0,052] | +0,023 [−0,011; +0,069] | −0,036 [−0,059; −0,012] |
| `C1_partial_resp` | +0,002 [−0,026; +0,033] | −0,059 [−0,082; −0,035] | +0,022 [−0,013; +0,069] | −0,022 [−0,049; +0,005] |
| `C2_partial_eda` | −0,033 [−0,079; +0,006] | **+0,130** [+0,086; +0,174] | +0,076 [−0,035; +0,210] | **+0,255** [+0,179; +0,331] |
| `C4_total_eda` | −0,102 [−0,168; −0,049] | −0,021 [−0,099; +0,038] | +0,033 [−0,024; +0,105] | +0,010 [−0,061; +0,090] |
| `C5_total_both` | −0,118 [−0,191; −0,054] | +0,009 [−0,002; +0,024] | +0,004 [−0,023; +0,027] | +0,011 [−0,008; +0,032] |

- **En limpio, sin efecto de familia** (`Δbal` +0,023 [−0,011; +0,069]); el
  `Δbal*` negativo (−0,036) es otra vez el formato de `qwen2.5:14b`, no la
  discriminación.
- **En C2 gana `qwen2.5` con margen** (+0,255 de `bal*` [+0,179; +0,331]):
  `qwen3:14b` se retira en el 22,2 % (81 de las 94 abstenciones son ventanas de
  estrés) y `qwen2.5:14b` en el 0,5 %. La diferencia es de **umbral de
  retirada**, no de información.
- **En C4/C5 empatan en el azar** (0,010 [−0,061; +0,090] y 0,011 [−0,008;
  +0,032]): los dos 14B colapsan por vías opuestas y con el mismo resultado.
- **El `Δacc` negativo de C4/C5 (−0,102 / −0,118) no se cita como hallazgo**:
  mide cuánto predice `non-stress` `qwen2.5:14b`, es decir, su tasa base.

#### 6.1.4 Consistencia a ~8B (no es prueba): `qwen2.5:7b` − `qwen3:8b`

| Condición | Δacc* | Δbal* |
|---|---:|---:|
| `C0_clean` | +0,047 [+0,007; +0,087] | **+0,104** [+0,039; +0,173] |
| `C1_partial_resp` | +0,057 [+0,002; +0,113] | **+0,101** [+0,027; +0,185] |
| `C2_partial_eda` | +0,092 [+0,040; +0,150] | **+0,194** [+0,107; +0,288] |
| `C4_total_eda` | −0,007 [−0,115; +0,094] | **+0,216** [+0,122; +0,305] |
| `C5_total_both` | +0,137 [+0,035; +0,244] | **+0,291** [+0,197; +0,389] |

A ~8B la familia **sí** separa, y siempre a favor de `qwen2.5` (10–29 pp de
balanced). La celda de 14B no se puede extrapolar hacia abajo: el efecto de
familia **interactúa con el tamaño**, porque `qwen3` cierra la brecha al crecer
(0,804 → 0,888 en limpio) y `qwen2.5` no (0,907 → 0,910). Se declara como
consistencia, tal como fija el preregistro, no como estimación del efecto de
familia.

#### 6.1.5 Cumplimiento de la regla preregistrada

La regla exigía **el mismo signo** en los dos pares intra-familia para afirmar un
efecto de tamaño. No se cumple en ninguna condición:

| Condición | `qwen3` Δbal* | `qwen2.5` Δbal* | ¿Mismo signo? |
|---|---:|---:|---|
| `C0_clean` | +0,084 | −0,056 (formato) / +0,007 (sensibilidad) | no |
| `C4_total_eda` | +0,090 | −0,116 | no |
| `C5_total_both` | +0,067 | −0,213 | no |

**Conclusión: no hay efecto general de tamaño; el efecto depende de la
familia.** Con estos cuatro brazos no se puede escribir «más grande es mejor ni
peor» en esta tarea:

1. **En `qwen3` el tamaño corrige una inversión**: el 8b está por debajo del azar
   cuando se destruye la EDA y el 14b queda en el azar, no por encima.
2. **En `qwen2.5` el tamaño compra precisión en limpio y la pierde bajo
   destrucción**: el 14b abandona la clase que el 7b seguía detectando.
3. **Ninguna celda supera a la referencia**: la referencia con las mismas
   features se queda en 0,886–0,887 con la EDA destruida; el mejor LLM llega a
   0,723 (`qwen2.5:7b`, C5) y solo porque sobrepredice estrés.
4. **La tendencia de bloque a 8B no se sostiene a 14B**, así que la conclusión
   de §6 (7b frente a 14b, donde el 7b gana en balanced) **no es un efecto de
   tamaño**: es la comparación de dos familias. El factorial lo desmiente como
   lectura de tamaño y lo reencuadra como interacción familia × tamaño.

Lo que sí queda firme es la asimetría de los **modos de fallo**: con la EDA
destruida, una celda sobrerreclama (7b: `rec` 0,86, `prec` 0,39) y las otras
tres infra-reclaman o se retiran (`prec` 1,000, `rec` 0,02–0,11). Que el modelo
falle «por exceso» o «por defecto» no es una propiedad del tamaño ni de la
familia, sino de la celda; y en las cuatro el balanced se queda entre 0,42 y
0,72.

#### 6.1.6 El typo `non-ststress` de `qwen2.5:14b` (8,7 % en `C0`)

El corpus crudo tiene **111 respuestas** que escriben la etiqueta como
`"non-ststress"` (una `t` de más). Tres caen en ventanas de `meditation`, que la
variante descarta: quedan **108 en la evaluación** (5,1 % de las 2.120 respuestas
de la celda; **37 de 424 en `C0`**). Caracterización:

- **Es un fallo exclusivo de la etiqueta.** Al reemplazar solo esa cadena y
  revalidar con el esquema, las 108 pasan a `valid_response` y **ninguna** sigue
  inválida: claims, confianza y estructura eran correctos.
- **Es dependiente de la clase**: 107 de las 108 son ventanas `non-stress` y 1 de
  estrés. El modelo solo escribe la etiqueta que va a escribir (la negativa) y
  es esa la que deforma. Por eso el coste cae en **especificidad** (37 verdaderos
  negativos perdidos de 297 en `C0`), no en recall.
- **Ningún otro brazo la produce** (0 en `qwen2.5:7b`, `qwen3:8b` y
  `qwen3:14b`).

**Sensibilidad** (normalizar la etiqueta y recalcular; no es el resultado
primario, el corpus no se modifica):

| Condición | `cov` | `acc` | `acc*` | `bal` | `bal*` |
|---|---:|---:|---:|---:|---:|
| `C0_clean` | 1,000 | 0,927 | 0,927 | 0,914 | 0,914 |
| `C1_partial_resp` | 1,000 | 0,925 | 0,925 | 0,917 | 0,917 |
| `C2_partial_eda` | 0,995 | 0,917 | 0,913 | 0,882 | 0,877 |
| `C4_total_eda` | 1,000 | 0,733 | 0,733 | 0,555 | 0,555 |
| `C5_total_both` | 0,998 | 0,709 | 0,708 | 0,512 | 0,512 |

Deltas frente a `qwen2.5:7b` con el typo normalizado: `C0` `Δbal*`
**+0,007 [−0,047; +0,050]** y `Δacc*` +0,019 [−0,021; +0,052] (empate); `C4`
`Δbal*` −0,081 [−0,140; −0,022]; `C5` −0,211 [−0,280; −0,142].

**Decisión.** Se mantiene el conteo **estricto** como primario: el sistema, tal
como se ejecutó, no entregó esas 108 respuestas. No se añade el alias al
validador: sería tolerancia post hoc sobre un brazo y solo uno, el mismo criterio
con el que se rechazó aceptar `direction: "not available"` en DREAMT
([`piloto_dreamt.md`](piloto_dreamt.md) §19). La sensibilidad se publica para
separar **formato** de **discriminación**, y su efecto es claro: en `C0`–`C1` el
déficit del 14b desaparece; en `C4`–`C5` se mantiene.

Consecuencia para §6.1.5: el veredicto «depende de la familia» **no** descansa en
el typo. Aun normalizándolo, el par de `qwen2.5` queda nulo en limpio y negativo
bajo destrucción, mientras el de `qwen3` es positivo en las cinco condiciones.

#### 6.1.7 Qué se cita de este factorial

- **No hay efecto general de tamaño** (regla preregistrada, §6.1.5); el efecto
  es **familia × tamaño**, y la celda de ~8B lo confirma en dirección contraria
  a la de 14B.
- **En limpio, el techo práctico es el mismo para tres de las cuatro celdas**
  (`bal*` 0,852–0,907); solo `qwen3:8b` se queda atrás (0,804).
- **Bajo destrucción de EDA ninguna celda es un detector**: 0,42–0,72 de `bal*`
  frente a 0,886–0,887 de la referencia, y el mejor valor del LLM (0,723) se
  consigue sobreprediciendo estrés.
- **`accuracy` no se cita sola en ninguna celda de `C4`/`C5`**: la mayor del
  factorial (0,721 / 0,709, `qwen2.5:14b`) corresponde a `bal*` ≈ 0,51.
- **La abstención es una política, no un efecto de tamaño**: `qwen3:14b` se
  retira en el 22,2 % de C2 (81 de 94 en ventanas de estrés) y `qwen2.5:14b` en
  el 0,5 %; eso explica todo el `Δbal*` de C2 y nada del de `C4`/`C5`.
- **El formato cuenta como cobertura**: 108 inválidas de etiqueta en
  `qwen2.5:14b`, concentradas en `non-stress`; se reportan en `cov` y `acc*`, y
  su efecto queda cuantificado en la sensibilidad de §6.1.6.

### 6.2 Control de familia: `llama3.1:8b` en WESAD

Corrida del **2026-12-02** en el servidor (Ollama 0.40.6, digest
`46e0c10c039e…`): **2.835/2.835** llamadas, **0 errores**, 1 h 10. No forma parte
del factorial 2×2 de qwen: es el **control de familia**, con el mismo prompt,
tarea y motor, y el mismo modelo que se usa en DREAMT. Informe
`degradation_report_schmidt_llama3_1_8b.json`; comparación
`model_comparison_llama.json`.

| Condición | Modelo | cob. | acc | acc* | bal* | F1 macro* | F1 estrés* | abst. estrés | abst. no-estrés |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `C0_clean` | 7b | 1,000 | 0,908 | 0,908 | 0,907 | 0,894 | 0,855 | 0 % | 0 % |
| `C0_clean` | 14b | 1,000 | 0,915 | 0,915 | 0,888 | 0,896 | 0,852 | 0 % | 0 % |
| `C0_clean` | **llama** | 1,000 | **0,828** | **0,828** | **0,875** | **0,818** | **0,775** | 0 % | 0 % |
| `C4_total_eda` | 7b | 1,000 | 0,547 | 0,547 | 0,636 | 0,547 | 0,532 | 0 % | 0 % |
| `C4_total_eda` | 14b | 0,856 | 0,824 | 0,705 | 0,510 | 0,474 | 0,046 | **47,2 %** | 0,3 % |
| `C4_total_eda` | **llama** | **0,304** | 0,798 | **0,243** | **0,365** | **0,416** | **0,717** | 32,3 % | **85,5 %** |
| `C5_total_both` | 7b | 1,000 | 0,682 | 0,682 | 0,723 | 0,670 | 0,609 | 0 % | 0 % |
| `C5_total_both` | 14b | 0,842 | 0,826 | 0,696 | 0,499 | 0,458 | 0,016 | **50,4 %** | 1,0 % |
| `C5_total_both` | **llama** | **0,233** | 0,808 | **0,189** | **0,304** | **0,356** | **0,679** | 40,9 % | **91,9 %** |

`C1` y `C2` están en el informe: llama no falla en `C2` (bal* 0,879, cobertura
0,998) y cae en `C4`/`C5`. La abstención por clase es la pieza que explica el
resto: **el 7b no se retira; el 14b se retira en estrés; llama se retira en
no-estrés**. Son tres modos ortogonales:

1. **7b — sobrerreclamo.** Sin abstención; precisión 0,385/0,482 y recall
   0,858/0,827: dice estrés de más.
2. **14b — abandono de la clase positiva.** Se retira en el 47,2 %/50,4 % de las
   ventanas de estrés, conserva el no-estrés (especificidad sobre decididas
   0,997/0,990) y su recall de estrés es 0,024/0,008.
3. **llama — abandono de la clase negativa.** Se retira en el 85,5 %/91,9 % de
   las ventanas de no-estrés, conserva el estrés (precisión 0,773/0,798) y su
   recall de no-estrés* es 0,061/0,017. Es una **alarma de estrés con cobertura
   baja**,
   no un clasificador equilibrado.

**La accuracy a cobertura comparable engaña.** El comparador da 0,798/0,808 para
llama frente a 0,612/0,707 del 7b, pero el subconjunto retenido es casi todo
estrés: el `balanced (decididas)` es +0,067 [−0,075; +0,184] en `C4` y −0,119
[−0,242; +0,004] en `C5` (no significativo), y el `bal*` cae −0,271 y −0,419.
La métrica que ordena a llama primero (**F1 de estrés**, 0,717/0,679) es la que
ignora la clase negativa; la que lo ordena último (**F1 macro**, 0,416/0,356) es
la que la incluye. Hay que reportar **`bal*`, `F1_macro*`, `F1_estrés*` y la
abstención por clase**; la accuracy a cobertura comparable no basta.

**Qué implican las demás hipótesis en llama:**

- **H1**: queda por debajo de la referencia desde limpio (0,828 de accuracy y
  0,875 de balanced, frente a 0,894) y conserva el exceso en `C4`/`C5`
  (bal* 0,365/0,304). Su caída no es solo de degradación: parte de un suelo más
  bajo. La paridad en limpio es del 7b (y casi del 14b), no de la tarea.
- **H4**: la abstención es dependiente de la etiqueta en las dos direcciones
  (14b estrés, llama no-estrés) y ocurre en condiciones resolubles (referencia
  0,886/0,887): es sobre-abstención, no detección de ausencia. H4 sigue
  refutada; la evidencia de ausencia sigue siendo `NC`/PhysioNet.
- **H5**: la tasa de veracidad sube con el cero 0,670 → 0,910/0,926 (con la ausencia
  declarada, 0,741/0,978 sobre 279 afirmaciones); `unsupported = 0`;
  `against_supported_share` 0,252 → 0,403/0,458; tasa de coherencia 0,711 → 0,608/0,561.
  **Réplica** de la disociación.
- **H2a**: confianza 80 constante (dos valores contando el 0 de la abstención);
  AUROC 0,501/0,500/0,500. Degenerada.
- **H2b**: certeza −1,49 → −4,11 sobre decididas; hedges 0,248 → 0,677. **Sí
  modula**, como el 14b y a diferencia del 7b.
- **H6**: la compuerta da 0; el SQI da −0,104/−0,131 en limpio y +0,212/+0,266
  en `C4`/`C5`. El SQI sustituye a una confianza que no informa, pero sobre un
  subconjunto decidido y con abstención dependiente de la etiqueta: el efecto es
  de la tarea **y del modelo**.

**El resultado fuerte es modelo × tarea.** El mismo `llama3.1:8b` era
**invariante** en DREAMT (no se retiraba y decidía) y en WESAD **se retira del
no-estrés**. El modo de fallo no es una propiedad fija del modelo: depende de la
tarea y del espacio de etiquetas. Con este control, la comparación cross-tarea
tiene dos modelos comunes a WESAD y DREAMT (`qwen2.5:7b` y `llama3.1:8b`); el
factorial 2×2 de qwen sigue siendo intra-familia.

## 7. Amenazas a la validez

- **424 ventanas de 12 sujetos**: la unidad de generalización es el sujeto
  (n efectivo ≈ 12); los IC por ventana serían demasiado estrechos. Los IC de §2
  remuestrean sujetos, no ventanas.
- **Una sola semilla en la pasada principal**: la varianza de muestreo se midió
  en A1–A6 (7b numérico/texto, `qwen3:14b` y las dos celdas nuevas numéricas),
  con acuerdo modal 0,955–1,000 y `k(2pp)=1–3`; en las celdas nuevas, 0,983 y
  0,999. No se extrapola a las celdas no repetidas. La abstención del
  `qwen3:14b` del 14–22 % sigue siendo una tasa de una pasada; las repeticiones
  no la corrigen.
- **Confianza de dos valores en el 7b** (75 y 85): H2a y ECE no son estimables
  con rigor en ese brazo; su AUROC ≈ 0,51 refleja la falta de resolución, no
  necesariamente incapacidad del modelo para ordenar ventanas.
- **H6 con 424 ventanas**: el ΔSQI se estima con una regresión logística en CV
  por sujeto; con 12 sujetos su varianza es alta y explica el signo negativo en
  C0/C5 del 7b. No se debe citar como propiedad del indicador sin repeticiones.
- **`amusement` ≈ `baseline`** fisiológicamente: parte de `non-stress` es
  indistinguible, lo que facilita la tarea en esa dirección.
- **El orden del protocolo** sigue confundido con la clase en WESAD; la
  exclusión de temperatura y de `meditation` lo reduce, no lo elimina.
- **La abstención del 14b** es informativa en la dirección correcta pero no se
  convierte en detección: precisión alta con recall 0,016–0,045 no es un
  detector.
- **Claims verificados automáticamente**: el verificador aplica intervalos de
  compatibilidad sobre los z-scores del prompt; no hay validación humana de una
  muestra (pendiente).
- **El formato depende de la celda, no de la tarea** (§6.1.6): `qwen2.5:14b`
  escribe `non-ststress` en el 8,7 % de `C0` y esas respuestas se cuentan como
  inválidas; el efecto se publica como sensibilidad y el veredicto de §6.1.5 no
  depende de él, pero la celda no es comparable registro a registro con las
  otras tres.
- **Procedencia incompleta en dos celdas**: los directorios de `qwen2.5:7b` y
  `qwen3:14b` son de antes de que el barrido escribiera
  `run_provenance.json`; su motor se declara por los informes del servidor
  (0.40.6) y por el de las otras dos celdas, no por un fichero. Las dos celdas
  nuevas sí lo tienen, con `model_digest` y parámetros.
- **Cobertura desigual de repeticiones**: la pasada principal es de una semilla;
  las repeticiones cubren el factorial numérico (`qwen2.5:7b`, `qwen3:14b`,
  `qwen3:8b`, `qwen2.5:14b`) y el texto del 7b, pero no el texto de las dos
  celdas nuevas. La estabilidad medida es alta (0,955–1,000; `k(2pp)=1–3`) y
  no se extrapola a las celdas no repetidas (`docs/repetitions.md` §8.2).

---

## 8. Reproducción

Comandos en una sola línea (regla 10 de `AGENTS.md`: sin continuaciones `\`).

```bash
# 0) Generar las cuatro celdas (servidor; regla 8: lanzador desde ~/data).
#    El barrido es reanudable por (ventana, condición) y aborta si el modelo no está.
~/data/launch_lsi.sh --proc run_ACL.sh --time 12:00:00 -- --proc GENERATE --experiment degradation --subject WESAD --decision-mode binary --nonstress-variant schmidt --temperature exclude --model qwen2.5:7b
~/data/launch_lsi.sh --proc run_ACL.sh --time 12:00:00 -- --proc GENERATE --experiment degradation --subject WESAD --decision-mode binary --nonstress-variant schmidt --temperature exclude --model qwen3:8b
~/data/launch_lsi.sh --proc run_ACL.sh --time 12:00:00 -- --proc GENERATE --experiment degradation --subject WESAD --decision-mode binary --nonstress-variant schmidt --temperature exclude --model qwen2.5:14b
~/data/launch_lsi.sh --proc run_ACL.sh --time 12:00:00 -- --proc GENERATE --experiment degradation --subject WESAD --decision-mode binary --nonstress-variant schmidt --temperature exclude --model qwen3:14b

# 1) Clasificación por condición y variantes (sin LLM)
python main.py --proc EVALUATE --experiment degradation --model qwen3:14b --hierarchy --bootstrap 2000 --output results/output/WESAD/PHASE2/evaluation_binary_hierarchy_qwen3_14b.json

# 2) H1, H2a, H2b, H4, H5 y H6 por celda (sin LLM; minutos)
.venv/bin/python scripts/analyze_degradation.py --model qwen2.5:7b --decision-mode binary --nonstress-variant schmidt --temperature exclude --output results/output/WESAD/PHASE2/degradation_report_schmidt_qwen2_5_7b.json
.venv/bin/python scripts/analyze_degradation.py --model qwen3:8b --decision-mode binary --nonstress-variant schmidt --temperature exclude --output results/output/WESAD/PHASE2/degradation_report_schmidt_qwen3_8b.json
.venv/bin/python scripts/analyze_degradation.py --model qwen2.5:14b --decision-mode binary --nonstress-variant schmidt --temperature exclude --output results/output/WESAD/PHASE2/degradation_report_schmidt_qwen2_5_14b.json
.venv/bin/python scripts/analyze_degradation.py --model qwen3:14b --decision-mode binary --nonstress-variant schmidt --temperature exclude --output results/output/WESAD/PHASE2/degradation_report_schmidt_qwen3_14b.json

# 3) Comparación pareada de §6 (deltas de acc/acc*/bal/bal* con bootstrap por sujeto)
python scripts/compare_models.py --models qwen2.5:7b,qwen3:14b --mode degradation --decision-mode binary --nonstress-variant schmidt --temperature exclude --output results/output/WESAD/PHASE2/model_comparison_schmidt.json

# 4) Factorial de §6.1 (los tres contrastes; Δ = segundo − primero)
python scripts/compare_models.py --models qwen3:8b,qwen3:14b --mode degradation --decision-mode binary --nonstress-variant schmidt --temperature exclude --output results/output/WESAD/PHASE2/model_comparison_qwen3_size.json
python scripts/compare_models.py --models qwen2.5:7b,qwen2.5:14b --mode degradation --decision-mode binary --nonstress-variant schmidt --temperature exclude --output results/output/WESAD/PHASE2/model_comparison_qwen25_size.json
python scripts/compare_models.py --models qwen3:14b,qwen2.5:14b --mode degradation --decision-mode binary --nonstress-variant schmidt --temperature exclude --output results/output/WESAD/PHASE2/model_comparison_family14b.json
```

La sensibilidad del typo de §6.1.6 **no** es una bandera del comparador: se
calcula sustituyendo `"non-ststress"` por `"non-stress"` en las etiquetas de las
respuestas de `qwen2.5:14b` y reevaluando con `evaluate_binary_records`; el
corpus no se modifica y la cifra se publica solo como sensibilidad.

Documentos relacionados: [`resultados_binario.md`](resultados_binario.md)
(corpus histórico `all` + temperatura, 567 ventanas),
[`resultados_degradacion.md`](resultados_degradacion.md) (4 clases, 7b),
[`experimento_binario_jerarquia.md`](experimento_binario_jerarquia.md)
(preregistro y desviaciones), [`experimentos.md`](experimentos.md) (inventario).
