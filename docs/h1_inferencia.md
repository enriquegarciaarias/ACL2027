# Inferencia confirmatoria de H1: familia, LOSO, Holm y MDE

Documento de apoyo de la respuesta a la observación externa sobre `n = 12`,
bootstrap, LOSO, potencia y multiplicidad. No cambia H1, H5, las cifras
publicadas, el prompt ni la firma. Fija una **familia confirmatoria explícita** y
añade los diagnósticos que faltaban: influencia LOSO, prueba de permutación
pareada, ajuste de Holm y mínimo efecto detectable (MDE).

## 1. Qué se corrige y qué no

- **H1:** la familia confirmatoria son los **cuatro excesos de `bal*`** de la
  Tabla 3.2: 7b y 14b en `C4_total_eda` y `C5_total_both`. El F1 macro, los
  recalls por clase, el control de familia (`llama3.1:8b`) y los corpus externos
  (DREAMT, UBFC-Phys, PhysioNet) quedan **fuera**: son robustez, descomposición o
  validación, no pruebas confirmatorias de H1. Si se incluyeran en una familia
  de ocho, el ajuste sería más conservador, pero no son el estimando de H1.
- **H5/RQ2:** la familia confirmatoria son los **dos contrastes modelo ×
  condición en coherencia** (`14b−7b` por sujeto en `C0→C5`, uno por
  representación: numérica y textual), con Holm sobre dos. Las interacciones
  representación × condición (2 modelos × 2 métricas: coherencia y contrarias),
  las celdas por condición (40 + 40) y las 64 celdas de sensibilidad son
  **descriptivas**; no se corrigen como 144 pruebas independientes.
- **H5′ y la auditoría AUROC** son análisis post-data y quedan **fuera del
  veredicto**. H5′ se movió fuera del bloque de conclusión en el paper.
- Los intervalos de bootstrap por sujeto son **within-sample**: describen la
  incertidumbre sobre la media de esta cohorte, no son intervalos de predicción
  para sujetos nuevos y no se usan como prueba de significación.

## 2. Método

- Unidad de inferencia: el sujeto.
- **LOSO:** se recalcula la media del exceso retirando cada sujeto; se reporta el
  rango y el cambio máximo respecto de la media completa.
- **p-valor de H1:** permutación de signos pareada, exacta con `n = 12`
  (`2^12 = 4.096` combinaciones). Estadístico: media del exceso por sujeto.
- **Holm** sobre los cuatro p-valores de la familia de H1 y sobre los dos
  contrastes modelo × condición de RQ2.
- **MDE:** `(t_{1-α/2, n-1} + t_{potencia, n-1}) · sd / sqrt(n)` con la sd de las
  diferencias pareadas, `α = 0,05` bilateral y potencia 0,80. Es una referencia
  de diseño, no una potencia *post hoc*.
- **RQ2:** el contraste confirmatorio es la diferencia pareada por sujeto entre
  el cambio `C0→C5` de coherencia del 14b y el del 7b dentro de cada
  representación; se prueba con Wilcoxon y permutación, con rango LOSO. La
  interacción textual−numérico por modelo (coherencia y contrarias) es
  descriptiva.

## 3. Resultados de H1

| Brazo | Exceso `bal*` | LOSO | máx. cambio | p permutación | p Holm | MDE 80 % |
|---|---:|---:|---:|---:|---:|---:|
| 7b `C4_total_eda` | 0,263 | [0,247; 0,281] | 0,018 | 0,00049 | 0,00195 | 0,106 |
| 7b `C5_total_both` | 0,178 | [0,166; 0,195] | 0,016 | 0,00098 | 0,00195 | 0,084 |
| 14b `C4_total_eda` | 0,373 | [0,360; 0,403] | 0,030 | 0,00049 | 0,00195 | 0,133 |
| 14b `C5_total_both` | 0,385 | [0,373; 0,412] | 0,027 | 0,00049 | 0,00195 | 0,114 |

Lectura:

- El exceso se mantiene **positivo en todos los LOSO** y cambia como máximo
  **0,030** al retirar un sujeto.
- Los cuatro contrastes dan `p ≤ 0,001` y `p_Holm ≤ 0,002`.
- La MDE a 80 % es **0,084–0,133**, por debajo del menor exceso observado
  (0,178). El diseño detecta los efectos reportados; **no** está potenciado para
  un efecto de 0,05.
- Los IC publicados no cambian. La prueba confirmatoria es la permutación
  pareada con Holm, no el IC.

**Extensión `gemma2:27b` (fuera de la familia primaria).** En `C4_total_eda` el
exceso es 0,220, LOSO [0,199; 0,249], `p=0,00195`, MDE 80 % 0,149; en
`C5_total_both`, 0,258, LOSO [0,233; 0,293], `p=0,00146`, MDE 80 % 0,145.
Si se ajusta Holm sobre los seis excesos (cuatro Qwen más dos Gemma 2),
`p_Holm ≤ 0,003`. La paridad en limpio da `d = +0,0102`, IC90 [−0,030; +0,056],
TOST δ=0,05 `p=0,092` (no equivalente) y δ=0,10 `p=0,004` (equivalente).
El grid se completó en `C1`/`C2` y en textual el 2026-12-20; esas celdas y la
rama textual (exceso +0,333/+0,350 en `C4`/`C5`) son extensión descriptiva y
no entran en la familia confirmatoria ni en el Holm de seis.

## 4. Resultados de H5/RQ2

**Familia confirmatoria (dos contrastes modelo × condición en coherencia).**

| Representación | n | Diferencia 14b−7b | IC 95 % | p Wilcoxon | p Holm | LOSO |
|---|---:|---:|---|---:|---:|---|
| numérica | 12 | +0,126 | [+0,067; +0,180] | 0,007 | 0,007 | [+0,112; +0,147] |
| textual | 11 | +0,449 | [+0,370; +0,531] | 0,001 | 0,002 | [+0,419; +0,472] |

La prueba de permutación de signos (20.000) da `p = 0,00355` en numérico y
`p = 0,00105` en textual. Ambos contrastes sobreviven a Holm y superan 0,05 en
magnitud; en textual, S7 queda excluido del 14b por denominador insuficiente
(`n = 11`). RQ2 se apoya.

**Interacciones representación × condición (descriptivas, textual−numérico).**

| Modelo | Métrica | Interacción | IC 95 % | p Wilcoxon | LOSO |
|---|---|---:|---|---:|---|
| 7b | contrarias | +0,396 | [+0,312; +0,486] | <0,001 | [+0,369; +0,418] |
| 7b | coherencia | −0,294 | [−0,353; −0,239] | <0,001 | [−0,306; −0,279] |
| 14b | contrarias | −0,052 | [−0,086; −0,025] | 0,002 | [−0,056; −0,038] |
| 14b | coherencia | +0,016 | [−0,023; +0,061] | 0,83 | [+0,001; +0,025] |

El patrón descriptivo reproduce la heterogeneidad: el 7b cae en coherencia
textual y acumula contrarias, mientras el 14b no se distingue del numérico en
coherencia. El veredicto confirmatorio lo dan los dos contrastes modelo ×
condición en coherencia; las interacciones representación × condición no entran
en Holm.

## 5. Reproducción

Los informes de `analyze_degradation.py` deben incluir el bloque
`class_excess.conditions[cond].per_subject`, añadido el 2026-12-12. Los informes
`*_per_subject.json` se usan solo para LOSO/permutación; los IC publicados se
conservan de los informes canónicos. Los informes se regeneraron con:

```bash
python scripts/analyze_degradation.py --degradation-dir results/output/WESAD/PHASE2/degradation_binary_schmidt_notemp/qwen2_5_7b --model qwen2.5:7b --decision-mode binary --nonstress-variant schmidt --temperature exclude --output results/output/WESAD/PHASE2/degradation_report_schmidt_qwen2_5_7b_per_subject.json
python scripts/analyze_degradation.py --degradation-dir results/output/WESAD/PHASE2/degradation_binary_schmidt_notemp/qwen3_14b --model qwen3:14b --decision-mode binary --nonstress-variant schmidt --temperature exclude --output results/output/WESAD/PHASE2/degradation_report_schmidt_qwen3_14b_per_subject.json
```

Y la inferencia:

```bash
python scripts/analyze_h1_inference.py --report 7b=results/output/WESAD/PHASE2/degradation_report_schmidt_qwen2_5_7b_per_subject.json --report 14b=results/output/WESAD/PHASE2/degradation_report_schmidt_qwen3_14b_per_subject.json --output results/output/WESAD/PHASE2/h1_inference.json
```

El script imprime la tabla y escribe el JSON con los valores por sujeto, LOSO,
p-valores, Holm y MDE. Sus tests están en `tests/test_h1_inference.py`.
