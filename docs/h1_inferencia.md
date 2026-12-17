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
- **H5:** la familia confirmatoria son las **cuatro interacciones
  representación × condición** de la Tabla 3.13 (2 modelos × 2 métricas:
  coherencia y contrarias). Las celdas por condición (40 + 40) y las 64 celdas
  de sensibilidad son **descriptivas**; no se corrigen como 144 pruebas
  independientes.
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
- **Holm** sobre los cuatro p-valores de la familia de H1 y sobre las cuatro
  interacciones de H5.
- **MDE:** `(t_{1-α/2, n-1} + t_{potencia, n-1}) · sd / sqrt(n)` con la sd de las
  diferencias pareadas, `α = 0,05` bilateral y potencia 0,80. Es una referencia
  de diseño, no una potencia *post hoc*.
- **H5:** el contraste de interacción es la diferencia pareada por sujeto entre
  el cambio textual y el numérico desde `C0` a la condición degradada; se prueba
  con Wilcoxon y permutación, con rango LOSO.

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

## 4. Resultados de H5 (familia de interacciones)

| Modelo | Métrica | Interacción | p | p Holm |
|---|---|---:|---:|---:|
| 7b | contrarias | +0,396 | 0,00049 | 0,00195 |
| 7b | coherencia | −0,294 | 0,00049 | 0,00195 |
| 14b | contrarias | −0,052 | 0,00195 | 0,00391 |
| 14b | coherencia | +0,016 | 0,831 | 0,831 |

Los tres contrastes significativos sobreviven a Holm (`p_Holm ≤ 0,004`); la
coherencia del 14b sigue sin distinguirse del numérico. Esa heterogeneidad —no
la significación de las cuatro celdas— es la predicción de H5.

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
