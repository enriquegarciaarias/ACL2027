# Cribado de un segundo corpus: adecuación de la referencia y paridad LLM-referencia

**Fecha:** 2026-12-12
**Script:** `scripts/analyze_reference_adequacy.py`
**Tests:** `tests/test_reference_adequacy.py`
**Reportes:** `results/output/WESAD/PHASE2/reference_adequacy.json` y
`results/output/UBFC/PHASE2/phase0/reference_adequacy.json`

**Integración en el paper:** §2.3.1 (criterios A1--A3 y B, estimando de la
ecuación de exceso y justificación del margen TOST) y §3.1.1 con la Tabla 3.8
(aplicación a WESAD y UBFC-Phys). El paper queda en 38 páginas, 0
*Overfull*/0 *Underfull* y 0 referencias sin resolver.

**Pregunta:** ¿basta un umbral absoluto sobre la *balanced accuracy* de la
referencia (por ejemplo, ≥ 0,85) para admitir un segundo corpus, o H1 necesita
un criterio distinto?

**Respuesta corta:** el umbral absoluto no es el criterio adecuado. H1 no
necesita un techo alto, sino una referencia **medible** y un LLM **a la par**
con ella en limpio. La auditoría empírica muestra, además, que el IQR por
sujeto (A2) no discrimina entre WESAD y UBFC-Phys y es demasiado ruidoso para
ser una puerta; los criterios que sí discriminan son la redundancia de la
referencia bajo degradación (A3) y la brecha basal (B). Pero B **no** es una
condición de identificabilidad de H1: el estimando de H1 es la diferencia de
caídas y la brecha en limpio se cancela algebraicamente.

---

## 1. Los criterios

### A1 · Separación de la referencia

La referencia supervisada (regresión logística LOSO, mismas features y misma
estandarización que ve el LLM) debe superar el azar con un margen sustantivo.
El punto de partida es 0,60 de *balanced accuracy*; con 12 sujetos, la decisión
debe tomarse sobre el **límite inferior** del IC *bootstrap* por sujeto, no
sobre la estimación puntual.

### A2 · Estabilidad por sujeto

Se reportan mediana, IQR, mínimo y el IC *bootstrap* de cada estadístico, además
de la influencia *leave-one-subject-out* sobre la media. Un corte duro del IQR
(por ejemplo ≤ 0,15) **no** es una regla de decisión fiable con 12 sujetos: el
IC del IQR es muy ancho y el estadístico depende de dos o tres sujetos. A2 debe
quedar como diagnóstico descriptivo; si se usa como puerta, ha de ser sobre el
límite superior de un modelo jerárquico o sobre una medida de estabilidad, no
sobre el IQR observado.

### A3 · Redundancia de la referencia bajo degradación

La referencia debe conservar capacidad predictiva en al menos una condición de
degradación que deje información suficiente. El criterio es **por condición**,
no por corpus: un corpus puede tener `C4` con referencia 0,55 y `C5` con 0,70;
H1 se puede testar en `C5`. Si ninguna condición deja la referencia por encima
del suelo, H1 no es testable en ese corpus, pero el corpus sigue siendo útil
para rendimiento limpio y H5.

### B · Paridad LLM-referencia en limpio

En `C0`, la diferencia emparejada por sujeto entre el `bal*` del LLM y el
`bal` de la referencia debe ser menor que un margen de equivalencia. Un punto
dentro de ±0,05 no basta: hay que reportar el IC de la diferencia y una prueba
de equivalencia (TOST). El margen debe justificarse por potencia, no solo por
convención.

---

## 2. Por qué B no identifica H1

La tabla de H1 no compara niveles en `C4`, compara **caídas respecto a C0**.
Con `A_c` y `B_c` como las *balanced accuracy* del LLM y de la referencia en la
condición `c`:

- caída del modelo: `A(C0) − A(C4)`
- caída de la referencia: `B(C0) − B(C4)`
- exceso: caída del modelo − caída de la referencia

\[
E_\Delta = [A_0-A_4]-[B_0-B_4] = (A_0-B_0)-(A_4-B_4)
\]

La brecha basal `g0 = A0−B0` entra **restada** de la brecha degradada
`g4 = A4−B4`: el estimando es el **cambio** de la brecha, no su nivel. Por eso
B no es una condición de identificabilidad. Dos corpus con `g0` muy distinto
pueden producir el mismo `E_Δ`; una brecha basal grande que se conserva produce
exceso, y la misma brecha que se cierra no lo produce. Si H1 se define como
`E_Δ > 0,05` —que es lo que dice el enunciado y lo que hace la tabla—, B **no**
es una puerta; mide si el LLM parte a la altura del techo, que afecta al **nivel**
en `C4` y a si hay margen para caer, pero no a la diferencia de caídas.

Consecuencia práctica: B es una salvaguarda de **interpretabilidad y potencia**.
Puede usarse como moderador o como puerta pre-registrada para el nivel, pero si
se usa como puerta para `E_Δ` hay que declarar el estimado como condicional y
reportar también el análisis incondicional.

---

## 3. Auditoría empírica

### 3.1. WESAD: referencia por condición

Doce sujetos, variante `schmidt` (estrés frente a `baseline` + `amusement`),
424 ventanas. La media por sujeto coincide con la *balanced* LOSO agrupada.

| Condición | Ref. bal. | Media IC 95 % | Mediana | IQR | IC 95 % del IQR | Mínimo |
|---|---:|---:|---:|---:|---:|---:|
| `C0_clean` | 0,8937 | [0,816; 0,960] | 0,960 | 0,137 | [0,015; 0,345] | 0,630 |
| `C1_partial_resp` | 0,8975 | [0,822; 0,962] | 0,955 | 0,174 | [0,030; 0,316] | 0,636 |
| `C2_partial_eda` | 0,9143 | [0,824; 0,983] | 0,980 | 0,066 | [0,020; 0,364] | 0,580 |
| `C4_total_eda` | 0,8860 | [0,791; 0,969] | 0,970 | 0,147 | [0,021; 0,409] | 0,570 |
| `C5_total_both` | 0,8870 | [0,796; 0,963] | 0,960 | 0,168 | [0,040; 0,388] | 0,540 |

Lectura: A1 pasa con holgura (límite inferior 0,816 > 0,60) y A3 pasa
cuantitativamente (`C4` 0,886 y `C5` 0,887). A2 pasa en `C0` por el punto
(0,137 ≤ 0,15), pero **no** queda establecido: el IC del IQR llega a 0,345 y en
`C1` y `C5` el punto ya supera 0,15. El IQR no es una buena puerta.

### 3.2. WESAD: paridad en `C0`

`bal*` medio por sujeto (abstención como error) y diferencia emparejada con la
referencia. El `bal*` agrupado publicado puede diferir en menos de 0,003.

| Brazo | `bal*` | Diferencia | IC 90 % | TOST p (0,05) | ¿Equivalente? |
|---|---:|---:|---:|---:|:---:|
| 7b numérico | 0,9094 | +0,0157 | [−0,022; 0,060] | 0,109 | No |
| 14b numérico | 0,8905 | −0,0032 | [−0,038; 0,037] | 0,040 | Sí |
| 7b textual | 0,8721 | −0,0216 | [−0,072; 0,031] | 0,204 | No |
| 14b textual | 0,8791 | −0,0146 | [−0,059; 0,032] | 0,125 | No |
| `gemma2:27b` numérico (tercera familia) | 0,9039 | +0,0102 | [−0,030; 0,056] | 0,092 | No (sí con 0,10) |

Las cuatro estimaciones puntuales primarias están dentro de ±0,05, pero **tres
de los cuatro brazos fallan la equivalencia al 0,05** porque la desviación de
las diferencias emparejadas es 0,08–0,11. Con un margen de 0,10 los cuatro
pasan. La tercera familia `gemma2:27b` repite el patrón del 7b (`p=0,092` a
δ=0,05; `p=0,004` a δ=0,10): paridad puntual cumplida, pero sin equivalencia
estricta a ±0,05. Su grid completo (numérico y textual, `C0`–`C5`, 2026-12-20)
mantiene la paridad de `C0` y añade la rama textual con exceso +0,333/+0,350 en
`C4`/`C5`; las celdas `C1`/`C2` son descriptivas. Es decir: el margen de 0,05
no es realista con 12 sujetos; no es que WESAD no esté a la par, es que el IC es
demasiado ancho para demostrarlo con ese margen.

### 3.3. UBFC-Phys: referencia y redundancia

Doce sujetos, 108 ventanas. La vista primaria es EDA-only; la sensibilidad
añade BVP.

| Vista | Condición | Ref. bal. | Mediana | IQR | IC 95 % del IQR | Mínimo | Estado |
|---|---|---:|---:|---:|---:|---:|---|
| primaria | `C0_clean` | 0,9375 | 0,917 | 0,083 | [0,000; 0,167] | 0,833 | evaluable |
| primaria | `C1_absent_eda` | — | — | — | — | — | sin features |
| primaria | `C2_degenerate_eda` | 0,500 | 0,500 | 0,000 | [0,000; 0,000] | 0,500 | constante |
| sensibilidad | `C0_clean` | 0,9444 | 1,000 | 0,104 | [0,000; 0,167] | 0,833 | evaluable |
| sensibilidad | `C1` (BVP-only) | 0,5417 | 0,500 | 0,042 | [0,000; 0,208] | 0,333 | colapso |
| sensibilidad | `C2_degenerate_eda` | 0,500 | 0,500 | 0,000 | [0,000; 0,000] | 0,500 | constante |
| sensibilidad | `C4_absent_core` | — | — | — | — | — | sin features |

Lectura: A1 pasa (0,938) y **A2 también pasa por el punto** (IQR 0,083), al
contrario de la conjetura inicial. Lo que falla es A3: en la vista primaria,
`C1` no tiene features y la referencia no es evaluable; en la sensibilidad, el
BVP-only cae a 0,542, es decir, el BVP no rescata la EDA. UBFC no tiene la
redundancia que H1 necesita para leer un exceso de pérdida.

La paridad B también falla de forma clara: el LLM se queda en 0,625 frente a
0,938 de referencia, una brecha de 0,313. No hay registros por sujeto del LLM
en local para recalcular el IC; se cita el agregado publicado en
`docs/piloto_ubfc.md` y la tabla `tab:h1-ubfc` del paper.

### 3.4. Qué discrimina y qué no

| Criterio | WESAD | UBFC-Phys | ¿Discrimina? |
|---|---|---|---|
| A1 (ref. ≥ 0,60) | 0,894 | 0,938 | No: ambos pasan |
| A2 (IQR ≤ 0,15) | 0,137 (IC hasta 0,345) | 0,083 (IC hasta 0,167) | No: ambos pasan por el punto, ninguno lo establece |
| A3 (redundancia) | `C4`/`C5` ≈ 0,886/0,887 | `C1` no evaluable; BVP-only 0,542 | **Sí** |
| B (paridad) | brecha ≤ 0,023 | brecha 0,313 | **Sí** |

El cribado efectivo es **A1 + A3 + B**; A2 queda como diagnóstico. El umbral
0,85 habría admitido UBFC (0,938) y habría descartado un corpus válido con
referencia 0,72; A3 y B son los que evitan el falso positivo.

---

## 4. Procedimiento revisado

1. **Paso 0 — constructo, calidad y fuga.** Etiqueta defendible (protocolo o
   autoinforme con corte explícito), QC de señal, fiabilidad de la etiqueta y
   ausencia de solape entre ventanas. Es previo a A y B.
2. **Paso 1 — referencia por condición.** A1 con el límite inferior del IC;
   A2 descriptivo (mediana, IQR, mínimo, IC, influencia *leave-one-subject-out*);
   A3 como perfil de la referencia en cada degradación. Sin puerta global de
   corpus: se testa H1 donde la referencia siga por encima del suelo.
3. **Paso 2 — LLM en `C0` con prompt congelado.** Reportar la brecha basal con
   IC emparejado y TOST. Usar B como moderador; si se usa como puerta, declarar
   el estimado condicional y reportar el incondicional.
4. **Paso 3 — H1 como diferencia de caídas.** `E_Δ` con IC por sujeto y margen
   0,05; el nivel en `C4` (`E_nivel`) se reporta como secundario.
5. **Paso 4 — H5 por separado.** No necesita la referencia ni B: basta con
   salida estructurada y suficientes afirmaciones con firma.
6. **Paso 5 — tabla de cribado completa.** Todos los candidatos, con el valor
   de cada criterio y el motivo de exclusión; los corpus que fallan A o B se
   reportan como resultados negativos de validez externa, no como tests de H1.

---

## 5. Reproducción

```bash
.venv/bin/python scripts/analyze_reference_adequacy.py --dataset both --n-boot 5000
```

Para la vista de sensibilidad de UBFC (EDA+BVP y BVP-only), añadir
`--dataset ubfc --view sensitivity`.

El script no llama al LLM: recalcula la referencia desde las features de WESAD
y desde las filas de la fase 0 de UBFC, y lee las respuestas del corpus para B.
Los tests sintéticos cubren el resumen por sujeto, la diferencia emparejada y
el `bal*` con abstención como error:

```bash
.venv/bin/python -m pytest tests/test_reference_adequacy.py -q
```

---

## 6. Límites

- La auditoría es **post hoc** para WESAD y UBFC-Phys; para StressID y CLAS
  sería ex ante. El texto debe declararlo.
- La referencia es una logística LOSO: es un **límite inferior** del
  rendimiento alcanzable con esas features, no el techo de Bayes.
- El IQR por sujeto con 12 sujetos tiene un IC muy ancho; por eso A2 no se usa
  como puerta.
- B se calcula con los brazos de WESAD; en UBFC-Phys no hay respuestas por
  sujeto en local y se cita el agregado publicado.
- El margen de equivalencia de B debe fijarse antes de medir en corpus nuevos;
  con 12 sujetos, 0,05 es demasiado estricto y 0,10 es más realista.
