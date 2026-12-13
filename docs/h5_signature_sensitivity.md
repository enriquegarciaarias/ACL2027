# Sensibilidad de la firma de H5: composición, modalidad, P0 y nulo

**Estado:** análisis **post hoc**, ejecutado el **2026-12-12** sobre las
respuestas ya generadas. No hay llamadas nuevas al LLM y no se tocan H1, H5, sus
cifras, el prompt publicado, la firma primaria, las condiciones ni `config.json`.

Este documento cubre las tareas 1–5 de la revisión de la firma y responde a la
**reflexión 6** de [`revision_zai.md`](revision_zai.md): (1) conjuntos `no_eda`
y `ecg_only`; (2) coherencia por modalidad y media macro; (3) P0 en S2–S4 y
*leave-one-subject-out*; (4) sensibilidad al número y la composición; y
(5) nulo de composición.

---

## 1. Por qué hacía falta

La firma primaria tiene 12 características y **8 de ellas son electrodérmicas**.
La sensibilidad `compact` (5) ya neutralizaba parte del peso, pero conserva dos
características de EDA. Por eso no respondía a la pregunta más directa: ¿qué
pasa si se quita **toda** la EDA? La degradación `C4` y `C5` destruye justo esa
modalidad, así que la trayectoria agregada podía confundir “la coherencia cae”
con “la EDA pesa mucho en el denominador”.

La comprobación se separa en dos preguntas:

1. **Composición:** ¿la trayectoria sobrevive al quitar una modalidad entera?
2. **Modalidad:** dentro del conjunto primario, ¿qué hace cada modalidad?

---

## 2. Conjuntos nuevos

| Conjunto | N | Composición | Papel |
|---|---:|---|---|
| `primary` | 12 | 8 EDA + 3 ECG + 1 resp. | Referencia publicada |
| `compact` | 5 | 2 EDA + 2 ECG + 1 resp. | Sensibilidad previa |
| **`no_eda`** | **4** | **3 ECG + 1 resp.** | Quita toda la EDA |
| **`ecg_only`** | **3** | **HR, SDNN, RMSSD** | Mínimo con tasa calculable |
| `no_resp` | 11 | primaria sin `resp_rate_bpm` | Sensibilidad previa |
| `sensitivity` | 13 | primaria + `resp_interval_cv` | Sensibilidad previa |

`no_eda` y `ecg_only` están en `sources/phase3/signatures.py` (`NO_EDA_FEATURES`
y `ECG_ONLY_FEATURES`) y se seleccionan con `--coherence-set`. Son
sensibilidades **post hoc**: no forman parte del preregistro y no sustituyen al
conjunto primario.

---

## 3. Trayectorias por conjunto

Tasa de coherencia en las 424 ventanas por condición. `C4` destruye la EDA;
`C5` destruye EDA y respiración.

| Brazo | Conjunto | C0 | C4 | C5 | Δ(C5−C0) |
|---|---|---:|---:|---:|---:|
| 7b numérico | `primary` | 0,631 | 0,569 | 0,633 | +0,002 |
|  | `compact` | 0,619 | 0,594 | 0,658 | +0,040 |
|  | **`no_eda`** | **0,512** | **0,691** | **0,689** | **+0,177** |
|  | **`ecg_only`** | **0,597** | **0,716** | **0,689** | **+0,092** |
| 7b textual | `primary` | 0,691 | 0,474 | 0,385 | −0,306 |
|  | `compact` | 0,643 | 0,476 | 0,407 | −0,236 |
|  | **`no_eda`** | **0,586** | **0,632** | **0,618** | **+0,032** |
|  | **`ecg_only`** | **0,693** | **0,631** | **0,618** | **−0,075** |
| 14b numérico | `primary` | 0,631 | 0,683 | 0,751 | +0,120 |
|  | `compact` | 0,596 | 0,618 | 0,717 | +0,120 |
|  | **`no_eda`** | **0,454** | **0,334** | **0,389** | **−0,066** |
|  | **`ecg_only`** | **0,517** | **0,328** | **0,389** | **−0,128** |
| 14b textual | `primary` | 0,688 | 0,755 | 0,826 | +0,139 |
|  | `compact` | 0,642 | 0,694 | 0,817 | +0,174 |
|  | **`no_eda`** | **0,535** | **0,529** | **0,572** | **+0,037** |
|  | **`ecg_only`** | **0,624** | **0,613** | **0,572** | **−0,052** |

**Lectura.** La trayectoria primaria no es una propiedad estable de “la firma”:
depende de qué modalidades entren.

- **7b textual:** la caída de −0,306 se atenúa a −0,236 con `compact` y
  **desaparece** con `no_eda` (+0,032). La caída está localizada en la EDA, no en
  el ECG ni en la respiración.
- **14b numérico:** la subida de +0,120 se convierte en **−0,066** al quitar la
  EDA y en **−0,128** con solo ECG. La EDA no solo pesa: cambia el signo.
- **14b textual:** la subida de +0,139 se queda en +0,037 sin EDA y en −0,052
  con solo ECG. La subida también es principalmente electrodérmica.
- **7b numérico:** la tasa primaria es plana (+0,002), pero sin EDA sube
  +0,177. El agregado plano oculta trayectorias opuestas por modalidad.

---

## 4. Coherencia por modalidad y media macro

La tasa primaria pondera cada afirmación. Como la EDA aporta 8 de las 12 firmas,
puede dominar el agregado. La **media macro** da el mismo peso a cada modalidad
con denominador suficiente. Las cifras siguientes son del conjunto `primary`;
`C5` no tiene respiración, así que su macro usa EDA y ECG.

| Brazo | EDA C0→C5 | ECG C0→C5 | Resp. C0→C5 | Macro C0→C5 |
|---|---|---|---|---|
| 7b numérico | 0,832→0,568 (−0,264) | 0,597→0,689 (+0,092) | 0,309→— (C4 0,616) | 0,579→0,628 (+0,049) |
| 7b textual | 0,892→0,036 (−0,856) | 0,693→0,618 (−0,075) | 0,363→— (C4 0,634) | 0,650→0,327 (−0,323) |
| 14b numérico | 0,835→0,998 (+0,163) | 0,517→0,389 (−0,128) | 0,271→— (C4 0,349) | 0,541→0,694 (+0,153) |
| 14b textual | 0,868→0,997 (+0,129) | 0,624→0,572 (−0,052) | 0,286→— (C4 0,314) | 0,593→0,785 (+0,192) |

**Lectura.** El agregado primario mezcla direcciones contrarias:

- En el 7b textual, la EDA se hunde (0,892→0,036) mientras el ECG apenas baja
  (0,693→0,618) y la respiración sube en `C4` (0,363→0,634). La caída agregada
  es, sobre todo, la caída de la EDA.
- En el 14b, la EDA **sube** hasta casi 0,99 y el ECG **baja** (0,517→0,389
  numérico; 0,624→0,572 textual). La subida agregada del 14b también es
  electrodérmica; el ECG va en sentido contrario.
- El 7b numérico es el caso más claro de cancelación: EDA baja 0,264 y ECG sube
  0,092; el agregado queda casi plano.

El número de afirmaciones con firma por modalidad está en los JSON de resultados.
En `C0` va de 785 a 1.153 para EDA, 791 a 932 para ECG y 288 a 396 para
respiración, según brazo. La media macro no sustituye a la tasa primaria: es un
diagnóstico de composición.

---

## 5. P0 en desarrollo y LOSO

P0 comprueba que la mediana de `z` por clase real en `C0` sigue la tabla de
firma. El umbral es 10 de 12. Se calcula sin LLM, con la misma referencia
intra-sujeto que la representación numérica.

| Ámbito | Coincidencias | Umbral | ¿Pasa? |
|---|---:|---:|---|
| S2–S4 (desarrollo, 138 ventanas) | **11/12** | 10 | sí |
| S5–S17 (evaluación, 424 ventanas) | **11/12** | 10 | sí |
| LOSO evaluación (12 pliegues) | **11/11** | 10 | sí en todos |
| LOSO desarrollo (3 pliegues) | **9–11** | 10 | no en todos |

El único fallo es `resp_rate_bpm` en los dos ámbitos: $z=-0{,}26$ en estrés
frente a $+0{,}09$ en no-estrés en desarrollo, y $-0{,}16$ frente a $+0{,}07$ en
evaluación. Es la firma más dependiente de la tarea y no se cambió.

**Matiz de estabilidad.** En evaluación, retirar cualquier sujeto deja P0 en
11/12: es estable. En desarrollo, retirar **S3** lo deja en **9/12** y falla el
umbral; las dos características inestables son
`eda_scr_amplitude_max_us` y `eda_scr_amplitude_mean_us`, cuyas medianas están
cerca de cero. Con solo tres sujetos de desarrollo, el LOSO no es una
confirmación independiente: es un aviso de que la firma de las amplitudes SCR es
frágil en la muestra pequeña. No cambia el P0 publicado (11/12) ni la firma.

P0 sobre los subconjuntos: `ecg_only` coincide **3/3** y `no_eda` **3/4** (falla
respiración), como era de esperar. No se define un umbral P0 para subconjuntos
de tamaño 3 o 4; se reporta el signo.

---

## 6. Nulo de composición

Para saber si una composición observada es típica, se enumeran **todos** los
subconjuntos del primario del mismo tamaño y se calcula su Δ(C5−C0). No es un
contraste confirmatorio: describe dónde cae la composición elegida.

| Brazo | `compact` (5; 792 subconjuntos) | `no_eda` (4; 495) | `ecg_only` (3; 220) |
|---|---:|---:|---:|
| 7b numérico | 65,2 | 88,0 | 75,7 |
| 7b textual | 63,7 | **93,3** | 79,5 |
| 14b numérico | 54,2 | **11,4** | **12,9** |
| 14b textual | 71,0 | 23,7 | **11,0** |

Cada celda es el **percentil** de la Δ(C5−C0) observada dentro de la distribución
de subconjuntos del mismo tamaño. Un percentil alto significa que la
composición observada produce una subida mayor que la mayoría de subconjuntos;
uno bajo, una caída mayor.

**Lectura.**

- En el 7b textual, `no_eda` cae en el **percentil 93,3**: quitar toda la EDA es
  una composición extrema que elimina la caída. La mayoría de subconjuntos de
  cuatro características **sí** caen, porque conservan EDA.
- En el 14b, `no_eda` y `ecg_only` caen en los percentiles **11–24**: quitar la
  EDA produce una trayectoria más negativa que la mayoría de subconjuntos del
  mismo tamaño. La subida primaria depende de conservar EDA.
- `compact` queda cerca de la mediana en los cuatro brazos (54–71): su
  corrección del peso de la EDA no es una composición extrema.
- `no_resp` (11 características; 12 subconjuntos) queda en el percentil 8,3 en
  los cuatro brazos, pero es un conjunto casi completo: el nulo de tamaño 11 no
  aporta información nueva.

Los percentiles no se usan como prueba: con 220–792 subconjuntos y datos
observacionales, un valor extremo describe composición, no causalidad.

---

## 7. Lectura de H5

- **H5 no cambia.** La heterogeneidad entre modelos y representaciones sigue
  siendo el hallazgo: 7b numérico plano, 7b textual con caída fuerte, 14b con
  subida. El veredicto **apoyada** se mantiene.
- **La interpretación se afina.** La caída del 7b textual no es un artefacto de
  que la tabla tenga 12 características, pero **sí está localizada en la EDA**:
  sin EDA desaparece. La subida del 14b también es electrodérmica; el ECG va en
  sentido contrario. El agregado primario no es una media neutral de
  modalidades.
- **La tabla no es el mecanismo.** El nulo de firma de `h5_robustez.md` ya
  mostraba que la asignación exacta de signos no explica el efecto; este análisis
  añade que la **composición de modalidades** sí modula la trayectoria. Las dos
  cosas son compatibles: la firma fija direcciones, pero la mezcla de
  afirmaciones decide qué modalidad pesa.
- **P0 es estable en evaluación y frágil en desarrollo.** El 11/12 se repite en
  S2–S4 y en el LOSO de evaluación; el LOSO de desarrollo baja a 9/12 al retirar
  S3. No se usa el P0 de desarrollo como confirmación independiente.
- **No se reclasifica H5 como confirmatoria.** Sigue siendo un resultado
  observacional con análisis post hoc declarados.

---

## 8. Reproducción

Los tres análisis se ejecutan sin LLM. En el servidor, hacerlo en un nodo de
cálculo (`srun`), no en el nodo de login.

```bash
python scripts/analyze_signature_p0.py
```

Para cada brazo (`qwen2.5:7b`/`qwen3:14b`, `numeric`/`text`):

```bash
python scripts/analyze_coherence_sets.py --model qwen2.5:7b --representation numeric --conditions C0_clean,C1_partial_resp,C2_partial_eda,C4_total_eda,C5_total_both --output results/output/WESAD/PHASE2/signature_sensitivity/coherence_sets_qwen2_5_7b_numeric.json
python scripts/analyze_composition_null.py --model qwen2.5:7b --representation numeric --nonstress-variant schmidt --temperature exclude --output results/output/WESAD/PHASE2/signature_sensitivity/composition_null_qwen2_5_7b_numeric.json
```

Artefactos:

- `results/output/WESAD/PHASE2/signature_p0_report.json`
- `results/output/WESAD/PHASE2/signature_sensitivity/coherence_sets_*.json`
- `results/output/WESAD/PHASE2/signature_sensitivity/composition_null_*.json`

---

## 9. Tests

- `tests/test_signatures.py`: conjuntos `no_eda` y `ecg_only`, subconjuntos y
  signos.
- `tests/test_claims.py`: metadatos de modalidad en los pares y media macro.
- `tests/test_signature_p0.py`: P0, umbral, subconjuntos y LOSO.
- `tests/test_composition_null.py`: tasas, conteos y enumeración de
  subconjuntos.
- Suite completa: **1.029/1.029**.

---

## 10. Alcance

- Análisis **post hoc** sobre respuestas existentes; no hay llamadas nuevas.
- No se modifica el corpus primario, el prompt, la firma primaria, las
  condiciones ni `config.json`.
- El nulo de composición es descriptivo, no una prueba de significación.
- La media macro es un diagnóstico; la tasa primaria sigue siendo la métrica
  publicada.
- El P0 de desarrollo no es evidencia independiente de la evaluación.
