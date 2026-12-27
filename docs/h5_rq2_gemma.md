# RQ2 · Extensión de la coherencia a una segunda familia (`gemma2:27b`)

**Fecha de fijación:** 2026-12-17 (antes de generar la rama textual); grid completo `C0`–`C5` el 2026-12-20.  
**Estado:** **ejecutado y analizado** (2026-12-17; grid completo 2026-12-20); el efecto de condición se
describe primero por brazo (descriptivo) y, como contraste adicional
preregistrado, la extensión queda **sin interacción detectable** en los dos
contrastes principales: no se detecta interacción en `gemma2:27b` con n = 12.
No cambia el veredicto primario de RQ2.  
**Complementa a:** [`h5_relevancia.md`](h5_relevancia.md) (preregistro de H5),
[`h5_robustez.md`](h5_robustez.md) (familia confirmatoria e interacción formal) y
[`modelos.md`](modelos.md) §7.5 (tercera familia para RQ1).  
**Script:** `scripts/analyze_h5_robustness.py --extension gemma2:27b`.  
**Salida:** `results/output/WESAD/PHASE2/h5_robustness_gemma2_27b.json`.  
**Informe textual:** `results/output/WESAD/PHASE2/degradation_report_gemma2_27b_text.json`.  
**Respuestas textuales:** `results/output/WESAD/PHASE2/degradation_text_binary_schmidt_notemp/gemma2_27b/`.

---

## 1. Pregunta

La familia confirmatoria primaria de RQ2 son los **dos contrastes modelo ×
condición en coherencia** (`14b−7b` por sujeto en `C0→C5`, uno por
representación) de `qwen2.5:7b` y `qwen3:14b` (`docs/h5_robustez.md` §3.2;
`docs/h5_relevancia.md` §6.1). La interacción representación × condición de
Qwen es descriptiva. Después de incorporar `gemma2:27b` como tercera familia
para RQ1, la pregunta de esta extensión es:

> ¿La interacción representación × condición de RQ2 —cambio textual menos
> cambio numérico desde `C0_clean` a `C5_total_both`— aparece también en una
> segunda familia (`gemma2:27b`), o es una propiedad de la familia Qwen?

La extensión **no sustituye** la familia primaria de RQ2 ni cambia su veredicto.
Se reporta por separado, con el mismo estatus de extensión post-primaria que la
de RQ1.

---

## 2. Alcance y no interferencia

- **Familia primaria de RQ2:** dos contrastes modelo × condición en coherencia
  (Qwen `14b−7b` por representación). La interacción representación × condición
  de Qwen (dos modelos × dos métricas: coherencia y afirmaciones verdaderas
  contrarias a la decisión) es descriptiva. La extensión no se mezcla con la
  familia primaria en un mismo Holm ni cambia su veredicto.
- **Extensión:** `gemma2:27b` (Gemma 2, 27B, Q4_0) en representación numérica y
  textual. El preregistro fijó `C0_clean`, `C4_total_eda` y `C5_total_both`; el
  2026-12-20 se completaron `C1_partial_resp` y `C2_partial_eda` en ambas
  representaciones como extensión descriptiva (el contraste de interacción de la
  extensión sigue siendo `C0→C5`).
- **Sin cambios** en el prompt, la firma de 12 features primarias, la variante
  binaria `schmidt`, la exclusión de temperatura o `config.json`.
- La rama numérica de `gemma2:27b` ya existe en
  `results/output/WESAD/PHASE2/degradation_binary_schmidt_notemp/gemma2_27b/`
  (generada el 2026-12-16 para RQ1, con Ollama 0.40.6, digest
  `53261bc9…c58abfe`, 567 respuestas por condición, 424 tras filtrar `schmidt`).
  Se reutiliza tal cual.
- La rama textual se escribe en el directorio de texto del mismo diseño:
  `degradation_text_binary_schmidt_notemp/gemma2_27b/`.

---

## 3. Declaración de desenmascaramiento parcial

La rama **numérica** de `gemma2:27b` ya fue observada antes de fijar esta
extensión: P0 pasa 11/12 (falla `resp_rate_bpm`), la coherencia agregada va de
0,782 (`C0`) a 0,741 (`C4`) y 0,820 (`C5`), con caída en el lado estrés
(0,943 → 0,639 → 0,570) y subida en no-estrés (0,646 → 0,761 → 0,853), y P2 en
`C4` estrés queda en 0,361 (< 0,40). La rama **textual** se generó después y el
grid se completó en `C1`/`C2` el 2026-12-20 (§8.6).

Por tanto, esta extensión **no es un test ciego**: la mitad numérica de la
interacción ya se conoce. Se declara como extensión post-primaria y se fijan
ahora las reglas del contraste antes de ver ninguna respuesta textual. No se
reinterpretarán como confirmatorios los patrones descriptivos ya vistos.

---

## 4. Diseño y corpus

- **Modelo y motor:** `gemma2:27b`, Ollama 0.40.6, digest
  `53261bc9…c58abfe` (Gemma 2 27.2B Q4_0), el mismo de la rama numérica.
- **Sujetos y ventanas:** los 12 sujetos de evaluación del diseño primario
  (S5–S11, S13–S17); 567 ventanas por condición antes del filtro y 424 tras
  aplicar la variante `schmidt` (127 `stress`, 297 `non-stress`), las mismas que
  la rama numérica y que el corpus primario de RQ1/RQ2.
- **Condiciones (texto):** `C0_clean`, `C4_total_eda` y `C5_total_both` en la
  primera extensión (3 × 567 = **1.701** llamadas nuevas); `C1_partial_resp` y
  `C2_partial_eda` completadas el 2026-12-20 (2 × 567 = **1.134** llamadas
  nuevas por representación, 2.268 en numérico + textual).
- **Configuración congelada:** idéntica a la rama numérica de `gemma2:27b`:
  prompt base, few-shot S2–S4, `decision_mode=binary`,
  `nonstress_variant=schmidt`, temperatura de evidencia `exclude`, muestreo
  `temperature=0.3`, `seed=42`, `top_p=0.9`, `max_tokens=800`, `think=false`,
  `num_ctx=8192`, `max_retries=3`, `keep_alive=30m`, una repetición. Si el
  `run_provenance.json` de la rama textual difiere en motor, digest o
  configuración respecto de la numérica, el contraste no se analiza y se
  reporta la incidencia.

### Ejecución (servidor; una línea por comando)

```bash
~/data/launch_lsi.sh --proc run_ACL.sh --time 12:00:00 -- --proc GENERATE --experiment degradation --subject WESAD --model gemma2:27b --representation text --decision-mode binary --nonstress-variant schmidt --temperature exclude --conditions C0_clean,C4_total_eda,C5_total_both
~/data/launch_lsi.sh --proc run_ACL.sh --time 00:30:00 -- --proc EVALUATE --experiment degradation --subject WESAD --model gemma2:27b --representation text --decision-mode binary --nonstress-variant schmidt --temperature exclude --conditions C0_clean,C4_total_eda,C5_total_both --output results/output/WESAD/PHASE2/degradation_report_gemma2_27b_text.json
```

El análisis de RQ2 se ejecuta en nodo de cálculo (no en el login) sobre el
informe JSON:

```bash
srun --partition=A5000 --cpus-per-task=4 --mem=8G --time=00:30:00 .venv/bin/python scripts/analyze_h5_robustness.py --extension gemma2:27b --output results/output/WESAD/PHASE2/h5_robustness_gemma2_27b.json
```

---

## 5. Análisis fijado antes de generar la rama textual

Se reutiliza exactamente el instrumento de [`h5_robustez.md`](h5_robustez.md)
§2: filas claim × decisión con la firma primaria de 12 features, recuperación
tolerante y filtro `schmidt`, mínimo de 30 claims/decisiones por sujeto y
condición (`MIN_CLAIMS_FOR_RATE`), bootstrap por sujeto, Wilcoxon, permutación
de signos y LOSO. El script produce, para `gemma2:27b`:

1. **Interacciones de la extensión (contraste principal):**
   `Δ_int = (textual_C5 − textual_C0) − (numérico_C5 − numérico_C0)` por sujeto,
   para `coherence_rate` y `against_supported_share`, en el subconjunto `full`.
   Es la misma definición de la interacción representación × condición
   descriptiva de RQ2; la familia confirmatoria primaria no es esta interacción,
   sino los dos contrastes modelo × condición en coherencia.
   Estadísticos: media, IC 95 % bootstrap por sujeto (10.000 remuestreos),
   Wilcoxon bilateral, permutación de signos bilateral (20.000) y rango LOSO;
   se reporta `n_subjects` y `n_excluded`.
2. **Subconjunto `stress_vs_baseline`:** control de constructo (excluye
   `amusement`), se reporta con el mismo contraste pero no forma parte del
   criterio de lectura principal.
3. **Desglose por condición y por lado** (`C0`, `C4`, `C5`; `stress` y
   `non-stress`, `baseline` y `amusement`) como descriptivo, incluido `C4`.
4. **Gates existentes del preregistro**, reportados sin convertirlos en pruebas
   nuevas: P0 (mediana de `z` en `C0` ≥ 10/12), P1 (`coherence_rate(stress)` en
   `C0` ≥ 0,80) y P2 (`against_supported_share(stress)` en `C4` ≥ 0,40). Si P0
   falla se publica como predicción fallida.
5. **Nulo de firma** por permutación de la tabla de signos, como en el blindaje
   primario, para documentar si el resultado depende de la asignación concreta
   de signos.

No se añaden contrastes, condiciones, conjuntos de firma ni métricas
alternativas después de ver la rama textual. El informe guarda también la
procedencia y los metadatos del corpus.

---

## 6. Reglas de lectura (fijadas antes de medir)

La extensión se refiere a **dos** contrastes principales (coherencia y
contrarias en `full`). El control de multiplicidad dentro de la extensión es
Holm sobre esos dos contrastes; el `p` principal es el de permutación de signos
bilateral y se acompaña del de Wilcoxon. Los contrastes primarios de Qwen no se
recalculan ni se ajustan con estos dos.

- **Señal de dependencia de representación en la segunda familia:** al menos
  uno de los dos contrastes principales tiene IC 95 % bootstrap que excluye 0 y
  `p_Holm < 0,05` (con Holm de dos contrastes). No se exige un signo prefijado:
  RQ2 predice heterogeneidad dependiente del modelo y de la representación, no
  una dirección universal.
- **Indicio sin confirmación:** el IC 95 % excluye 0 pero no supera Holm, o el
  signo solo aparece en `stress_vs_baseline`. Se reporta como descriptivo y no
  se usa para afirmar extensión de RQ2.
- **Sin interacción detectable en la extensión:** los dos contrastes principales
  tienen IC 95 % que incluye 0. Se reporta como «no se detecta interacción en
  `gemma2:27b` con n = 12», **no** como equivalencia: no hay potencia para
  declararla.
- **No cambia el veredicto primario de RQ2** en ninguno de los tres casos. Un
  resultado positivo extiende la robustez de familia; uno sin interacción
  detectable acota la generalidad y se declara como límite.
- **Gates y C4:** P0/P1/P2 y las celdas por condición no deciden la extensión;
  se reportan para coherencia con el preregistro de H5 y se marcan como
  descriptivos.

---

## 7. Qué no se hará

- No se modifica el preregistro de [`h5_relevancia.md`](h5_relevancia.md) ni la
  familia confirmatoria de RQ2.
- No se generan ni evalúan condiciones fuera de `C0`–`C5`; las celdas
  `C1`/`C2` añadidas después (2026-12-20) se reportan como extensión
  descriptiva del grid y no como contrastes confirmatorios nuevos.
- No se cambia el prompt, la firma, la variante `schmidt`, la exclusión de
  temperatura ni `config.json`.
- No se reanaliza la rama numérica como si fuera un test nuevo ni se presenta
  esta extensión como confirmatoria.
- No se afirmará equivalencia entre familias con 12 sujetos.

---

## 8. Resultado (2026-12-17)

La rama textual se generó inicialmente en `C0`/`C4`/`C5` y se completó en
`C1`/`C2` el 2026-12-20 en
`results/output/WESAD/PHASE2/degradation_text_binary_schmidt_notemp/gemma2_27b/`
con la configuración congelada (Ollama 0.40.6, digest
`53261bc9…c58abfe`, 1.701 + 1.134 llamadas nuevas, 424 ventanas por condición
y 12 sujetos). El informe es
`results/output/WESAD/PHASE2/degradation_report_gemma2_27b_text.json`; el
análisis de la extensión es
`results/output/WESAD/PHASE2/h5_robustness_gemma2_27b.json`. El informe
numérico con el grid completo es
`results/output/WESAD/PHASE2/degradation_report_gemma2_27b.json`.

El efecto de condición en sí sigue siendo objeto de interés y se lee primero por
brazo, junto con su comparación descriptiva con la familia Qwen; el contraste de
interacción preregistrado se reporta después como dato adicional.

### 8.1 Efecto de condición por brazo y comparación de familias (descriptivo)

| Condición | Numérico coh. | Numérico contrarias | Textual coh. | Textual contrarias |
|---|---:|---:|---:|---:|
| `C0_clean` | 0,782 | 0,174 | 0,751 | 0,206 |
| `C1_partial_resp` | 0,864 | 0,104 | 0,798 | 0,157 |
| `C2_partial_eda` | 0,655 | 0,320 | 0,711 | 0,270 |
| `C4_total_eda` | 0,741 | 0,250 | 0,727 | 0,246 |
| `C5_total_both` | 0,820 | 0,177 | 0,763 | 0,218 |

El cambio medio por sujeto `C0→C5` de cada brazo se recalcula con el mismo
bootstrap que usa el análisis principal (10.000 réplicas, semilla 12345) sobre
los deltas por sujeto ya guardados en `h5_robustness.json` y
`h5_robustness_gemma2_27b.json`; no añade un contraste confirmatorio nuevo:

| Modelo | Brazo | Δ coherencia [IC 95 %] | Δ contrarias [IC 95 %] |
|---|---|---:|---:|
| `qwen2.5:7b` | numérico | +0,001 [−0,062; +0,064] | +0,042 [−0,043; +0,121] |
| `qwen2.5:7b` | textual | −0,293 [−0,366; −0,229] | +0,439 [+0,395; +0,489] |
| `qwen3:14b` | numérico | +0,131 [+0,064; +0,202] | −0,118 [−0,187; −0,053] |
| `qwen3:14b` | textual | +0,148 [+0,094; +0,201] | −0,170 [−0,228; −0,114] |
| `gemma2:27b` | numérico | +0,046 [−0,012; +0,104] | −0,001 [−0,042; +0,041] |
| `gemma2:27b` | textual | +0,031 [−0,007; +0,072] | −0,007 [−0,043; +0,028] |

`n = 12` salvo coherencia del 14b (`n = 11`) y contrarias del 14b (`n = 10`).
En Gemma 2 el efecto de condición es pequeño y no monotónico —baja algo en
`C4` y se recupera en `C5`—, y ambas representaciones se mueven en la misma
dirección. La comparación con Qwen lo sitúa lejos del colapso textual del 7b
(−0,293 de coherencia, +0,439 de contrarias) y más cerca del desplazamiento
moderado del 14b (+0,131/+0,148 de coherencia, −0,118/−0,170 de contrarias).
Esta comparación es descriptiva y no cambia la familia confirmatoria Qwen.

### 8.2 Contraste adicional de interacción

Contraste `(textual_C5 − textual_C0) − (numérico_C5 − numérico_C0)` por sujeto
en el subconjunto `full`:

| Métrica | n (excl.) | Δ_int medio | IC 95 % bootstrap | p permutación | p Wilcoxon | Rango LOSO | p Holm |
|---|---:|---:|---|---:|---:|---|---:|
| Coherencia | 12 (0) | −0,015 | [−0,086; +0,048] | 0,707 | 0,910 | [−0,029; +0,010] | 1,000 |
| Contrarias verdaderas | 12 (0) | −0,006 | [−0,056; +0,051] | 0,827 | 0,519 | [−0,025; +0,006] | 1,000 |

Los dos intervalos de confianza incluyen cero y ninguno de los dos contrastes
se acerca al umbral de Holm. La regla de lectura preregistrada se cumple en su
caso **sin interacción detectable**: «no se detecta interacción en `gemma2:27b`
con n = 12», no equivalencia. Ambas representaciones absorben la degradación de
forma parecida; no hay evidencia de interacción, pero tampoco prueba de
equivalencia.

### 8.3 Control `stress_vs_baseline`

El control que excluye `amusement` tampoco detecta interacción: coherencia
−0,027 [−0,109; +0,045] (`p` de permutación 0,537) y contrarias verdaderas
+0,007 [−0,053; +0,073] (`p` 0,851); ambos IC incluyen cero. Es descriptivo y
no forma parte del criterio de lectura principal.

### 8.4 Lado estrés y gates descriptivos

- **P0:** pasa 11/12 en las dos representaciones; falla `resp_rate_bpm` en
  ambas (`z_stress` ≈ −0,16).
- **P1:** pasa en ambas; coherencia en `C0` lado estrés 0,943 (numérico) y
  0,933 (textual), por encima de 0,80.
- **P2:** falla en ambas; contrarias verdaderas en `C4` lado estrés 0,361
  (numérico) y 0,232 (textual), por debajo de 0,40.
- En el lado estrés (`C0`/`C1`/`C2`/`C4`/`C5`), la rama textual mantiene la
  coherencia 0,933/0,943/0,905/0,768/0,871 y las contrarias
  0,062/0,051/0,089/0,232/0,129, mientras la numérica tiene coherencia
  0,943/0,952/0,920/0,639/0,570 y contrarias
  0,057/0,049/0,080/0,361/0,430. Es un patrón descriptivo, no una interacción
  formal: la extensión no detecta interacción en el contraste principal.

### 8.5 Lectura

La extensión **no detecta interacción**: no extiende la interacción
representación × condición de RQ2 a una segunda familia, pero tampoco la
contradice ni permite declarar equivalencia con n = 12. Acota la generalidad de
familia de RQ2 y deja el veredicto primario —los dos contrastes modelo ×
condición en coherencia de Qwen— sin cambios. P0/P1/P2 y las celdas por
condición se reportan como descriptivos y no deciden la extensión.

### 8.6 Grid completo C0–C5 (2026-12-20)

Se completaron `C1_partial_resp` y `C2_partial_eda` en numérico y textual
(1.134 llamadas nuevas por representación; 2.268 en total), con la misma
configuración congelada. La veracidad de Gemma 2 en el grid completo es
0,963/0,961/0,949/0,989/0,997 en numérico y
0,918/0,923/0,895/0,945/0,942 en textual
(`C0`/`C1`/`C2`/`C4`/`C5`); las no respaldadas son 0 en numérico y 0--1 en
textual (`C4`). Los informes están en
`results/output/WESAD/PHASE2/degradation_report_gemma2_27b.json` y
`..._text.json`.

En RQ1, el exceso de `bal*` de Gemma 2 en `C4`/`C5` es +0,220/+0,258 en
numérico y +0,333/+0,350 en textual (cobertura 0,861/0,880 y 0,715/0,736);
en `C1`/`C2` es +0,004/+0,036 en numérico y +0,016/+0,079 en textual. El
patrón por clase es abandono de la clase positiva: +0,490/+0,607 de estrés y
−0,050/−0,090 de no-estrés en numérico, y +0,692/+0,730 y −0,027/−0,030 en
textual. La interacción preregistrada de RQ2 (`C0→C5`) no cambia con las
celdas nuevas; el grid completo se reporta como extensión descriptiva y no
amplía la familia confirmatoria.
