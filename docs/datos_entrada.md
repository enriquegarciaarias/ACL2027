# Datos de entrada — qué debe existir para ejecutar el pipeline

**Actualizado:** 2026-12-27

Todo lo necesario para ejecutar el pipeline vive **dentro del proyecto**. No hay
referencias a otros repositorios (PSRI, SLIP) ni a rutas temporales: los
adaptadores de los experimentos externos leen de `results/input/EXTERNAL/`.

`results/` está **gitignorado** (por tamaño), así que al servidor se lleva el
árbol de trabajo completo, no solo un `git clone`:

```bash
rsync -av --exclude .venv --exclude .git --exclude __pycache__ \
  /ruta/local/ACL2027/ usuario@servidor:/ruta/ACL2027/
```

---

## 1. Inventario

| Dataset | Qué se necesita | Ruta dentro del proyecto | Tamaño | Origen |
|---|---|---|---:|---|
| **WESAD** | `S*/S*.pkl` (una carpeta por sujeto) | `results/input/WESAD/` | ~12,9 GB | dataset original |
| **PhysioNet/CinC 2017** | `training2017/` con `.mat`, `.hea` y `REFERENCE.csv` | `results/input/EXTERNAL/physionet2017/training2017/` | ~230 MB | `training2017.zip` (95 MB) de PhysioNet |
| **K-EmoCon** | `kemocon_feature_table.csv` y `kemocon_period_assignments.csv` | `results/input/EXTERNAL/KEMOCON/` | 5,1 MB | tablas derivadas (PSRI) |
| **DREAMT** | `data_64Hz/S0xx_whole_df.csv` (rama *wearable*; las etiquetas de sueño viajan ahí) | `results/input/dreamt/` | 14 GB | `DREAMT.zip` de PhysioNet (**licencia restringida 1.5.0**) |
| **UBFC-Phys** | `sN/info_sN.txt`, `bvp_sN_T{1,2,3}.csv`, `eda_sN_T{1,2,3}.csv`, `selfReportedAnx_sN.csv` (sin vídeos) | `results/input/UBFC/` | ~0,4 MB/sujeto (ZIP de 13–17 GB) | ZIP de IEEE DataPort (CC-BY 4.0); descarga selectiva con `scripts/fetch_ubfc_signals.py` |
| **SWELL-KW** | `D - Physiology features (HR_HRV_SCL - final).csv`, `Physiology - All available data per minute ... .txt`, `SWELL-KW - overview available data.tab` y `raw/pp*_c{1,2,3}.S00` de la cohorte congelada de 8 sujetos | `results/input/SWELL/` | ~0,4 MB tablas + ~4,10 GiB crudos | SSH Data Stations (`doi:10.17026/DANS-X55-69ZP`, CC-BY-NC-SA-4.0); crudos Poly5 v204 de 2048 Hz |

## 2. Por qué los externos no pasan por `INGEST`

- **Fase 1 (`INGEST`)** implementa el contrato de entrada de WESAD: una carpeta
  por sujeto con su `.pkl` y señales multicanal de pecho y muñeca.
- **PhysioNet 2017** son 8.528 registros independientes de ECG de una
  derivación (9–61 s), sin sujetos: no encaja en ese contrato. El adaptador
  `sources/external/physionet2017.py` los lee directamente y hace su propio
  muestreo y split por CRC32.
- **K-EmoCon** no necesita ingesta en este proyecto: se usan las **tablas ya
  derivadas** (features por ventana de 5 s y asignación de periodos). Ingerir de
  nuevo las señales crudas de muñeca no aportaría nada y duplicaría el trabajo.
- **DREAMT** trae una rejilla de épocas de 30 s y etiquetas de sueño por fichero,
  no un `.pkl` por sujeto: el adaptador `sources/external/dreamt.py` ancla la
  rejilla, construye ventanas puras de 60 s y extrae las features. La rama
  `data_64Hz` (14 GB) basta porque las etiquetas PSG viajan en ella; la de
  100 Hz (101 GB) solo sería necesaria para HRV real (desviación D7 del
  preregistro).

Consecuencia: `results/input/EXTERNAL/` contiene **datos de entrada** (no
artefactos), y los artefactos siguen yendo a `results/output/{WESAD,
PHYSIONET2017, KEMOCON}/`. Si prefieres que los datos externos estén en
`results/output`, basta cambiar la ruta (ver §4); por defecto se tratan como
entrada porque son materia prima del experimento.

## 3. Cómo obtener cada cosa

**WESAD** (si no está):

```bash
# estructura esperada
results/input/WESAD/S2/S2.pkl ... S17/S17.pkl
```

**PhysioNet/CinC 2017**:

```bash
cd results/input/EXTERNAL/physionet2017
curl -sLO https://physionet.org/files/challenge-2017/1.0.0/training2017.zip
unzip -q training2017.zip && rm training2017.zip
ls training2017/REFERENCE.csv
```

**K-EmoCon** (tablas derivadas por PSRI):

```bash
cp <PSRI>/results/output/KEMOCON/kemocon_feature_table.csv \
   <PSRI>/results/output/KEMOCON/kemocon_period_assignments.csv \
   results/input/EXTERNAL/KEMOCON/
```

**DREAMT** (PhysioNet, licencia restringida: hay que aceptarla con la cuenta):

```bash
# descarga autenticada desde https://physionet.org/content/dreamt/1.0.0/
cd results/input
unzip -q ~/DREAMT.zip            # crea dreamt/data_64Hz/*.csv y data_100Hz/
ls dreamt/data_64Hz/S002_whole_df.csv
```

Solo se necesita `data_64Hz/` (14 GB). Si no se va a usar la rama PSG, la
carpeta `data_100Hz/` (101 GB) puede quedarse fuera: el adaptador no la lee.

**UBFC-Phys** (IEEE DataPort, CC-BY 4.0; cada ZIP pesa 13–17 GB y contiene tres
vídeos por sujeto que el experimento **no** usa):

```bash
# 1) Copia la URL firmada del botón de descarga de IEEE DataPort.
#    Caduca y es una credencial: no la commitees.
python scripts/fetch_ubfc_signals.py --url "<URL firmada>" --subject s1
python scripts/fetch_ubfc_signals.py --url-file urls.txt --dry-run
```

**URL de DataPort frente a URL de S3.** El botón de descarga apunta a
`https://ieee-dataport.org/dataport/s3-download-url/...?key=...&redirect=1`.
Ese endpoint **exige la cookie de sesión** del navegador; sin ella responde
`403` aunque la URL esté vigente. La URL realmente firmada es la de S3
(`https://ieee-dataport.s3.amazonaws.com/...` con parámetros `X-Amz-*`), que
no necesita cookie. Para obtenerla, en el navegador: DevTools → *Network* →
pulsar la descarga → abrir la petición `sN.zip` en `ieee-dataport.s3...` →
*Copy link address*. También se puede pasar la cookie:

```bash
python scripts/fetch_ubfc_signals.py --url "<DataPort>" --subject s2 --cookie "<Cookie>" --dry-run
python scripts/fetch_ubfc_signals.py --url "<DataPort>" --cookie-file cookies.txt --resolve
```

`--resolve` sigue la redirección e imprime la URL final de S3 sin descargar el
cuerpo; `--cookie-file` acepta un `cookies.txt` Netscape exportado por una
extensión o un fichero con una línea `Cookie: ...`. Tras `--resolve`, usa la
URL impresa con `--url` (caduca en minutos).

**Cada URL firmada vale para un único objeto.** Cambiar `sN.zip` por otro
sujeto en una URL ya firmada invalida la firma (`SignatureDoesNotMatch`): hay
que generar una URL nueva para cada ZIP. El script compara el sujeto inferido
de la URL con `--subject` y aborta antes de la red si no coinciden. Para varios
sujetos, usa `--url-file` con una URL por línea; el sujeto se infiere de cada
una y la sesión (cookie incluida) se reutiliza. Si copias los enlaces de
DataPort de cada ZIP (clic derecho → *Copiar dirección*) en un fichero, basta
una ejecución con `--cookie-file`; el script resuelve cada redirección.

El script lee el directorio central del ZIP con peticiones HTTP `Range` y
extrae **solo** `info_sN.txt`, los tres BVP, los tres EDA y el autoinforme. Si
el servidor ignora `Range` (responde `200`), aborta antes de leer el cuerpo:
nunca descarga los 14 GB. El ZIP remoto sigue siendo la fuente oficial y los
CSV extraídos son idénticos. Alternativa manual: descargar el ZIP completo,
descomprimirlo y borrar los `.avi`; el pipeline ignora los vídeos.

**SWELL-KW** (SSH Data Stations, `doi:10.17026/DANS-X55-69ZP`,
CC-BY-NC-SA-4.0): las tres tablas públicas se colocan en `results/input/SWELL/`
y los 24 `.S00` de la cohorte congelada (`PP1`, `PP2`, `PP6`, `PP7`, `PP16`,
`PP17`, `PP18`, `PP21`, bloques `c1`–`c3`) en `results/input/SWELL/raw/`. La
descarga de crudos se hace por fichero desde la API de Dataverse
(`/api/access/datafile/{id}`); el listado de ficheros y sus tamaños está en la
API del dataset y los crudos de la cohorte suman ~4,10 GiB. El detalle de la
cohorte, la etiqueta y la alineación está en [`piloto_swell.md`](piloto_swell.md).

## 4. Reubicar sin tocar código

En `config.json` (o en `results/input/{subject}/config.json`, que se fusiona):

```json
"params": {
  "external": {
    "physionet": { "data_dir": "/otra/ruta/training2017" },
    "kemocon":   { "data_dir": "/otra/ruta/KEMOCON" },
    "dreamt":    { "data_dir": "/otra/ruta/dreamt" },
    "ubfc":      { "data_dir": "/otra/ruta/UBFC" },
    "swell":     { "data_dir": "/otra/ruta/SWELL" }
  }
}
```

Vacío (`""`) = ruta por defecto del repositorio. Las banderas `--data-dir`
(también `--psri-dir` en K-EmoCon, por compatibilidad) siguen teniendo
prioridad si usas el script directamente.

## 5. Comprobación antes de lanzar

En el servidor, desde un **nodo de cálculo** (`srun --pty`), no en `sirius`: el
`--dry-run` importa numpy y el nodo de login aborta con `Illegal instruction`
(ver [`ejecucion_slurm.md`](ejecucion_slurm.md) §5).

```bash
python main.py --proc GENERATE --experiment physionet --dry-run
python main.py --proc GENERATE --experiment kemocon  --dry-run
python main.py --proc GENERATE --experiment dreamt   --dry-run
```

El bloque `paths` del plan indica `external_data` y `external_data_exists`, y
`warnings` dice exactamente qué falta:

```json
"paths": {
  "external_data": ".../results/input/EXTERNAL/physionet2017/training2017/training2017",
  "external_data_exists": true,
  "warnings": []
}
```

Los tests no necesitan ninguno de estos datos (usan un dataset sintético).
