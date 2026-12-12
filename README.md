# IGF · Brown–Harding y S&P 500

Reproducción de las figuras 1–8 y diagnósticos de ablación y calibración del umbral de participación. Entorno probado con Python 3.12. Las tablas críticas de Onatski y Tracy–Widom están incluidas. Los CSV del mismo nombre en el directorio de datos tienen prioridad. Para las ventanas empíricas se necesita la tabla original de precios de cierre (DataFrame pickle con fechas en el índice y empresas en las columnas), por defecto en `data/sp500_2022.pkl`.

## Ejecución

Desde la carpeta de los scripts:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1
python main_dimension_scaling.py --run-id manuscrito
python main_windows.py --run-id manuscrito --model both --tau 0.30
```

Para ejecutar un solo caso, cambiar `--model both` por `--model brown` o `--model empirical`. Brown puede ejecutarse sin los precios. Usar `--price-file /ruta/a/precios.pkl` para indicar otra ubicación. En ambos scripts, `--project-dir` establece la carpeta que contiene los datos y donde se crean los resultados. Usar identificadores de corrida distintos para configuraciones distintas.

## Umbral y tablas de las figuras 5–8

Las ventanas usan el número efectivo de activos como límite de búsqueda (k_max = p). La primera falla espectral detiene el recorrido. Una falla del filtro PR/p solo descarta el rango en cuestión. El escalamiento dimensional conserva su límite de 15.

Las figuras 5 y 8 muestran media y mediana de IGF, la media del MP iterativo sin PR y la media del MP con borde estimado una vez y filtro PR. Esta última curva difiere del MP sin filtro que aparece en las tablas. Las figuras 6 y 7 muestran IGF con k_max = p al umbral seleccionado. El valor 0.30 es configurable. Para probar otro valor, incluso fuera de la malla, ejecuta desde los datos de entrada

```bash
python main_windows.py --model both --tau 0.325 --run-id tau0325
```

Se puede elegir un umbral distinto por modelo ejecutando cada uno con su propio `--model` y `--tau`. Los resúmenes se guardan en `outputs_<run-id>/tables/window_analysis/` como `brown_count_summary.{csv,tex}` y `empirical_count_summary.{csv,tex}`. Cada tabla resume todas las ventanas del modelo. IGF con límite 15 cuenta las aceptaciones entre los primeros 15 rangos, con el mismo umbral que IGF con límite p. La segunda fila usa la mediana espectral inicial para estimar la varianza una sola vez. El MP clásico usa varianza unitaria en el análisis de correlación. Con `--no-standardize` la primera fila usa la escala estimada de la covarianza.

Para LaTeX, copia el archivo .tex e inserta `\input{empirical_count_summary.tex}` dentro de un entorno `table` o `table*`. El archivo contiene un `tabular` sin dependencias adicionales. Los CSV por ventana incluyen las columnas `clipping_upper`, `mp_fixed_no_pr`, `mp_iterative_no_pr`, `igf_k15` y `global_auto` en el orden de las filas del resumen.

## Ajustes desde Python

Editar **settings.py**. `MC_REPS = 100` controla todas las dimensiones y las dos configuraciones de muestreo. Para aumentar la precisión, por ejemplo, cambiarlo a 500. `WINDOW_MODEL` selecciona el caso predeterminado de ventanas. `TAU_GRID` define el barrido, y `WINDOW.pr_fraction_min` fija el umbral de trabajo. El barrido incluye siempre ese umbral. `CALIBRATION_P = 417` elige el punto de la malla más cercano para la figura de calibración (420 en la malla original). Para representar exactamente 417, añadirlo a `P_GRID`.

También se puede ejecutar una prueba breve sin modificar el script:

```bash
python main_dimension_scaling.py --mc-reps 3 --p-grid 250 420 --run-id prueba
python main_windows.py --model brown --max-windows 2 --run-id prueba
```

## Correspondencia con el manuscrito

| Figura | Diseño | Archivo PNG (también se genera PDF) |
| --- | --- | --- |
| 1a, 1b | Brown, primeros diez autovalores, n=400 fijo | brown_fig_dimension_spectral_scaling y brown_fig_dimension_spectral_scaling_log |
| 2 | Brown, PR/p, q=1/2 fijo | brown_fig_dimension_pr_scaling |
| 3a, 3b | Brown, conteo y reducción pareada del error | brown_fig_dimension_factor_count_scaling_a y _b |
| 4 | Brown, PR/p de los primeros cinco autovectores por ventana | brown_fig_window_pr_first_components |
| 5 | Brown, media y mediana por umbral | brown_fig_pr_sensitivity_mean_median |
| 6 | Brown, conteos por ventana | brown_fig_counts_comparison |
| 7 | S&P 500, conteos por ventana | empirical_fig_counts_comparison |
| 8 | S&P 500, media y mediana por umbral | empirical_fig_pr_sensitivity_mean_median |
| Nueva | Brown, error y retención condicional frente al umbral | brown_fig_dimension_tau_calibration_a y _b |

El escalamiento espectral y los perfiles PR de la figura 2 conservan el segundo momento sin centrar del modelo. Los detectores operan por defecto sobre la matriz de correlación. Las ventanas conservan q=1/2, hasta 185 ventanas y un avance de 20 observaciones, con 834 observaciones por ventana cuando p=417. La dispersión sombreada en las figuras 5 y 8 corresponde a una desviación estándar entre ventanas solapadas.

## Lectura de los nuevos resultados

- **Fig. 3b.** Para cada dimensión y realización, el error es el valor absoluto de la diferencia entre el conteo y K=4. Se resta el error de IGF del error de la ablación en esa misma muestra. La comparación con MP iterativo sin PR mide activar PR. La comparación con MP fijo con PR mide actualizar el borde. El borde fijo usa la estimación inicial de ruido de IGF. Un valor positivo favorece a IGF. El CSV de ablaciones incluye la fracción de mejoras, deterioros y empates.
- **Calibración.** El panel a muestra el error absoluto medio frente a tau. El panel b muestra la fracción de candidatos espectrales retenidos en tres grupos de rangos muestrales (1, 2–4, >4). N es el total de candidatos del grupo entre las réplicas para ese p. Si N=0, la fracción queda indefinida. Los grupos describen posiciones en el espectro muestral. La alineación con direcciones poblacionales requeriría medir solapamientos. Cada realización aporta el mismo historial espectral a todos los umbrales.
- **Incertidumbre.** Las bandas Monte Carlo para medias son puntuales y aproximadas (media ± 1.96 errores estándar). En 3b se calcula el error estándar directamente sobre las diferencias pareadas. Con una réplica quedan indefinidas las bandas. La retención se presenta con su denominador.

Los scripts escriben CSV en `outputs_<run-id>/tables/{dimension_scaling,window_analysis}`, figuras en `figures/` y parámetros en `logs/`. Los CSV de calibración conservan el detalle por réplica y los resúmenes para cada combinación de dimensión y umbral. `--skip-figures` ejecuta el análisis y guarda las tablas. Para redibujar una ejecución de forma opcional, `python replot.py --output-dir outputs_manuscrito` lee los CSV y los parámetros guardados y escribe en `figures_replot/`. Acepta `--section dimension_scaling|window_analysis|all` y `--model brown|empirical|both`.
