# IGF · Brown–Harding y S&P 500

Reproducción de las figuras 1–8 y diagnósticos de ablación y calibración del umbral de participación. Requiere Python 3.10 o posterior con NumPy, pandas y Matplotlib. Las tablas críticas de Onatski y Tracy–Widom están incluidas. Los CSV del mismo nombre en el directorio de datos tienen prioridad. Para las ventanas empíricas se necesita la tabla original de precios de cierre (DataFrame pickle con fechas en el índice y empresas en las columnas), por defecto en `data/sp500_2022.pkl`.

## Ejecución

Desde la carpeta de los scripts:

```bash
python -m pip install numpy pandas matplotlib
python main_dimension_scaling.py --run-id manuscrito
python main_windows.py --run-id manuscrito --model both
python replot.py --output-dir outputs_manuscrito
```

Para ejecutar un solo caso, cambiar `--model both` por `--model brown` o `--model empirical`. Brown puede ejecutarse sin los precios. Usar `--price-file /ruta/a/precios.pkl` para indicar otra ubicación. En ambos scripts, `--project-dir` establece la carpeta que contiene los datos y donde se crean los resultados. Usar identificadores de corrida distintos para configuraciones distintas.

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
| 3a, 3b | Brown, conteo y reducción pareada del error | brown_fig_dimension_factor_count_scaling |
| 4 | Brown, PR/p de los primeros cinco autovectores por ventana | brown_fig_window_pr_first_components |
| 5 | Brown, media y mediana por umbral | brown_fig_pr_sensitivity_mean_median |
| 6 | Brown, conteos por ventana | brown_fig_counts_comparison |
| 7 | S&P 500, conteos por ventana | empirical_fig_counts_comparison |
| 8 | S&P 500, media y mediana por umbral | empirical_fig_pr_sensitivity_mean_median |
| Nueva | Brown, error y retención condicional frente al umbral | brown_fig_dimension_tau_calibration |

El escalamiento espectral y los perfiles PR de la figura 2 conservan el segundo momento sin centrar del código original. Los detectores operan por defecto sobre la matriz de correlación. Las ventanas conservan q=1/2, hasta 185 ventanas y un avance de 20 observaciones, con 834 observaciones por ventana cuando p=417. La dispersión sombreada en las figuras 5 y 8 corresponde a una desviación estándar entre ventanas solapadas.

## Lectura de los nuevos resultados

- **Fig. 3b.** Para cada dimensión y realización, el error es el valor absoluto de la diferencia entre el conteo y K=4. Se resta el error de IGF del error de la ablación en esa misma muestra. La comparación con MP iterativo sin PR mide activar PR. La comparación con MP fijo con PR mide actualizar el borde. El borde fijo usa la estimación inicial de ruido de IGF. Un valor positivo favorece a IGF. El CSV de ablaciones incluye la fracción de mejoras, deterioros y empates.
- **Calibración.** El panel izquierdo muestra el error absoluto medio frente a tau. El derecho muestra la fracción de candidatos espectrales retenidos en tres grupos de rangos muestrales (1, 2–4, >4). N es el total de candidatos del grupo entre las réplicas para ese p. Si N=0, la fracción queda indefinida. Los grupos describen posiciones en el espectro muestral. La alineación con direcciones poblacionales requeriría medir solapamientos. Cada realización aporta el mismo historial espectral a todos los umbrales.
- **Incertidumbre.** Las bandas Monte Carlo para medias son puntuales y aproximadas (media ± 1.96 errores estándar). En 3b se calcula el error estándar directamente sobre las diferencias pareadas. Con una réplica quedan indefinidas las bandas. La retención se presenta con su denominador.

Los scripts escriben CSV en `outputs_<run-id>/tables/{dimension_scaling,window_analysis}`, figuras en `figures/` y parámetros en `logs/`. Los CSV de calibración conservan el detalle por réplica y los resúmenes para cada combinación de dimensión y umbral. `--skip-figures` ejecuta el análisis y guarda las tablas. Para redibujar los resultados de esta versión, `replot.py` lee los CSV y los parámetros guardados y escribe en `figures_replot/`. Acepta `--section dimension_scaling|window_analysis|all` y `--model brown|empirical|both`.
