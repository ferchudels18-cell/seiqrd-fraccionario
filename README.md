# Simulación del modelo SEIQRD con derivadas fraccionarias

Códigos en Python del trabajo de titulación «Simulación de la propagación del COVID-19 mediante derivadas fraccionarias de Caputo–Fabrizio y el método de la matriz de próxima generación» (Escuela Superior Politécnica de Chimborazo, Carrera de Matemática).

Autor: Fernando Granizo.  
Director: Ing. Alex Eduardo Pozo Valdiviezo, MSc.

El caso base usa los parámetros y los datos iniciales de Bhatter et al. (2025, tabla 1, p. 497, y p. 501). Los escenarios de la sección 4.7 cambian algunos de esos valores, y las pruebas del método usan problemas con solución exacta.

## Contenido

```
seiqrd-fraccionario/
├── caputo/
│   ├── caputo_pc.py           método predictor–corrector para la derivada de Caputo
│   ├── prueba_caputo_pc.py    pruebas del método con soluciones exactas
│   ├── simular_seiqrd.py      comprobaciones numéricas del problema bien planteado (sección 4.3)
│   ├── umbral_seiqrd.py       número básico de reproducción y umbral (sección 4.4)
│   ├── sensibilidad_r0.py     índices de sensibilidad de R0 y su figura (sección 4.5)
│   ├── simulaciones_46.py     simulaciones del modelo (sección 4.6)
│   ├── escenarios_47.py       interacción entre variables y efecto de los parámetros (sección 4.7)
│   ├── control_seiqrd.py      control óptimo con la derivada de Caputo (sección 4.8)
│   ├── control_cf_anexo.py    control con Caputo–Fabrizio y rampas (anexo C)
│   └── resultados_*.json      resultados numéricos que se citan en el capítulo IV
├── comparacion_caputo_fabrizio/
│   ├── modelos_cf.py          modelo SEIQRD y soluciones con Caputo–Fabrizio
│   ├── graficas.py            figuras de comparación y tabla de valores
│   └── figuras/               figuras generadas por graficas.py
├── figuras/                   (se crea al ejecutar) figuras de caputo/ fuera de la carpeta de la tesis
├── requirements.txt
└── README.md
```

## Cómo ejecutar

Se necesita Python 3.10 o superior.

Desde la carpeta principal del repositorio:

```
python -m pip install -r requirements.txt
python caputo/prueba_caputo_pc.py
python caputo/simulaciones_46.py
python caputo/control_cf_anexo.py
python comparacion_caputo_fabrizio/graficas.py
```

Cada programa se ejecuta por separado. `simulaciones_46.py`, `escenarios_47.py` y `control_seiqrd.py` escriben un archivo `resultados_*.json` y figuras PNG a 300 dpi; `control_cf_anexo.py` escribe `resultados_anexo_c.json`; `sensibilidad_r0.py` escribe una figura PNG; `graficas.py` escribe figuras PNG y PDF en `comparacion_caputo_fabrizio/figuras/`. Los demás programas solo muestran sus resultados en la terminal. `control_cf_anexo.py` usa `resultados_46.json`, que ya está en el repositorio y que `simulaciones_46.py` vuelve a generar.

Las figuras de `caputo/` se guardan en `Capitulo_IV/redaccion/Figuras/Capitulo4/Simulaciones` cuando junto a la carpeta del repositorio existe `Capitulo_IV/redaccion/Capitulo4_completo.tex` (es decir, dentro de la carpeta de la tesis), y en `figuras/` del repositorio en otro caso.

## Programas, parámetros y tiempos

| Programa | Sección de la tesis | Qué calcula y con qué parámetros | Tiempo |
|---|---|---|---|
| `caputo/caputo_pc.py` | 4.3, 4.6–4.8 | Método predictor–corrector de Diethelm, Ford y Freed (2002), con una corrección por paso | — |
| `caputo/prueba_caputo_pc.py` | 4.6 | Pruebas con soluciones exactas hasta t = 1 y t = 2, con h = 0,02; 0,01 y 0,005, y comparación del modelo con φ = 1 frente a LSODA hasta 60 días con h = 0,01 | 3 s |
| `caputo/simular_seiqrd.py` | 4.3, anexo A | Cotas, no negatividad y balance del total con h = 0,05 hasta 200 días; equilibrio sin enfermedad hasta 20 días; comportamiento inicial con h = 2×10⁻⁶ hasta 0,01 días | 2 s |
| `caputo/umbral_seiqrd.py` | 4.4, anexo A | R0 con fracciones exactas, matrices de próxima generación y valores propios del jacobiano | < 1 s |
| `caputo/sensibilidad_r0.py` | 4.5 | Índices de sensibilidad exactos, comprobados con diferencias centradas (pasos relativos 10⁻⁴ y 10⁻⁵), y su figura | 2 s |
| `caputo/simulaciones_46.py` | 4.6, anexo B | Modelo ordinario con LSODA (rtol 10⁻¹⁰, atol 10⁻⁸), RK4 (h = 0,02 y 0,01) y DOP853 (rtol 10⁻¹², atol 10⁻¹⁰); Caputo–Fabrizio con M(φ) = 1 y LSODA; Caputo con h = 0,1; 0,05; 0,025 y 0,0125; todo hasta 400 días, más una comprobación de la variante con salto por trapecio implícito (h = 0,01) hasta 60 días | 99 s |
| `caputo/escenarios_47.py` | 4.7 | Escenarios hasta 400 días con LSODA (φ = 1; rtol 10⁻¹⁰, atol 10⁻⁸) y con el predictor–corrector (φ = 0,70; h = 0,025 y 0,0125); referencia en 800 días para el caso base con φ = 0,70 y h = 0,025; sistema linealizado hasta 50 días con LSODA (rtol 10⁻¹⁰, atol 10⁻¹²) | 26 min |
| `caputo/control_seiqrd.py` | 4.8, anexo C | Barrido del control hasta 60 días (φ = 1 y 0,70) con h = 0,1; 0,05 y 0,025; comprobación con LSODA (rtol 10⁻¹⁰, atol 10⁻⁸); controles constantes con L-BFGS-B | 3 min |
| `caputo/control_cf_anexo.py` | anexo C | Filas iniciales con control; rampas de anchos 1; 0,1 y 0,01 días desde el día 10 con Radau (rtol 10⁻¹¹, atol 10⁻⁹); comparación sin control hasta 60 días | 10 s |
| `comparacion_caputo_fabrizio/modelos_cf.py` y `graficas.py` | 4.2, 4.6 | Formulaciones con Caputo–Fabrizio (M = 1) con LSODA (rtol 10⁻¹⁰, atol 10⁻⁸), límite W0 con `fsolve` (xtol 10⁻¹³) y figuras de comparación hasta 3 y 60 días | 11 s |

Los tiempos corresponden a una ejecución completa en un computador personal con Windows 11. Al volver a ejecutar los programas se obtienen los resultados y las figuras de la tesis; pueden cambiar los últimos decimales y los metadatos de los PDF.

Los resultados se obtuvieron en Windows 11 con Python 3.13.7, NumPy 2.3.3, SciPy 1.16.2 y Matplotlib 3.10.9.

## Referencias

- Bhatter, S., Bhatia, B., Kumawat, S. y Purohit, S. D. (2025). Modeling and simulation of COVID-19 disease dynamics via Caputo–Fabrizio fractional derivative. *Computational Methods for Differential Equations*, 13(2), 494–504. https://doi.org/10.22034/cmde.2024.59569.2539
- Diethelm, K., Ford, N. J. y Freed, A. D. (2002). A predictor-corrector approach for the numerical solution of fractional differential equations. *Nonlinear Dynamics*, 29, 3–22. https://doi.org/10.1023/A:1016592219341
- Caputo, M. y Fabrizio, M. (2015). A new definition of fractional derivative without singular kernel. *Progress in Fractional Differentiation and Applications*, 1(2), 73–85.
- Bergounioux, M. y Bourdin, L. (2020). Pontryagin maximum principle for general Caputo fractional optimal control problems with Bolza cost and terminal constraints. *ESAIM: Control, Optimisation and Calculus of Variations*, 26, 35. https://doi.org/10.1051/cocv/2019021
