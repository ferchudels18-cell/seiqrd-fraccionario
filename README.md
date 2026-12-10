# Simulación del modelo SEIQRD con derivadas fraccionarias

Códigos en Python del trabajo de titulación «Simulación de la propagación del COVID-19 mediante derivadas fraccionarias de Caputo–Fabrizio y el método de la matriz de próxima generación» (Escuela Superior Politécnica de Chimborazo, Carrera de Matemática).

Autor: Fernando Granizo.  
Director: Ing. Alex Eduardo Pozo Valdiviezo, MSc.

Todos los cálculos usan los parámetros y los datos iniciales de Bhatter et al. (2025, tabla 1, p. 497, y p. 501).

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
├── figuras/                   figuras de caputo/ cuando no existe la carpeta de la tesis
├── requirements.txt
└── README.md
```

## Cómo ejecutar

Se necesita Python 3.10 o superior.

```
pip install -r requirements.txt
cd caputo
python prueba_caputo_pc.py
python simulaciones_46.py
```

Cada script de `caputo/` se ejecuta por separado y escribe su archivo `resultados_*.json` en la misma carpeta. `control_cf_anexo.py` lee `resultados_46.json`, así que conviene ejecutar antes `simulaciones_46.py`. Las figuras se guardan en `Capitulo_IV/redaccion/Figuras/Capitulo4/Simulaciones` si el repositorio está dentro de la carpeta de la tesis, y en `figuras/` en otro caso.

## Programas, parámetros y tiempos

| Programa | Sección de la tesis | Qué calcula y con qué parámetros | Tiempo |
|---|---|---|---|
| `caputo/caputo_pc.py` | 4.3–4.8 | Método predictor–corrector de Diethelm, Ford y Freed (2002), con una corrección por paso | — |
| `caputo/prueba_caputo_pc.py` | 4.6 | Pruebas con soluciones exactas, con h = 0,02; 0,01 y 0,005 | 3 s |
| `caputo/simular_seiqrd.py` | 4.3, anexo A | Cotas, no negatividad y balance del total con h = 0,05 hasta 200 días; comportamiento inicial con h = 2×10⁻⁶ | 2 s |
| `caputo/umbral_seiqrd.py` | 4.4, anexo A | R0 con fracciones exactas, matrices de próxima generación y valores propios del jacobiano | < 1 s |
| `caputo/sensibilidad_r0.py` | 4.5 | Índices de sensibilidad exactos, comprobados con diferencias centradas (pasos relativos 10⁻⁴ y 10⁻⁵), y su figura | 2 s |
| `caputo/simulaciones_46.py` | 4.6, anexo B | Modelo ordinario con LSODA (rtol 10⁻¹⁰, atol 10⁻⁸) y RK4; Caputo–Fabrizio con M(φ) = 1; Caputo con h = 0,1; 0,05; 0,025 y 0,0125 hasta 400 días | 99 s |
| `caputo/escenarios_47.py` | 4.7 | Escenarios con LSODA (φ = 1) y con el predictor–corrector (φ = 0,70; h = 0,025 y 0,0125) | 26 min |
| `caputo/control_seiqrd.py` | 4.8, anexo C | Barrido del control con h = 0,1; 0,05 y 0,025, comprobaciones y comparación de estrategias | 3 min |
| `caputo/control_cf_anexo.py` | anexo C | Filas iniciales con control y rampas con Radau (rtol 10⁻¹¹, atol 10⁻⁹) | 10 s |
| `comparacion_caputo_fabrizio/graficas.py` | 4.2, 4.6 | Formulaciones con Caputo–Fabrizio, límite W0 con `fsolve` y figuras de comparación | 11 s |

Los tiempos corresponden a una ejecución completa en un computador personal con Windows 11. Al volver a ejecutar todos los programas se obtienen los mismos archivos `resultados_*.json` y las mismas figuras que se usan en la tesis.

Los resultados se obtuvieron en Windows 11 con Python 3.13.7, NumPy 2.3.3, SciPy 1.16.2 y Matplotlib 3.10.9.

## Referencias

- Bhatter, S., Bhatia, B., Kumawat, S. y Purohit, S. D. (2025). Modeling and simulation of COVID-19 disease dynamics via Caputo–Fabrizio fractional derivative. *Computational Methods for Differential Equations*, 13(2), 494–504. https://doi.org/10.22034/cmde.2024.59569.2539
- Diethelm, K., Ford, N. J. y Freed, A. D. (2002). A predictor-corrector approach for the numerical solution of fractional differential equations. *Nonlinear Dynamics*, 29, 3–22. https://doi.org/10.1023/A:1016592219341
- Caputo, M. y Fabrizio, M. (2015). A new definition of fractional derivative without singular kernel. *Progress in Fractional Differentiation and Applications*, 1(2), 73–85.
- Bergounioux, M. y Bourdin, L. (2020). Pontryagin maximum principle for general Caputo fractional optimal control problems with Bolza cost and terminal constraints. *ESAIM: Control, Optimisation and Calculus of Variations*, 26, 35. https://doi.org/10.1051/cocv/2019021
