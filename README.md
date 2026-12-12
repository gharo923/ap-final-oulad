# Detección temprana de estudiantes en riesgo — OULAD

**Examen Final · Análisis Predictivo · ITBA (2026, 2.º cuatrimestre)**
Gonzalo Haro

## Caso de negocio

En un curso online, ¿se puede identificar **al día 28** qué estudiantes inscriptos van a desaprobar o abandonar, para que los tutores los contacten a tiempo?

- **Unidad de análisis:** estudiante × módulo × presentación.
- **Target:** `1` si el resultado final es *Fail* o *Withdrawn* (con baja posterior al día 28), `0` si es *Pass* o *Distinction*.
- **Población:** estudiantes inscriptos y sin baja al día 28.
- **Regla operativa:** los tutores contactan al 20% de cada cohorte con mayor riesgo estimado.

## Modelo final

`HistGradientBoostingClassifier` con 31 features, todas conocidas al día 28:

- perfil del estudiante y contexto del curso;
- actividad en el campus virtual;
- evaluaciones;
- features **relativas a la cohorte** (nota respecto de los compañeros, actividad respecto de la mediana del curso);
- **puntualidad** de las entregas.

## Resultados

Partición temporal: entrenamiento con 2013B, 2013J y 2014B (18.303 filas); **test con 2014J** (9.124 filas, 40,2% de riesgo).

| Versión | Modelo | AUC test | Precisión top 20% | Lift |
|---|---|---|---|---|
| v1 | Logística L1, features absolutas | 0,722 | 65,8% | 1,64 |
| v2b | Logística L1, features relativas | 0,750 | 73,4% | 1,83 |
| **v3 (final)** | **HistGB + puntualidad** | **0,769** | **77,9%** | **1,94** |

Validación del modelo final dentro de train: AUC 0,793 dejando afuera una presentación por vez, y 0,791 entrenando con 2013 y validando en 2014B.

## Estructura

```
├── 01_entrenamiento_modelo_final.ipynb   # construye el dataset, entrena y guarda el modelo
├── 02_aplicacion_modelo_test.ipynb       # aplica el modelo a 2014J y calcula las métricas
├── 03_graficos_presentacion.ipynb        # (complementaria) reproduce los gráficos de la presentación
├── oulad_features.py                     # construcción de features (compartida)
├── graficos/                             # gráficos de la presentación
├── requirements.txt
└── datos/                                # acá van los CSV de OULAD (no incluidos)
```

## Cómo reproducir

1. **Datos.** Descargar OULAD desde el [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/349/open+university+learning+analytics+dataset) y copiar en `datos/` estos 6 archivos: `studentInfo.csv`, `studentVle.csv`, `studentRegistration.csv`, `courses.csv`, `assessments.csv` y `studentAssessment.csv`. No se incluyen en el repositorio porque `studentVle.csv` supera el límite de tamaño de GitHub.
2. **Entorno.**
   - Local: `pip install -r requirements.txt`.
   - Google Colab: ejecutar `!git clone https://github.com/gharo923/ap-final-oulad` y `%cd ap-final-oulad`, y subir los CSV a `datos/`.
3. **Ejecución.** Correr `01_entrenamiento_modelo_final.ipynb` (genera `modelo/`) y después `02_aplicacion_modelo_test.ipynb`. Opcionalmente, `03_graficos_presentacion.ipynb` regenera los gráficos de la presentación (requiere además `xgboost` y `lightgbm`, que ya vienen en Colab).

**Versiones.** La versión de scikit-learn no se fija a propósito. La versión usada queda registrada en `modelo/metadata_modelo.json`. Entre versiones de scikit-learn, HistGradientBoosting puede variar levemente: por ejemplo, con 1.9.1 la precisión en el top 20% da 78,2%, contra 77,9% en Colab, con el mismo AUC de 0,769.

## Referencias

Kuzilek, J., Hlosta, M., & Zdrahal, Z. (2017). Open University Learning Analytics dataset. *Scientific Data, 4*, 170171. https://doi.org/10.1038/sdata.2017.171
