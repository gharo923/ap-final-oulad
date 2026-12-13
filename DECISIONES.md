# Bitácora de decisiones y glosario

Este documento explica **qué se decidió, por qué y con qué criterio** a lo largo del trabajo, y define los términos y abreviaturas que se usan en las notebooks y en la presentación. La idea es que cualquier persona pueda entender cada elección sin haber seguido el proceso.

Las cifras son las obtenidas en Google Colab. Con otra versión de scikit-learn pueden variar en el tercer decimal (ver D18).

---

## Índice

1. [Glosario](#1-glosario)
2. [Bitácora de decisiones](#2-bitácora-de-decisiones)
3. [Uso del conjunto de test (transparencia)](#3-uso-del-conjunto-de-test-transparencia)
4. [Limitaciones conocidas](#4-limitaciones-conocidas)
5. [Cifras clave](#5-cifras-clave)
6. [Referencias](#6-referencias)

---

## 1. Glosario

### Estructura de los datos

| Término | Significado |
|---|---|
| **OULAD** | *Open University Learning Analytics Dataset*. Datos reales y anonimizados de la Open University (universidad a distancia del Reino Unido), años 2013–2014. |
| **Módulo** | Un curso. Hay 7, con códigos anónimos: AAA, BBB, CCC, DDD, EEE, FFF y GGG. |
| **Presentación** | Una edición de un curso. El código indica año y mes de inicio: **B** = febrero, **J** = octubre. Por ejemplo, 2014J es la edición que empezó en octubre de 2014. Hay 4: 2013B, 2013J, 2014B y 2014J. |
| **Cohorte** | Los alumnos que cursan **un módulo en una presentación**. Por ejemplo, BBB-2014J. Una presentación contiene varias cohortes (2014J tiene 7, una por módulo). |
| **Unidad de análisis** | Una fila = un estudiante × módulo × presentación. Un mismo estudiante puede aparecer en varias filas si cursa más de un módulo o recursa. |
| **VLE** | *Virtual Learning Environment*: el campus virtual. Registra los clics de cada alumno en cada material, por día. |
| **Día 0 / día del curso** | Las fechas de OULAD son relativas al inicio de cada curso. El día 0 es el inicio oficial; los días negativos son actividad previa al inicio. |
| **Evaluación vencida** | Una evaluación cuya fecha límite ya pasó al momento de la predicción. |
| **Evaluación banked** | Una evaluación transferida desde una cursada anterior del mismo módulo. |
| **IMD** | *Index of Multiple Deprivation*: índice británico de privación socioeconómica de la zona donde vive el alumno. **0–10% = zona de mayor privación**; 90–100% = menor privación. |
| **Niveles educativos (británicos)** | *No Formal quals* = sin título formal · *Lower Than A Level* = secundario incompleto · *A Level or Equivalent* = secundario completo (nivel de acceso a la universidad) · *HE Qualification* = título terciario o universitario previo · *Post Graduate* = posgrado. |

### Problema y target

| Término | Significado |
|---|---|
| **Momento de predicción (día 28, `CUTOFF_DAY`)** | El modelo predice al comenzar el día 28 de cada curso, usando solo información anterior a ese día (las primeras 4 semanas). |
| **Población objetivo** | Alumnos inscriptos al día 28 que no se habían dado de baja hasta ese día. Son a quienes tendría sentido contactar. |
| **`final_result`** | Resultado final del alumno en OULAD: *Pass* (aprobó), *Distinction* (aprobó con distinción), *Fail* (desaprobó) o *Withdrawn* (abandonó). |
| **Riesgo / `target_riesgo`** | Variable a predecir: **1** si el alumno termina *Fail* o *Withdrawn* (con baja posterior al día 28), **0** si termina *Pass* o *Distinction*. |
| **Tasa de riesgo / prevalencia** | Proporción de alumnos con `target_riesgo = 1`. Es 45,8% en train y 40,2% en test. |

### Features (variables explicativas)

| Término | Significado |
|---|---|
| **Feature** | Variable que el modelo usa para predecir. |
| **Features absolutas** | Valores crudos: nota media, clics totales, días activos, etc. |
| **Features relativas a la cohorte** | El valor del alumno comparado con sus compañeros de la **misma cohorte**. Por ejemplo, su nota en una evaluación respecto de la de sus compañeros en esa misma evaluación, o sus clics respecto de la mediana de su curso. Son robustas a cambios de escala entre ediciones (ver D14). |
| **z-score** | Cuántos desvíos estándar está un valor por encima (+) o por debajo (−) del promedio del grupo. 0 = en el promedio. |
| **Percentil** | Proporción de compañeros con un valor menor o igual. 0,9 = mejor que el 90% del grupo. |
| **Puntualidad / anticipación media** | Días de anticipación promedio con que el alumno entrega respecto de la fecha límite. Negativo = entregó tarde. |
| **`sin_actividad`** | Indicador de que el alumno no registró ningún clic en el campus antes del día 28. |

### Validación y evaluación

| Término | Significado |
|---|---|
| **Train / test** | **Train**: datos con los que se entrena y se elige el modelo (2013B, 2013J y 2014B). **Test**: datos reservados para medir el rendimiento final (2014J). |
| **Data leakage (fuga de datos)** | Usar información que no estaría disponible al momento de predecir. Infla el rendimiento en el análisis y hace fracasar al modelo en producción. |
| **Validación cruzada (CV)** | Dividir train en partes, entrenar con unas y evaluar con otra, rotando. Estima el rendimiento sin tocar el test. |
| **CV por estudiante (`GroupKFold`)** | 5 partes, sin que un mismo estudiante quede repartido entre entrenamiento y validación. Se usó en la primera ronda de modelos. |
| **CV por presentación** | 3 partes: cada vez se deja afuera **una presentación completa** (2013B, 2013J o 2014B) y se entrena con las otras dos. Simula predecir una edición nueva del curso. Es el esquema de las comparaciones finales. *En algunas conversaciones de trabajo se lo llamó "validación por cohorte"; el nombre correcto es "por presentación".* |
| **Validación hacia adelante (backtesting)** | Entrenar con el pasado y evaluar en el futuro: 2013B + 2013J → 2014B. |
| **Drift** | Cambio en los datos entre períodos. Por ejemplo, que la misma nota signifique cosas distintas en dos ediciones del curso (ver D14). |

### Métricas

Ejemplo con el test de 2014J: 9.124 alumnos, 3.668 en riesgo, 1.825 contactados (20%), de los cuales 1.422 estaban realmente en riesgo.

| Métrica | Significado | Valor en test |
|---|---|---|
| **ROC-AUC** | Probabilidad de que el modelo le asigne más riesgo a un alumno en riesgo que a uno que no lo está, tomando uno de cada grupo al azar. Mide cuán bien **ordena**, sin depender de ningún umbral. 0,5 = azar; 1 = perfecto. **Métrica principal.** | 0,769 |
| **PR-AUC** | Precisión promedio a lo largo de todos los umbrales posibles, mirando solo la clase de riesgo. Referencia del azar = la prevalencia (0,402). | 0,717 |
| **Precisión top 20%** | De los alumnos contactados, qué proporción estaba realmente en riesgo: 1.422 / 1.825. | 77,9% |
| **Recall top 20%** | De los alumnos en riesgo, a qué proporción se contactó: 1.422 / 3.668. Con capacidad para el 20%, el máximo posible es 1.825 / 3.668 = 49,8%. | 38,8% |
| **Lift top 20%** | Precisión dividida por la prevalencia: cuántas veces mejor que elegir al azar. Máximo posible acá: 1 / 0,402 ≈ 2,49. | 1,94 |
| **Probabilidad de corte** | Probabilidad de riesgo estimada del último alumno que entra en el 20% contactado. **No es una métrica de acierto**: es el umbral que separa a los contactados del resto. | ≈ 0,67 |
| **Intervalo de confianza (IC 95%)** | Rango de valores plausibles de la métrica, estimado por *bootstrap*: remuestrear el test 2.000 veces y recalcular. | AUC 0,759–0,779 |

### Modelos e interpretación

| Término | Significado |
|---|---|
| **Baseline** | Modelo simple de referencia que cualquier modelo más complejo debe superar. |
| **Regresión logística L1 / L2** | Modelo lineal para clasificación. L1 y L2 son penalizaciones (regularización) que evitan el sobreajuste; L1 además puede llevar coeficientes a cero (selección de variables). |
| **HistGB** | *HistGradientBoostingClassifier* de scikit-learn: un ensamble de árboles de decisión entrenados en secuencia, donde cada uno corrige los errores de los anteriores. Maneja de forma nativa los valores faltantes y las variables categóricas. **Modelo final.** |
| **Early stopping** | Detener el entrenamiento cuando el rendimiento en una porción interna de validación deja de mejorar. Evita el sobreajuste. |
| **Optuna** | Librería de búsqueda de hiperparámetros (optimización bayesiana). |
| **Log-odds** | Escala en la que trabajan internamente los modelos: log(p / (1 − p)). 0 equivale a 50% de probabilidad; los valores positivos, a más del 50%. |
| **Importancia por permutación** | Cuánto cae el AUC si se desordenan al azar los valores de una variable. Mide **cuánto depende** el rendimiento del modelo de esa variable. |
| **SHAP values** | Cuánto empuja cada variable la predicción de cada alumno, y en qué dirección. Mide **hacia dónde** influye cada variable. |
| **LOMO** | *Leave-one-module-out*: entrenar sin un módulo y evaluar en ese módulo. Mide la transferencia a un curso nunca visto. |

---

## 2. Bitácora de decisiones

Cada entrada indica **la decisión**, **las alternativas** consideradas, **el criterio** y **la evidencia**.

### D01 · Dataset: OULAD
- **Decisión:** usar OULAD, el mismo dataset del Examen 1, como sugiere la consigna.
- **Alternativas:** se evaluaron unas 15 (default de tarjetas de Taiwán, Water Pumps, Home Credit, Telco Churn, entre otras).
- **Criterio:** caso de negocio relevante y poco trillado, datos reales con imperfecciones (útiles para el análisis), estructura de varias tablas con potencial de features, y posibilidad de un problema temporal realista.

### D02 · Momento de predicción: día 28
- **Decisión:** predecir al día 28, con información de las primeras 4 semanas.
- **Alternativas:** días 35 y 42.
- **Criterio:** el compromiso entre **anticipación** (cuanto antes, más margen para intervenir) e **información disponible**.
- **Evidencia:** con el día 28, el 27,3% de las cohortes todavía no tenía ninguna evaluación vencida; con el día 35, el 13,6%; con el día 42, también el 13,6%. Moverlo al día 35 no cambiaba ninguna conclusión del análisis exploratorio. "Las primeras cuatro semanas" es además un horizonte claro para el negocio.
- **Consecuencia:** en algunas cohortes (por ejemplo, GGG) el modelo no tiene información de evaluaciones. Ver Limitaciones.

### D03 · Población objetivo
- **Decisión:** incluir a los alumnos inscriptos antes del día 28 y sin baja hasta ese día. Se excluyen:
  - quienes se dieron de baja antes del día 28: su resultado ya se conocía, así que no tiene sentido predecirlo;
  - quienes se inscribieron después del día 28;
  - **93 alumnos *Withdrawn* sin fecha de baja**: no se puede saber si seguían activos al día 28.
- **Limitación:** esta última exclusión usa el resultado final, información que en producción no existiría. Es un efecto chico (93 de 27.427 filas) y queda documentado.

### D04 · Target binario
- **Decisión:** riesgo = *Fail* o *Withdrawn* (posterior al día 28); éxito = *Pass* o *Distinction*.
- **Criterio:** para la acción de negocio (contactar al alumno), tanto el que va a desaprobar como el que va a abandonar necesitan ayuda. Separarlos en 4 clases complicaría el modelo sin cambiar la acción.

### D05 · Control de fugas: lista de features permitidas
- **Decisión:** el modelo solo puede usar las columnas de una **lista blanca explícita**, cada una justificada como "conocida al día 28".
- **Problema detectado:** `date_unregistration` (la fecha de baja) identifica a los alumnos que van a abandonar: de 5.012 filas con fecha de baja, 5.011 son *Withdrawn*.
- **Lección:** el AUC de esa variable sola era apenas ~0,71, porque la fuga cubre solo una parte de la clase de riesgo. Un detector basado solo en el AUC no la habría encontrado. Se agregó un control de **"pureza"** (qué tan puro es el grupo con y sin dato), que sí la detecta (pureza = 1,000).

### D06 · Partición train / test temporal
- **Decisión:** test = **2014J**, la presentación más reciente. Train = 2013B + 2013J + 2014B.
- **Alternativas:** una partición aleatoria, o usar 2014B como test.
- **Criterio:** en producción siempre se predice una edición **futura** con información del pasado, y la partición temporal lo simula. 2014J tiene un tamaño adecuado (9.124 filas, 33%) y todos sus módulos aparecen en train.
- **Por qué no se cambió a 2014B más tarde:** elegir el test después de ver los resultados invalida la medición. Además, 2014B como test obliga a entrenar con 2014J, que es posterior.

### D07 · Esquema de validación
- **Decisión:** primera ronda con CV por estudiante (5 partes); comparaciones finales con **CV por presentación** (3 partes) más una validación **hacia adelante** (2013 → 2014B).
- **Criterio:** la CV por estudiante evita que un alumno quede repartido entre entrenamiento y validación, pero no simula una edición nueva. La CV por presentación sí. Tras la primera mirada al test se comprobó que los dos esquemas daban valores parecidos (~0,79): la caída en test no era culpa de la validación, sino de un cambio específico en 2014J (ver D14).

### D08 · Métricas
- **Decisión:** ROC-AUC como métrica principal para elegir el modelo; PR-AUC como secundaria; precisión, recall y lift en el top 20% como métricas de negocio.
- **Por qué no accuracy:** con 40–46% de riesgo y costos de error distintos para cada tipo de error, la accuracy no refleja el uso real del modelo.
- **Por qué AUC como principal:** no depende del umbral ni de la prevalencia, así que es comparable entre la validación (45,8% de riesgo) y el test (40,2%).

### D09 · Supuesto de capacidad: contactar al 20%
- **Decisión:** la regla operativa es contactar al 20% de alumnos con mayor riesgo estimado de **toda la presentación** (los 7 módulos juntos).
- **Naturaleza:** es un **supuesto de negocio**, no un dato. OULAD no tiene información de tutores. En la práctica, la universidad lo ajustaría a su capacidad real.
- **Criterio:**
  - contactar a un alumno tiene un costo (tiempo del tutor), así que hay que priorizar;
  - el 20% es **menor que la tasa de riesgo (40%)**, lo que obliga al modelo a elegir bien entre los alumnos en riesgo; si la capacidad alcanzara para el 40% o más, ordenar bien importaría poco;
  - es un corte simple de comunicar ("el quintil de mayor riesgo").
- **Importante:** la métrica principal (ROC-AUC) **no depende de este supuesto**. El 20% solo afecta a la precisión, el recall y el lift.

### D10 · Baselines
- **Decisión:** dos referencias: una regla sin entrenamiento ("menos clics = más riesgo", AUC 0,661) y una logística con 4 features (AUC 0,754).
- **Criterio:** la regla mide qué se logra sin modelo; la logística simple, cuánto aporta combinar pocas variables.

### D11 · Selección de modelos: el límite estaba en las features
- **Decisión:** comparar todas las familias de modelos vistas en la materia y algunas adicionales: logística L1/L2, árbol de decisión, kNN, Naive Bayes, Random Forest, XGBoost, LightGBM, CatBoost y HistGB. La primera ronda usó CV por estudiante. El gráfico 1 recalcula todos con CV por presentación, salvo CatBoost (0,790 en la primera ronda).
- **Evidencia:** los mejores (logística, Random Forest, XGBoost) empataban en ~0,787. Que modelos capaces de capturar interacciones no le ganaran a uno lineal indica que **el cuello de botella era la información disponible, no el modelo**.
- **Consecuencia:** el esfuerzo se dirigió a buscar features nuevas, no modelos más complejos.

### D12 · Features nuevas descartadas (resultados negativos)
- **Probadas sin mejora** (cambios dentro del ruido, ±0,004):
  - clics por tipo de actividad (foros, quizzes, contenido);
  - clics por semana;
  - regularidad de la actividad (hueco más largo sin actividad, variabilidad diaria);
  - nota de la primera evaluación.
- **Criterio:** a igual rendimiento, se prefiere el modelo más simple.
- **Conclusión:** importa **cuánto y con qué constancia** participa el alumno, no **en qué** tipo de material.

### D13 · Tuning de hiperparámetros
- **Decisión:** búsqueda bayesiana con Optuna (40 intentos) para XGBoost, y grilla de C y penalización para la logística.
- **Evidencia:** el tuning de XGBoost sumó solo +0,0015 de AUC. Optuna eligió configuraciones muy regularizadas: no había estructura compleja escondida.
- **Regla fijada de antemano:** el modelo complejo se adopta solo si supera a la logística por **0,01 o más** de AUC. No la superó, así que en ese momento se eligió la logística.

### D14 · Drift de BBB y features relativas a la cohorte (v1 → v2b)
- **Problema:** la logística v1 bajó de 0,787 en validación a **0,722 en test**.
- **Diagnóstico:** en BBB-2014J, la nota media de las entregas antes del día 28 cayó a **59** (contra ~71 en las ediciones anteriores), pero el riesgo real fue el **más bajo** (35% contra 42–48%). La evaluación probablemente se corrigió con otra escala. El modelo, que aprendió "nota baja = riesgo", marcó a casi todo BBB: 44% de sus alumnos contactados, con una precisión de 41%.
- **Hipótesis descartada:** que la validación fuera optimista por mezclar cohortes. La CV por presentación y la validación hacia adelante daban lo mismo (~0,79).
- **Decisión:** reemplazar las features absolutas de notas y actividad por **features relativas a la cohorte** (z-score y percentil de la nota dentro de cada evaluación; actividad sobre la mediana del curso). Si una evaluación se corrige más duro, todos bajan, pero la posición relativa no cambia.
- **Regla fijada de antemano:** se adopta si en la CV por presentación no empeora más de 0,005. Resultado: 0,784 contra 0,787 (−0,003) → **adoptada**.
- **Resultado en test:** AUC 0,750 y lift 1,82.

### D15 · Puntualidad + HistGB (v3, modelo final)
- **Decisión:** agregar la puntualidad de las entregas (anticipación media y cantidad de entregas tardías) y usar HistGB.
- **Origen:** revisión de la literatura (ver Referencias) y nuevos experimentos.
- **Regla fijada de antemano:** se adopta si mejora **0,005 o más** en la CV por presentación y no empeora en la validación hacia adelante.
- **Evidencia:** CV por presentación 0,792 (contra 0,783 de la v2b) y validación hacia adelante 0,791 (contra 0,783) → **adoptado**. Por separado, la puntualidad (con logística) y HistGB (sin puntualidad) sumaban poco; juntos, +0,01. HistGB aprovecha interacciones de la puntualidad que un modelo lineal no captura.
- **Por qué no el ensamble:** un ensamble logística + HistGB sumaba +0,001 más, a cambio de mucha más complejidad.
- **Resultado en test:** AUC **0,769**, precisión top 20% de 77,9%, lift 1,94.

### D16 · Reproducibilidad del código
- **Decisión:**
  - un módulo compartido (`oulad_features.py`) construye las features para el entrenamiento y para el test, así ambos usan exactamente el mismo código;
  - semillas fijas (`random_state = 42`);
  - las notebooks encuentran solas la carpeta del proyecto, ya sea un clon del repositorio o Google Drive;
  - los CSV no se suben al repositorio, porque `studentVle.csv` (~450 MB) supera el límite de GitHub. El README explica cómo descargarlos.

### D17 · Interpretación: permutación + SHAP
- **Decisión:** usar la importancia por permutación para saber **qué** variables importan, y SHAP para saber **hacia dónde** empujan.
- **Detalle técnico:** `TreeExplainer` de SHAP **daba valores incorrectos** con este modelo: no sumaban a la predicción, por las variables categóricas de HistGB. Se usó `PermutationExplainer`, que sí cumple la aditividad (control ≈ 1e-14).
- **Muestra:** 500 alumnos. Se verificó con 1.000 y los cambios fueron de milésimas, así que se usa 500 para reducir el tiempo de ejecución.
- **Por qué los dos rankings difieren:** miden cosas distintas. Una variable puede mover mucho las predicciones (SHAP) sin afectar tanto el ordenamiento (permutación). Por ejemplo, el nivel educativo previo es 1.º en SHAP y 5.º en permutación.

### D18 · Versión de scikit-learn no fijada
- **Decisión del autor:** no fijar la versión, para poder observar cómo cambian los resultados con versiones nuevas.
- **Consecuencia:** entre versiones, HistGB puede variar en el tercer decimal (por ejemplo, 1.422 contra 1.428 aciertos en el top 20%, con el mismo AUC). La versión usada queda registrada en `modelo/metadata_modelo.json`.

### D19 · No usar modelos de lenguaje (BERT, RoBERTa)
- **Criterio:** OULAD no tiene texto libre, así que no hay señal que un modelo de lenguaje pueda aprovechar. En datos tabulares, el boosting es el estado del arte.
- **Mejora posible:** si existieran mensajes de foro o notas de tutores, podrían aportar señal.

---

## 3. Uso del conjunto de test (transparencia)

El test (2014J) se usó para **tomar decisiones** en tres momentos:

| Mirada | Qué se evaluó | Resultado | Cómo se decidió el modelo |
|---|---|---|---|
| 1.ª | v1 (logística, features absolutas) | AUC 0,722 | Con validación cruzada, antes de mirar |
| 2.ª | v2b (features relativas) | AUC 0,750 | **Diseñada después de ver la 1.ª mirada**; elegida con una regla fijada en CV |
| 3.ª | v3 (HistGB + puntualidad) | AUC 0,769 | Elegida con CV por presentación **antes** de mirar el test |

Después se volvió a correr el test solo para **reproducir** resultados ya informados e **interpretar** el modelo final (importancia de variables, SHAP, equidad, intervalo de confianza). Ninguno de esos usos cambió el modelo.

**Implicancia:** el 0,769 es una estimación algo menos "limpia" que si el test se hubiera mirado una sola vez. Por eso se informan las tres versiones y se complementa con el backtesting (2013 → 2014B: 0,791), que no usa 2014J.

---

## 4. Limitaciones conocidas

1. **Disponibilidad de las notas.** OULAD no registra cuándo se publican las notas, así que el modelo supone que una nota de una entrega anterior al día 28 ya estaba disponible ese día. **Sin ninguna variable de notas, el AUC en test baja de 0,769 a 0,754**: el modelo sigue siendo útil.
2. **Cambios en el nivel base de riesgo.** En BBB-2014J el riesgo real bajó a 35% (contra 42–48% en ediciones anteriores). Eso no es observable al día 28. En producción habría que monitorear y recalibrar el modelo con cada edición.
3. **Equidad por género.** Las mujeres tienen menor recall (30,2% contra 44,4%) y menor AUC (0,726 contra 0,796). Su riesgo real es algo menor (37,9% contra 41,9%), pero eso no explica toda la diferencia. Puede influir la distribución de géneros entre módulos (no verificado).
4. **Cursos sin evaluaciones tempranas.** En GGG no vence ninguna evaluación antes del día 28. Es el módulo con peor transferencia (AUC 0,660 cuando no se usa en el entrenamiento, contra una mediana de 0,776).
5. **Grupos chicos.** Mayores de 55 años (87), sin título formal (67) y con posgrado (110) tienen muy pocos casos para conclusiones confiables.
6. **Exclusión basada en el resultado.** Los 93 *Withdrawn* sin fecha de baja (D03).
7. **Datos de 2013–2014 y de una sola institución**, del Reino Unido. La transferencia a otros contextos no está demostrada.

---

## 5. Cifras clave

| Concepto | Valor |
|---|---|
| Población total | 27.427 filas |
| Train (2013B, 2013J, 2014B) | 18.303 filas, 45,8% de riesgo |
| Test (2014J) | 9.124 filas, 40,2% de riesgo |
| Baseline (regla de clics), CV por presentación | 0,661 |
| Mejores modelos con features absolutas | ~0,787 |
| Modelo final, CV por presentación | 0,792 |
| Modelo final, validación hacia adelante (2013 → 2014B) | 0,791 |
| **Modelo final en test: ROC-AUC (IC 95%)** | **0,769 (0,759–0,779)** |
| PR-AUC | 0,717 |
| Precisión / recall / lift top 20% | 77,9% / 38,8% / 1,94 |
| Transferencia a un módulo no visto (rango; mediana) | 0,660–0,832; 0,776 |
| Referencia publicada con el mismo diseño (validación temporal) | 0,747 (Random Forest) |

---

## 6. Referencias

Kuzilek, J., Hlosta, M., & Zdrahal, Z. (2017). Open University Learning Analytics dataset. *Scientific Data, 4*, 170171. https://doi.org/10.1038/sdata.2017.171

[Autores a completar] (2026). [Título a completar]. *Frontiers in Education*. https://doi.org/10.3389/feduc.2026.1917092 — Estudio con el mismo diseño (predicción al día 28). Se usa como referencia de comparación. La comparación no es exacta: entrena con 2013 y evalúa en todas las presentaciones de 2014, mientras que este trabajo evalúa solo en 2014J.
