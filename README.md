# Predicción de contratación de productos financieros

### Lead Scoring predictivo mediante Machine Learning y agentes de IA

Proyecto end-to-end de Data Science orientado a identificar clientes con mayor propensión a contratar fondos de inversión, mediante modelos de Machine Learning y una metodología de desarrollo asistida por 12 agentes de IA especializados.

El proyecto abarca desde la adquisición y preparación de los datos hasta la puesta en producción del modelo predictivo mediante una API REST y una aplicación interactiva desplegadas en la nube.

## Demo del proyecto

- [Aplicación interactiva — Streamlit](https://lead-scoring-app-l0pk.onrender.com/)
- [API REST — Documentación Swagger](https://lead-scoring-api-oz7x.onrender.com/docs)

> Los servicios están desplegados en instancias gratuitas de Render. La primera consulta puede experimentar cierta latencia debido al arranque de los servicios.

---

## 1. Contexto y objetivo de negocio

En las campañas de comercialización de productos financieros, identificar qué clientes presentan una mayor probabilidad de contratación permite orientar los recursos comerciales hacia las oportunidades con mayor potencial.

El proyecto aborda este problema mediante un sistema de Lead Scoring predictivo que asigna a cada cliente una puntuación de propensión a la contratación a partir de sus características sociodemográficas, financieras, económicas y del histórico de interacciones comerciales.

### Aplicaciones de negocio

- Priorización de oportunidades comerciales.
- Segmentación de clientes según su propensión a contratar.
- Optimización de campañas comerciales.
- Apoyo a la toma de decisiones basada en datos.
- Asignación eficiente de recursos comerciales.

## 2. Desarrollo asistido por agentes de IA

El principal elemento diferencial del proyecto es el diseño de una arquitectura de desarrollo basada en 12 agentes de IA especializados, configurados mediante GitHub Copilot y organizados según las distintas fases del ciclo de vida de un proyecto de Machine Learning.

Cada agente dispone de un rol específico, instrucciones de trabajo, herramientas, restricciones, criterios de validación y entregables definidos.

Este enfoque permite estructurar el desarrollo más allá de la asistencia puntual en la generación de código, estableciendo una metodología de trabajo modular y supervisada.

<img width="1672" height="941" alt="Flujo de agentes de IA-1" src="https://github.com/user-attachments/assets/f2bb1356-8bec-4ee3-938c-644a567be8ba" />


### Arquitectura de agentes

| Agente | Especialización | Responsabilidad |
|---|---|---|
| A01 | Importador de datos | Adquisición, integración y partición de datos. |
| A02 | Calidad de datos | Diagnóstico, limpieza y validación de datos. |
| A03 | EDA | Análisis exploratorio y visualización. |
| A04 | Preparador de datos | Diseño y aplicación de transformaciones. |
| A05 | Seleccionador de variables | Evaluación y selección de características. |
| A06 | Balanceador de clases | Comparación de estrategias de balanceo. |
| A07 | Modelizador | Comparación de algoritmos y optimización de hiperparámetros. |
| A08 | Preproducción y limpieza | Consolidación del flujo analítico y preparación para producción. |
| A09 | Preproducción de código | Construcción del pipeline y scripts de producción. |
| A10 | Batch Deploy | Preparación de procesos de scoring por lotes. |
| A11 | API Deployer | Desarrollo y preparación del despliegue de la API. |
| A12 | Streamlit App Builder | Desarrollo de la interfaz de usuario y conexión con la API. |

### Flujo de trabajo

El diseño de los agentes se organiza en cuatro grandes bloques:

**Adquisición y comprensión de datos**

A01 → A02 → A03

**Preparación de datos y modelización**

A04 → A05 → A06 → A07

**Preproducción e industrialización**

A08 → A09

**Despliegue**

- Procesamiento batch: A10.
- Inferencia online: A11 → A12.

### Gestión del contexto entre agentes

El diseño incorpora un mecanismo de contexto compartido mediante `copilot-instructions.md`, que permite registrar información relevante sobre el estado del proyecto, rutas de archivos, datasets y decisiones técnicas.

Los agentes disponen de entregables definidos que sirven como referencia para las fases posteriores:

- Datasets intermedios.
- Notebooks de análisis y modelización.
- Informes técnicos.
- Configuraciones de modelos.
- Manifiestos de preproducción.
- Scripts y artefactos de producción.

### Human-in-the-loop

La metodología contempla la intervención humana en las decisiones relevantes del proyecto:

- Validación de estrategias de integración y limpieza.
- Aprobación de transformaciones.
- Selección de características.
- Evaluación de estrategias de balanceo.
- Definición de criterios de modelización.
- Validación de operaciones de despliegue.

Los agentes actúan como asistentes especializados dentro del proceso de desarrollo, manteniendo la supervisión y el criterio técnico humano.

La inferencia en producción se realiza mediante Machine Learning tradicional, sin dependencia de modelos de lenguaje.

## 3. Dataset

El conjunto de datos contiene información relacionada con clientes y campañas de comercialización de productos financieros.

| Característica | Valor |
|---|---:|
| Observaciones originales | 41.188 |
| Variables originales | 18 |
| Registros de entrenamiento | 28.831 |
| Registros reservados para validación | 12.357 |
| Clase positiva en entrenamiento | 11,15 % |
| Clase negativa en entrenamiento | 88,85 % |

La variable objetivo, `contrata_fondos`, identifica si el cliente ha contratado el producto financiero.

Las variables predictoras incluyen información demográfica, situación laboral, formación, productos financieros, histórico de contactos comerciales e indicadores económicos.

## 4. Metodología de Machine Learning

### Calidad y análisis exploratorio

- Revisión de tipos de datos y valores ausentes.
- Identificación de duplicados y categorías poco frecuentes.
- Validación de rangos y consistencia.
- Análisis de distribuciones y relaciones entre variables.
- Identificación de posibles problemas de calidad.

### Preparación de datos y Feature Engineering

Evaluación de diferentes técnicas de transformación:

- One Hot Encoding.
- Ordinal Encoding.
- Target Encoding.
- StandardScaler.
- MinMaxScaler.
- Imputación de valores ausentes.

### Feature Selection

Comparación y combinación de técnicas de selección de características:

- Recursive Feature Elimination with Cross-Validation (RFECV).
- Regularización L1.
- Mutual Information.
- Permutation Importance.
- Análisis de correlaciones y redundancia.

En la fase analítica se redujo el conjunto de características transformadas de 65 a 28, una reducción aproximada del 57 %.

### Tratamiento del desbalanceo

Dada la distribución de la variable objetivo, se evaluaron diferentes estrategias de balanceo utilizando Logistic Regression como modelo de referencia.

| Estrategia | ROC AUC |
|---|---:|
| Sin balanceo | 0,779 |
| RandomUnderSampler | 0,777 |
| RandomOverSampler | 0,779 |
| SMOTETomek | 0,776 |

Los experimentos no mostraron mejoras relevantes en ROC AUC, por lo que se decidió continuar sin aplicar técnicas de remuestreo.

### Modelización predictiva

Se evaluaron diferentes algoritmos de clasificación:

- Logistic Regression.
- Random Forest.
- HistGradientBoosting.
- XGBoost.

La fase de modelización incluyó búsqueda de hiperparámetros mediante `RandomizedSearchCV` y validación cruzada estratificada, utilizando ROC AUC como métrica principal.

## 5. Resultados de modelización

| Modelo | ROC AUC (CV) |
|---|---:|
| Random Forest | 0,802 |
| HistGradientBoosting | 0,802 |
| XGBoost | 0,802 |
| Logistic Regression | 0,796 |

Los resultados registrados durante la fase experimental muestran un rendimiento similar entre los principales modelos basados en árboles.

Estas métricas corresponden a la validación cruzada de la fase analítica. No representan una evaluación independiente del artefacto final desplegado y deben interpretarse considerando las limitaciones del preprocesamiento aplicado antes de la validación cruzada.

## 6. Arquitectura de producción

La solución desplegada separa la interfaz de usuario, el servicio de inferencia y el pipeline de Machine Learning.

<img width="1672" height="941" alt="Arquitectura de producción con Streamlit-2" src="https://github.com/user-attachments/assets/a52cdf80-0b3c-44af-92ea-94ab45a4f9b1" />


**Streamlit — Frontend**

Interfaz interactiva que permite introducir las características del cliente, realizar solicitudes a la API y visualizar el score de contratación.

↓

**FastAPI — Backend**

Servicio REST encargado de recibir y validar los datos de entrada, ejecutar el pipeline predictivo y devolver el resultado en formato JSON.

↓

**Machine Learning Pipeline**

Artefacto serializado que integra el procesamiento necesario para realizar la inferencia.

### Componentes de la solución

| Componente | Tecnología |
|---|---|
| Interfaz de usuario | Streamlit |
| Visualización del scoring | Plotly |
| API REST | FastAPI |
| Validación de datos | Pydantic |
| Servidor ASGI | Uvicorn |
| Pipeline predictivo | Scikit-learn |
| Comunicación | HTTP / JSON |
| Infraestructura cloud | Render |
| Control de versiones | Git y GitHub |

### Endpoints principales

| Método | Endpoint | Funcionalidad |
|---|---|---|
| GET | `/health` | Comprobación de disponibilidad del servicio. |
| POST | `/predict` | Cálculo del score de contratación. |
| GET | `/docs` | Documentación interactiva de la API. |

La API admite solicitudes con múltiples registros, facilitando su integración con otras aplicaciones y sistemas de información.

## 7. Deployment y validación funcional

La aplicación y la API están desplegadas como servicios independientes en Render, conectados a un repositorio privado de GitHub.

La validación funcional incluyó:

- Comprobación del entorno Python y sus dependencias.
- Carga del artefacto de Machine Learning.
- Ejecución de inferencias mediante FastAPI.
- Comunicación entre Streamlit y la API REST.
- Despliegue de los servicios en la nube.
- Comparación de resultados entre el entorno local y producción.

Para el registro de prueba utilizado, la API devolvió exactamente el mismo score de contratación en ambos entornos.

<img width="1857" height="831" alt="image" src="https://github.com/user-attachments/assets/83a8793a-d498-4043-8452-4c3b0b33aea8" />


| Entorno | Score |
|---|---:|
| Local | 4,3073 % |
| Render | 4,3073 % |

Esta comprobación verifica la consistencia funcional de la inferencia para el registro evaluado.

## 8. Stack tecnológico

**Data Science y Machine Learning**

Python · Pandas · NumPy · Scikit-learn · XGBoost · Imbalanced-learn · Category Encoders

**Análisis y visualización**

Jupyter Notebook · Matplotlib · Seaborn · Plotly

**Inteligencia Artificial**

GitHub Copilot · AI Agents · Prompt Engineering · Context Management · Human-in-the-loop

**Desarrollo y deployment**

FastAPI · Streamlit · Pydantic · Uvicorn · Render · Git · GitHub · Conda

## 9. Competencias aplicadas

- Desarrollo end-to-end de proyectos de Data Science.
- Modelización predictiva orientada a negocio.
- Diseño de agentes de IA especializados.
- Ingeniería de instrucciones y gestión del contexto.
- Desarrollo asistido por Inteligencia Artificial.
- Preparación y selección de características.
- Evaluación de modelos de Machine Learning.
- Industrialización de modelos predictivos.
- Desarrollo e integración de APIs REST.
- Desarrollo de aplicaciones de datos.
- Despliegue de soluciones en entornos cloud.

## 10. Alcance del repositorio

Este repositorio forma parte de mi portfolio profesional y tiene como objetivo documentar la metodología, arquitectura, tecnologías y resultados del proyecto.

El código fuente, las definiciones completas de los agentes, los datos y los artefactos de Machine Learning se mantienen en un repositorio privado.

La aplicación desplegada está disponible públicamente como demostración funcional de la solución.

---

**Jorge Arias — Data Science & Machine Learning**

[Perfil de GitHub](https://github.com/jorgeariasm)
