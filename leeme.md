# UIII Act 7 predicción con aprendizaje supervisado ML 
# Actividad: Predicción con Aprendizaje Supervisado (Regresión Lineal)
**Alumno:** Arath Valenzuela  
**Número de Control:** 0148  
**Número de Lista:** 55 (Tiempo de procesamiento de imagen a partir de la Resolución)

## Paso a paso y resultados obtenidos

1. **Importación de librerías:** Se cargaron `numpy`, `pandas`, `matplotlib`, `seaborn` y `scikit-learn` para el manejo de datos, graficación y entrenamiento del modelo de regresión lineal.
![alt text](image.png)

2. **Generación del dataset:** Se simularon 20 imágenes con resoluciones aleatorias entre 2 y 50 Megapíxeles (`X`) y sus respectivos tiempos de procesamiento en milisegundos (`y`).
![alt text](image-2.png)

3. **División de datos:** Se dividió el conjunto de datos en 80% para entrenamiento (16 registros) y 20% para prueba (4 registros).

4. **Entrenamiento del modelo:** Se ajustó el modelo `LinearRegression` encontrando la relación lineal entre la resolución y el tiempo de procesamiento.

5. **Evaluación del modelo:** 
   - **Error Cuadrático Medio (MSE):** `[Pega aquí el valor de MSE que te salió en consola]`
   - **Coeficiente de determinación ($R^2$):** `[Pega aquí el valor de R² que te salió en consola]`
   - **Fórmula aprendida:** `[Pega aquí la fórmula impresa en consola]`
![alt text](image-3.png)

6. **Predicción de caso nuevo:** Al evaluar una imagen nueva con una resolución de **24 MP**, el modelo predijo un tiempo de procesamiento de **`[Pega aquí los ms predichos]` ms**.
![alt text](image-4.png)

7. **Visualización:** Se generó una gráfica de dispersión mostrando los datos de entrenamiento, los datos de prueba, la línea de regresión aprendida y el punto correspondiente a la nueva predicción.
![alt text](image-1.png)

8. Terminal
![alt text](image-5.png)