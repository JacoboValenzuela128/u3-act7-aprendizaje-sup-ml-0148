# =====================================================
# EJEMPLO 55: Predicción de TIEMPO DE PROCESAMIENTO a partir de RESOLUCIÓN
# Aprendizaje Supervisado - Regresión Lineal
# =====================================================

# 1️⃣ IMPORTAR LIBRERÍAS
# Arath Valenzuela NC:0148
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# 2️⃣ CREAR LOS DATOS (simulamos 20 imágenes con distintas resoluciones)
# Resoluciones en Megapíxeles (entre 2 MP y 50 MP)
np.random.seed(42)  # Para que los resultados sean siempre iguales
resoluciones = np.random.uniform(2.0, 50.0, 20)

# Tiempos de procesamiento generados con una fórmula + ruido realista (en milisegundos)
# Fórmula base: tiempo ≈ 15 + 4.5 * resolucion
tiempos = 15 + 4.5 * resoluciones + np.random.normal(0, 8, 20)

# Crear tabla (DataFrame)
datos = pd.DataFrame({
    'Resolucion_MP': resoluciones,
    'Tiempo_ms': tiempos
})

print("📊 Primeros 5 datos: (Arath Valenzuela NC:0148)")
print(datos.head())

# 3️⃣ SEPARAR EN "ENTRENAMIENTO" Y "PRUEBA"
# X = entrada (resolución), y = salida (tiempo de procesamiento)
X = datos[['Resolucion_MP']]   # debe ser matriz (con doble corchete)
y = datos['Tiempo_ms']         # vector

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
# test_size=0.2 → 80% para entrenar, 20% para probar

# 4️⃣ ENTRENAR EL MODELO
modelo = LinearRegression()
modelo.fit(X_train, y_train)   # ¡Aquí el modelo "aprende"!

# 5️⃣ HACER PREDICCIONES
predicciones = modelo.predict(X_test)

# 6️⃣ EVALUAR EL MODELO
mse = mean_squared_error(y_test, predicciones)
r2 = r2_score(y_test, predicciones)

print(f"\n🎯 Error cuadrático medio (MSE): {mse:.2f}")
print(f"📈 R² (qué tan bien ajusta, 1 es perfecto): {r2:.3f}")
print(f"📐 Fórmula aprendida: Tiempo = {modelo.intercept_:.2f} + {modelo.coef_[0]:.2f} * Resolución (Arath Valenzuela NC:0148)")

# 7️⃣ PREDECIR UN CASO NUEVO
nueva_resolucion = np.array([[24.0]])  # imagen de 24 Megapíxeles
tiempo_predicho = modelo.predict(nueva_resolucion)
print(f"\n🖼️ Para una imagen de 24 MP, el tiempo de procesamiento predicho es: {tiempo_predicho[0]:.2f} ms (Arath Valenzuela NC:0148)")

# 8️⃣ VISUALIZAR RESULTADOS
plt.figure(figsize=(10, 6))
sns.set_theme(style="whitegrid")

# Puntos de entrenamiento (azul) y prueba (rojo)
sns.scatterplot(x=X_train['Resolucion_MP'], y=y_train,
                color='blue', s=80, label='Entrenamiento')
sns.scatterplot(x=X_test['Resolucion_MP'], y=y_test,
                color='red', s=80, label='Prueba', marker='X')

# Línea de regresión
x_linea = np.linspace(2.0, 50.0, 100).reshape(-1, 1)
y_linea = modelo.predict(x_linea)
plt.plot(x_linea, y_linea, color='green', linewidth=2, label='Línea del modelo')

# Punto de la predicción nueva
plt.scatter(24.0, tiempo_predicho, color='orange',
            s=150, marker='*', zorder=5, label='Nueva predicción (24 MP)')

plt.title('⏱️ Predicción de Tiempo de Procesamiento a partir de Resolución (Arath Valenzuela NC:0148)', fontsize=14, fontweight='bold')
plt.xlabel('Resolución (Megapíxeles)')
plt.ylabel('Tiempo de Procesamiento (ms)')
plt.legend()
plt.tight_layout()
plt.show()

print("\n Practica realizada por Arath Valenzuela, NC:0148")