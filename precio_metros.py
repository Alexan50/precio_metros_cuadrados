import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense



import numpy as np

# Tamaño de la casa (en metros cuadrados)
x_train = np.array([
    50, 100, 150, 200, 250, 300, 350, 400, 450, 500,
    550, 600, 650, 700, 750, 800, 850, 900, 950, 1000,
    1050, 1100, 1150, 1200, 1250, 1300, 1350, 1400, 1450, 1500,
    1550, 1600, 1650, 1700, 1750, 1800, 1850, 1900, 1950, 2000,
    2050, 2100, 2150, 2200, 2250, 2300, 2350, 2400, 2450, 2500
], dtype=float)

# Precio en miles de $
y_train = np.array([
    85, 130, 175, 220, 270, 320, 370, 420, 470, 520,
    570, 620, 670, 720, 770, 820, 870, 920, 970, 1020,
    1070, 1120, 1170, 1220, 1270, 1320, 1370, 1420, 1470, 1520,
    1570, 1620, 1670, 1720, 1770, 1820, 1870, 1920, 1970, 2020,
    2070, 2120, 2170, 2220, 2270, 2320, 2370, 2420, 2470, 2520
], dtype=float)

# Verificación
print(f"Tamaño de x_train: {len(x_train)}")
print(f"Tamaño de y_train: {len(y_train)}")


# Crear el modelo
model = Sequential([
    Dense(10, activation='relu', input_shape=[1]),
    Dense(1)
])

# Compilar el modelo
model.compile(optimizer='adam', loss='mse', metrics=['mae'])


# Entrenar el modelo
history = model.fit(x_train, y_train, epochs=200, verbose=0)
print("Entrenamiento completado.")


# Bucle interactivo para predicciones manuales
while True:
    entrada = input("Ingresa el tamaño en metros cuadrados (o 'salir' para terminar): ")
    if entrada.lower() == 'salir':
        break
    try:
        tamaño = float(entrada)
        # Preparar el input como array para el modelo
        x_prueba = np.array([tamaño])
        # Predecir
        y_pred = model.predict(x_prueba)
        print(f"Tamaño: {tamaño} m² -> Precio estimado: {y_pred[0][0]:.2f} mil USD")
    except ValueError:
        print("Por favor, ingresa un número válido.")