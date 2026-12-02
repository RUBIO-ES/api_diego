import joblib
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error

X = np.array([1, 2, 3, 4, 5, 6, 7, 8]).reshape(-1, 1)
y = np.array([18, 16, 15, 13, 11, 10, 8, 7])

modelo = LinearRegression().fit(X, y)
y_pred = modelo.predict(X)

metricas = {
    "pendiente": float(modelo.coef_[0]),
    "intercepto": float(modelo.intercept_),
    "r2": float(r2_score(y, y_pred)),
    "mae": float(mean_absolute_error(y, y_pred)),
}

joblib.dump({"modelo": modelo, "metricas": metricas}, "modelo_bateria.pkl")

print(metricas)
print("Predicción para 9 horas:", modelo.predict([[9]])[0])