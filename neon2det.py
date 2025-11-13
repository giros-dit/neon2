import numpy as np

def neon2det(f, grad_f, x0, L, L2, delta, p, C1=1.0):
    """
    Implementación del Algorithm 3 - Neon2det (versión determinista).

  
    """
    #tamaño del vector x0: necesitamos un vector y0 de la misma longitud que x0
    d = len(x0)

    #  Número de iteraciones
    T = int(np.ceil(C1**2 * np.log(d / p) * np.sqrt(L / delta)))

    #  Magnitud inicial σ y radio r
    sigma = (d / p)**(-2 * C1) * (delta / (T**4 * L2))
    r = (d / p) * C1 * sigma

    #  Inicialización
    xi = np.random.normal(0, sigma, size=d)  # epsilon
    x1 = x0 + xi
    y_prev = np.zeros_like(x0)
    y_act = xi

    #  Bucle principal 
    for t in range(T):
        My = -(1 / L) * (grad_f(x0 + y_act) - grad_f(x0)) \
             + (1 - (3 * delta) / (4 * L)) * y_act
        y_next = 2 * My - y_prev
        #  Actualización de posición auxiliar
        x_next = x0 + y_next - My
        #  Condición de detección de curvatura negativa
        if np.linalg.norm(x_next - x0) >= r:
            v = (x_next - x0) / np.linalg.norm(x_next - x0)
            return v  # dirección de curvatura negativa detectada
        # Avanzar en la secuencia
        y_prev = y_act
        y_act = y_next
    #  Si no se detecta curvatura negativa
    return None

   