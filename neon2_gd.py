import numpy as np
from neon2det import neon2det 

def neon2_gd(f, grad_f, x0, L, L2, delta, eps, p, delta_f):
    """
    Implementación del algoritmo Neon2+GD (Algorithm 5 del paper).
    """

    #  Número máximo de iteraciones (cota teórica)
    K = int(np.ceil((L2**2 * delta_f / delta**3) + (L * delta_f / eps**2)))

    x = x0.copy()

    for t in range(K):
        grad = grad_f(x)
        grad_norm = np.linalg.norm(grad)

        x_half = x - (1 / L) * grad

        if grad_norm >= eps / 2:
            x = x_half

        #  Si el gradiente es pequeño → posible punto de silla
        else:
            # Llamada al detector de curvatura negativa
            v = neon2det(f, grad_f, x, L, L2, delta, p / (2 * K))

            # Si no hay curvatura negativa: mínimo local aproximado
            if v is None:
                print(f"Convergencia alcanzada en iteración {t}")
                return x

            # Si hay curvatura negativa, moverse en esa dirección
            else:
                x = x + (delta / L2) * v

    print("Fin del bucle sin converger (probabilidad ≤ p)")
    return x


