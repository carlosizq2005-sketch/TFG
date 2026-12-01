import numpy as np
import pandas as pd
import pulp
from cuopt import routing

#################################################################################################
# MODELO DE VRP -> MATHEURISTICA CPU + GPU
# Autor: Carlos Izquierdo Hernández - 23622 - 4º GIO
# Tutor: Miguel Ortega Mier
# Fecha: 01/01/2027
##################################################################################################

# DATOS / INSTANCIAS



# SUBPROBLEMA -> SOLVER GPU: NVIDIA CUOPT
"""Construye y resuelve el subproblema en GPU usando NVIDIA cuOpt.Los precios sombra pi_i se pasan como premios (prizes) para incentivar
    que cuOpt agrupe tareas de alto coste marginal en rutas eficientes"""




# PROBLEMA MAESTRO -> SOLVER CPU: (HIGHS, GUROBI,CBC)
"""Bucle principal de la Matheurística CPU (PuLP)"""


    # Paso 1: CONSTRUIR Y RESOLVER EL PROBLEMA MAESTRO RESTRINGIDO (LP)


    # PASO 2: RESOLVER EL SUBPROLEMA EN GPU


    # PASO 3: CRITERIO DE PARADA


# PROBLEMA ENTERO FINAL (MILP)-> SOLVER CPU: (HIGHS, GUROBI,CBC)