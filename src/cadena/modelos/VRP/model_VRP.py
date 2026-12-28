import numpy as np
import pandas as pd
from pulp import *
import cuopt
import cudf
import time
import math
from cuopt import routing


#################################################################################################
# MODELO DE VRP -> MATHEURISTICA CPU + GPU
# Autor: Carlos Izquierdo Hernández - 23622 - 4º GIO
# Tutor: Miguel Ortega Mier
# Fecha: 01/01/2027
##################################################################################################

# DATOS / INSTANCIAS
datos=pd.read_csv("Data/X_csv/X-n837-k142.csv", sep=';')
nodos=len(datos)-1
n_vehiculos = 142
capacidad=44
locations=list(range(len(datos)))

def calcular_distancia(a,b):
    dist=math.sqrt((a[0]-b[0])**2+(a[1]-b[1])**2)
    return dist


####DATOS########
#Vehiculos
vehicles=list(range(n_vehiculos))
vehicles=cudf.Series(vehicles, dtype='int32')
#Capacidad
capacities=cudf.Series([capacidad]*len(vehicles), dtype='int32')
#Demanda
demand_vector=datos.loc[:,"Demanda"]
demand_vector=cudf.Series(demand_vector.astype('int32'))
#Matriz de costes
cost_matrix=np.zeros((len(locations), len(locations)))
for i in locations:
    for j in locations:
        punto_a=(datos.loc[i,"X"], datos.loc[i,"Y"])
        punto_b=(datos.loc[j,"X"], datos.loc[j,"Y"])
        distancia=calcular_distancia(punto_a, punto_b)
        cost_matrix[i][j]=distancia
# Columnas iniciales mínimas 
columnas = [{"nodos": [i], "coste": float(2 * cost_matrix[0, i])} for i in range(1, nodos + 1)]
cost_matrix=cudf.DataFrame(cost_matrix)
# Premios iniciales uniformes altos para la primera llamada a cuOpt
pi=cudf.Series([0.0] + [1e5] * nodos, dtype=np.float32)
mu = 0.0

# SUBPROBLEMA -> SOLVER GPU: NVIDIA CUOPT
"""Construye y resuelve el subproblema en GPU usando NVIDIA cuOpt.Los precios sombra pi_i se pasan como premios (prizes) para incentivar
    que cuOpt agrupe tareas de alto coste marginal en rutas eficientes"""

#######MODELO###########
inicio_total=time.time()
rutas_iniciales=[]  # Solución completa de la primera llamada a cuOpt (arranque del MILP)

for it in range(50):
    data_model=routing.DataModel(len(locations),len(vehicles))
    data_model.add_cost_matrix(cost_matrix)
    data_model.add_capacity_dimension("demand", demand_vector, capacities)
    data_model.set_order_prizes(pi.clip(lower=0.0))
    # Dual de flota (mu <= 0) como coste fijo por vehículo: cuOpt optimiza así el coste reducido
    data_model.set_vehicle_fixed_costs(cudf.Series([max(0.0, -mu)]*len(vehicles), dtype='float32'))

    inicio=time.time()
    settings = routing.SolverSettings()
    settings.set_verbose_mode(False)
    settings.set_time_limit(5)
    cuopt_solution = routing.Solve(data_model, settings)
    if cuopt_solution.get_status() != 0:
        print(f"Iter {it+1:02d} | cuOpt sin solución válida: {cuopt_solution.get_message()}")
        break

    datos_rutas=cuopt_solution.get_route().to_pandas()
    pi_np=pi.to_numpy()
    nuevas=0
    for camion, tabla_camion in datos_rutas.groupby("truck_id"):
        # 1. Sacar solo los clientes de este camión (ignorando el depósito 0)
        ruta = []
        for nodo in tabla_camion["location"]:
            if nodo != 0:
                ruta.append(int(nodo))

        if len(ruta) == 0:
            continue

        if it == 0:
            rutas_iniciales.append(ruta)

        # 2. Calcular el coste de ida, recorrido entre clientes y vuelta al depósito
        secuencia = [0] + ruta + [0]
        coste_ruta = 0.0
        for k in range(len(secuencia) - 1):
            origen = secuencia[k]
            destino = secuencia[k + 1]
            coste_ruta += float(cost_matrix.iloc[origen, destino])

        # 3. Calcular coste reducido: coste - suma(premios) - dual_flota
        suma_premios = float(sum(pi_np[ruta]))
        coste_reducido = coste_ruta - suma_premios - mu

        # 4. Guardar si mejora (coste reducido < 0) y no está repetida
        ya_existe = any(c["nodos"] == ruta for c in columnas)
        if (it == 0 or coste_reducido < -1e-4) and not ya_existe:
            columnas.append({"nodos": ruta, "coste": coste_ruta})
            nuevas += 1
    
    # PROBLEMA MAESTRO -> SOLVER CPU: (HIGHS, GUROBI,CBC)
    """Bucle principal de la Matheurística CPU (PuLP)"""

    #Modelo
    model=LpProblem("Maestro",LpMinimize)

    # Variables
    lambd = [LpVariable(f"l_{r}", lowBound=0) for r in range(len(columnas))]
    exceso = LpVariable("exceso", lowBound=0)

    #Función Objetivo
    model += lpSum(c["coste"] * lambd[r] for r, c in enumerate(columnas)) + 1e6 * exceso

    #Restricciones
    for i in range(1, nodos + 1):
        model += lpSum(lambd[r] for r, c in enumerate(columnas) if i in c["nodos"]) >= 1, f"c_{i}"
   
    model += lpSum(lambd) - exceso <= n_vehiculos, "flota"

    #Resolver
    model.solve(GUROBI(msg=False))
    if model.status != LpStatusOptimal:
        raise RuntimeError(f"Maestro no óptimo: {LpStatus[model.status]}")

    # Actualizar precios sombra para la siguiente vuelta
    nuevos_pi = [0.0] + [model.constraints[f"c_{i}"].pi for i in range(1, nodos + 1)]
    pi = cudf.Series(nuevos_pi, dtype=np.float32)
    mu = model.constraints["flota"].pi

    print(f"Iter {it+1:02d} | Nuevas: {nuevas:3d} | Obj LP: {value(model.objective):10.2f}")
    if it > 0 and nuevas == 0:
        break

# PROBLEMA ENTERO FINAL (MILP)-> SOLVER CPU: (HIGHS, GUROBI,CBC)

#Modelo
milp = LpProblem("MILP_Final", LpMinimize)

#Variable
y = [LpVariable(f"y_{r}", cat=LpBinary) for r in range(len(columnas))]

#Función Objetivo
milp += lpSum(c["coste"] * y[r] for r, c in enumerate(columnas))

#Restricciones
for i in range(1, nodos + 1):
    milp += lpSum(y[r] for r, c in enumerate(columnas) if i in c["nodos"]) >= 1

milp += lpSum(y) <= n_vehiculos

#Resolver y mostrar
# Arranque en caliente: con flota tan ajustada, a Gurobi le cuesta hallar una primera solución
for r, c in enumerate(columnas):
    y[r].setInitialValue(1 if c["nodos"] in rutas_iniciales else 0)
milp.solve(GUROBI(msg=False, timeLimit=300, warmStart=True))
# Con límite de tiempo puede haber solución factible sin óptimo demostrado
if milp.solverModel.SolCount == 0:
    raise RuntimeError(f"MILP sin solución factible: {LpStatus[milp.status]}")
print(f"\nEstado MILP: {LpStatus[milp.status]} | Gap: {milp.solverModel.MIPGap:.4%} | Columnas: {len(columnas)}")

rutas_finales = [columnas[r] for r in range(len(columnas)) if value(y[r]) > 0.5]
print(f"\nTiempo total: {time.time() - inicio_total:.2f}s | Coste Final MILP: {value(milp.objective):.2f} | Rutas usadas: {len(rutas_finales)}/{n_vehiculos}")