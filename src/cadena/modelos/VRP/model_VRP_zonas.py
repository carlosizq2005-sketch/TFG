import numpy as np
import pandas as pd
from pulp import *
import cudf
import time
import math
import os
import sys
from cuopt import routing


#################################################################################################
# MODELO DE VRP -> GENERACIÓN DE COLUMNAS CPU + GPU, CON EL SUBPROBLEMA DIVIDIDO EN ZONAS
# Autor: Carlos Izquierdo Hernández - 23622 - 4º GIO
# Tutor: Miguel Ortega Mier
##################################################################################################

# PARÁMETROS
instancia=sys.argv[1] if len(sys.argv) > 1 else "Data/X_csv/X-n837-k142.csv"
nombre=os.path.basename(instancia)[:-4]
n_vehiculos=0           # 0 -> sin límite de flota
capacidades={           # Para los CSV sin columna "Capacidad"
    "X-n837-k142": 44,
    "Golden_10": 1000, "Golden_11": 1000, "Golden_12": 1000, "Golden_13": 1000,
    "Golden_14": 1000, "Golden_15": 1000, "Golden_16": 1000,
    "Golden_17": 200, "Golden_18": 200, "Golden_19": 200, "Golden_20_converted": 200,
}
iteraciones=1000
tiempo_columnas=1800    # Segundos máximos generando columnas (incluye la primera iteración)
tiempo_inicial=300      # Segundos en total para la primera iteración, repartidos entre las zonas
tiempo_cuopt=2          # Segundos por zona en las demás iteraciones
tiempo_diving=20        # Segundos por zona en el diving
tiempo_milp=600
tam_zona=1000           # Máximo de clientes por zona
fichero_solucion="soluciones.csv"   # Un único archivo para todas las instancias

# DATOS / INSTANCIAS
datos=pd.read_csv(instancia, sep=';')
nodos=len(datos)-1
if "Capacidad" in datos:
    capacidad=int(datos.loc[0,"Capacidad"])
elif nombre in capacidades:
    capacidad=capacidades[nombre]
else:
    sys.exit(f"{nombre}: saltada, no se conoce la capacidad")
print(f"\n===== {nombre} | {nodos} clientes | Capacidad {capacidad} =====")
coordenadas=datos[["X","Y"]].to_numpy()
demanda=datos["Demanda"].to_numpy()

if n_vehiculos == 0:
    n_vehiculos=nodos

# Zonas: clientes ordenados por su ángulo respecto al depósito y cortados en sectores
n_zonas=math.ceil(nodos/tam_zona)
dif=coordenadas[1:]-coordenadas[0]
orden=np.argsort(np.arctan2(dif[:,1], dif[:,0]))+1

# Columnas iniciales mínimas
columnas=[{"nodos": [i], "coste": float(2*np.linalg.norm(dif[i-1]))} for i in range(1, nodos+1)]
penalizacion=1e6     # Coste por cada vehículo de más
vistas={(i,) for i in range(1, nodos+1)}    # Rutas ya guardadas, para no repetirlas
rutas_iniciales=set()   # Solución completa de la primera iteración (arranque del MILP)
# Precios sombra (la primera iteración no los usa: cuOpt sirve a todos los clientes)
pi=np.zeros(nodos+1)
mu=0.0


# SUBPROBLEMA -> SOLVER GPU: NVIDIA CUOPT
def resolver_subproblema(clientes, segundos, flota, con_premios):
    """Busca con cuOpt rutas de coste reducido negativo en una zona. Los precios sombra pi se pasan
    como premios y el dual de flota mu como coste fijo por vehículo. Sin premios, sirve a todos los clientes"""
    zona=np.array([0]+list(clientes))   # Posición en la zona -> nodo original
    dif=coordenadas[zona][:,None]-coordenadas[zona][None,:]
    cost_matrix=np.sqrt((dif**2).sum(axis=2))
    vehiculos=math.ceil(1.1*demanda[zona].sum()/capacidad)+1
    vehiculos=min(vehiculos, flota)

    data_model=routing.DataModel(len(zona), vehiculos)
    data_model.add_cost_matrix(cudf.DataFrame(cost_matrix))
    data_model.add_capacity_dimension("demand", cudf.Series(demanda[zona], dtype='int32'),
                                      cudf.Series([capacidad]*vehiculos, dtype='int32'))
    if con_premios:
        data_model.set_order_prizes(cudf.Series(pi[zona].clip(min=0.0), dtype='float32'))
        data_model.set_vehicle_fixed_costs(cudf.Series([max(0.0, -mu)]*vehiculos, dtype='float32'))
    settings = routing.SolverSettings()
    settings.set_verbose_mode(False)
    for tiempo in (segundos, 5*segundos):   # Si no encuentra solución, reintenta con más tiempo
        settings.set_time_limit(tiempo)
        cuopt_solution = routing.Solve(data_model, settings)
        if cuopt_solution.get_status() == 0:
            break
    else:
        return None

    rutas=[]
    for camion, tabla_camion in cuopt_solution.get_route().to_pandas().groupby("truck_id"):
        ruta=[int(n) for n in tabla_camion["location"] if n != 0]
        if ruta:
            secuencia=[0]+ruta+[0]
            coste=float(cost_matrix[secuencia[:-1], secuencia[1:]].sum())
            rutas.append({"nodos": zona[ruta].tolist(), "coste": coste})
    return rutas


def guardar(rutas):
    """Guarda la solución en el CSV común. Si la instancia ya estaba, la sustituye"""
    numeros=datos["Nodo"].to_numpy()
    total=round(sum(c["coste"] for c in rutas), 2)
    filas=[(nombre, total, k+1, round(c["coste"], 2), " ".join(str(numeros[i]) for i in c["nodos"])) for k, c in enumerate(rutas)]
    tabla=pd.DataFrame(filas, columns=["Instancia", "Coste_total", "Ruta", "Coste_ruta", "Nodos"])
    if os.path.exists(fichero_solucion):
        previa=pd.read_csv(fichero_solucion, sep=";")
        tabla=pd.concat([previa[previa["Instancia"] != nombre], tabla])
    tabla.to_csv(fichero_solucion, sep=";", index=False)


# PROBLEMA MAESTRO -> SOLVER CPU: (HIGHS, GUROBI,CBC)
def crear_maestro(nombre, tipo, columnas, clientes, flota):
    """Modelo de cobertura de unos clientes con unas columnas: continuo (LP) o binario (MILP final)"""
    model=LpProblem(nombre, LpMinimize)
    x=[LpVariable(f"x_{r}", lowBound=0, upBound=1 if tipo == LpBinary else None, cat=tipo) for r in range(len(columnas))]
    exceso=LpVariable("exceso", lowBound=0)
    model += lpSum(c["coste"]*x[r] for r, c in enumerate(columnas)) + penalizacion*exceso

    rutas_de=[[] for i in range(nodos+1)]   # Rutas que pasan por cada cliente
    for r, c in enumerate(columnas):
        for i in c["nodos"]:
            rutas_de[i].append(x[r])
    for i in clientes:
        model += lpSum(rutas_de[i]) >= 1, f"c_{i}"
    model += lpSum(x) - exceso <= flota, "flota"
    return model, x, exceso


# GENERACIÓN DE COLUMNAS
inicio_total=time.time()
for it in range(iteraciones):
    # Las zonas giran en cada iteración para que las rutas puedan cruzar sus bordes
    giro=0 if it == 0 else int(it*0.382*nodos) % nodos
    segundos=max(tiempo_cuopt, tiempo_inicial/n_zonas) if it == 0 else tiempo_cuopt
    nuevas=0
    fallos=0
    for clientes in np.array_split(np.roll(orden, giro), n_zonas):
        rutas=resolver_subproblema(clientes, segundos, n_vehiculos, con_premios=it > 0)
        if rutas is None:
            if it == 0:
                raise RuntimeError("cuOpt no encuentra solución inicial: aumenta tiempo_cuopt")
            fallos+=1
            continue
        for c in rutas:
            ruta=tuple(c["nodos"])
            if it == 0:
                rutas_iniciales.add(ruta)
            coste_reducido=c["coste"]-pi[c["nodos"]].sum()-mu
            if (it == 0 or coste_reducido < -1e-4) and ruta not in vistas:
                vistas.add(ruta)
                columnas.append(c)
                nuevas+=1
    if it == 0:
        guardar([c for c in columnas if tuple(c["nodos"]) in rutas_iniciales])
    if it > 0 and nuevas == 0 and fallos == 0:
        break

    model, lambd, exceso = crear_maestro("Maestro", LpContinuous, columnas, range(1, nodos+1), n_vehiculos)
    # Barrera sin crossover: con un maestro degenerado da precios sombra más equilibrados
    model.solve(GUROBI(msg=False, Method=2, Crossover=0))
    if model.status != LpStatusOptimal:
        raise RuntimeError(f"Maestro no óptimo: {LpStatus[model.status]}")

    # Actualizar precios sombra para la siguiente vuelta
    pi=np.array([0.0]+[model.constraints[f"c_{i}"].pi for i in range(1, nodos+1)])
    mu=model.constraints["flota"].pi
    print(f"Iter {it+1:03d} | Nuevas: {nuevas:4d} | Fallos: {fallos} | Obj LP: {value(model.objective):12.2f} | {time.time()-inicio_total:.1f}s")
    if time.time()-inicio_total > tiempo_columnas:
        break

# DIVING: fijar las rutas con más valor en el LP, generar columnas para el resto y repetir
mejor=[c for c in columnas if tuple(c["nodos"]) in rutas_iniciales]
coste_inicial=sum(c["coste"] for c in mejor)
coste_mejor=coste_inicial
fijadas=[]
pendientes=set(range(1, nodos+1))
por_paso=math.ceil(len(mejor)/10)   # Rutas que se fijan en cada paso
while pendientes:
    # 1. LP con las columnas que solo visitan clientes pendientes
    utiles=[c for c in columnas if pendientes.issuperset(c["nodos"])]
    model, lambd, exceso = crear_maestro("Diving", LpContinuous, utiles, pendientes, n_vehiculos-len(fijadas))
    model.solve(GUROBI(msg=False, Method=2, Crossover=0))
    if model.status != LpStatusOptimal:
        break

    # 2. Fijar las rutas de mayor valor que no compartan clientes
    valores=[value(v) for v in lambd]
    n_antes=len(fijadas)
    for r in np.argsort(valores)[::-1]:
        if len(fijadas)-n_antes == por_paso:
            break
        if pendientes.issuperset(utiles[r]["nodos"]):
            fijadas.append(utiles[r])
            pendientes-=set(utiles[r]["nodos"])

    # 3. cuOpt completa la solución con los clientes pendientes
    solucion=list(fijadas)
    if pendientes:
        resto=[i for i in orden if i in pendientes]
        for clientes in np.array_split(resto, math.ceil(len(resto)/tam_zona)):
            rutas=resolver_subproblema(clientes, tiempo_diving, max(1, n_vehiculos-len(fijadas)), con_premios=False)
            if rutas is None:
                solucion=None
                break
            solucion+=rutas
            for c in rutas:
                if tuple(c["nodos"]) not in vistas:
                    vistas.add(tuple(c["nodos"]))
                    columnas.append(c)
    # Solo vale si visita a todos los clientes y respeta la flota
    if solucion is None or len(solucion) > n_vehiculos or sum(len(c["nodos"]) for c in solucion) != nodos:
        print(f"Diving | Fijadas: {len(fijadas):4d} | Sin solución completa | {time.time()-inicio_total:.1f}s")
        continue
    coste=sum(c["coste"] for c in solucion)
    if coste < coste_mejor:
        mejor, coste_mejor = solucion, coste
        guardar(mejor)
    print(f"Diving | Fijadas: {len(fijadas):4d} | Coste: {coste:.2f} | Mejor: {coste_mejor:.2f} | {time.time()-inicio_total:.1f}s")

# PROBLEMA ENTERO FINAL (MILP): parte de la mejor solución encontrada
milp, y, exceso = crear_maestro("MILP_Final", LpBinary, columnas, range(1, nodos+1), n_vehiculos)
rutas_mejor={tuple(c["nodos"]) for c in mejor}
for r, c in enumerate(columnas):
    y[r].setInitialValue(1 if tuple(c["nodos"]) in rutas_mejor else 0)
exceso.setInitialValue(max(0, len(mejor)-n_vehiculos))
milp.solve(GUROBI(msg=False, timeLimit=tiempo_milp, warmStart=True))
if milp.solverModel.SolCount == 0:
    raise RuntimeError(f"MILP sin solución factible: {LpStatus[milp.status]}")

rutas_finales=[columnas[r] for r in range(len(columnas)) if value(y[r]) > 0.5]
coste_final=sum(c["coste"] for c in rutas_finales)
guardar(rutas_finales)
print(f"\nTiempo total: {time.time()-inicio_total:.2f}s | Columnas: {len(columnas)} | Gap MILP: {milp.solverModel.MIPGap:.2%}")
print(f"Coste 1ª iteración: {coste_inicial:.2f} | Diving: {coste_mejor:.2f} | Coste final MILP: {coste_final:.2f} | Rutas: {len(rutas_finales)}/{n_vehiculos}")
