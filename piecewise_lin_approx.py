import numpy as np
import cvxpy as cp
import random as rng
import matplotlib.pyplot as plt
from scipy.spatial import Delaunay as triang

#-----------------------------------------------------------------------------------------------------------------------------------------------------------
# načíta dáta a rozdelí na prvé 2 stĺpce - súradnice na počítanie, posledný stĺpec - výška, teda na účelovú funkciu pre optimalizáciu - minimalizujeme error
#-----------------------------------------------------------------------------------------------------------------------------------------------------------
def load_data(data_path):
    data = np.loadtxt(data_path)

    return data[:, :2], data[:, 2]
#-----------------------------------------------------------------------------------------------------------------------------------------------------------
# vypočíta maticu A, ktorá predstavuje hodnoty bázických funkcií pre daný bod, teda každý riadok je pre 1 bod a v optimalizácii sa bude násobiť s vektorom X
#-----------------------------------------------------------------------------------------------------------------------------------------------------------
def build_A_matrix(triang, coords, mesh_points):
    A = np.zeros((len(coords), mesh_points))
    
    for i in range(len(coords)):
        row = np.zeros(mesh_points)
        simplex = triang.find_simplex(coords[i])
        T = triang.transform[simplex] # transformácia pre daný simplex
        lambdas = T[:2] @ (coords[i] - T[2]) # koeficienty konvexnej kombinácie trojuholníka - prvé 2
        lambdas = np.append(lambdas, 1 - np.sum(lambdas)) # pridá tretí koeficient
        triangle = triang.simplices[simplex] # indexy vrcholov trojuholníka, v ktorom sa nachádza bod
        row[triangle] = lambdas # priradí koeficienty k vrcholom trojuholníka - pre 3 vrcholy zo všetkých mesh points budú priradené tieto lambdy, ostatné budú 0
        A[i] = row
               
    return A
#-------------------------------------------------------------------------------------------------------------------------------------------------
# vyrieši optimalizačnú úlohu - minimalizuje squared error medzi vypočítanými výškami a skutočnými na trénovacej sade, na konci vráti X vektor váh
#-------------------------------------------------------------------------------------------------------------------------------------------------
def solve_optimization(A, altitudes):
    X = cp.Variable(A.shape[1]) # vektor váh pre každý mesh point
    t = cp.Variable() # pomocná premenná - squared error, potom sa môže vrátiť a použiť na vyhodnotenie napr. graf
    constraints = [t >= cp.sum_squares(A @ X - altitudes)]
    objective = cp.Minimize(t) # optimalizačná úloha - least squares problém
    prob = cp.Problem(objective, constraints)
    prob.solve(solver=cp.SCS) # defaultný solver - CLARABEL - padal pri počte mesh bodov 61
    
    return X.value, t.value
#---------------------------------------------------------
# hlavná metóda, zaobaľuje celý proces aproximácie povrchu
#---------------------------------------------------------
def run_surface_approximation(mesh_points, coords, alt):
    mesh = rng.sample(list(coords), mesh_points)
    mesh = np.array(mesh)  # mesh body, ktoré sa použijú pre aproximáciu
    del_triangulation = triang(mesh)  # Delaunayova triangulácia mesh bodov
    A = build_A_matrix(del_triangulation, coords, mesh_points) # matica s vypočítanými hodnotami pre každý bod - predstavuje funkčnú hodnotu daného bodu v každej basic funkcii
    sol_x, sol_t = solve_optimization(A, alt)
    
    return sol_x, sol_t, A, mesh, del_triangulation
#------------------------------------------------------------------------------------------------------
# pomocná metóda na plot grafov povrchu - pôvodné a vypočítané výšky, graf s Delaunayovou trianguláciou
#------------------------------------------------------------------------------------------------------
def plot_surface_graphs(mesh, mesh_points, X, triang, coords, alt, computed_altitudes):
    # pôvodné výšky
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    ax.set_zlabel('Altitude', fontsize=13)
    ax.set_xlabel('X horizontal', fontsize=13)
    ax.set_ylabel('Y horizontal', fontsize=13)
    ax.scatter(
        coords[:,0],
        coords[:,1],
        alt,
        s=2
    )
    plt.title(f'Original surface ({mesh_points} mesh points out of {len(coords)} total)', fontsize=18)
    plt.show()
    
    # vypočítané výšky s X z optimalizácie
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    ax.set_zlabel('Altitude', fontsize=13)
    ax.set_xlabel('X horizontal', fontsize=13)
    ax.set_ylabel('Y horizontal', fontsize=13)
    ax.scatter(
        coords[:,0],
        coords[:,1],
        computed_altitudes,
        s=2
    )
    plt.title(f'Approximated surface ({mesh_points} mesh points out of {len(coords)} total)', fontsize=18)
    plt.show()
    
    # povrch s Delaunayovou trianguláciou
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    ax.set_zlabel('Altitude', fontsize=13)
    ax.set_xlabel('X horizontal', fontsize=13)
    ax.set_ylabel('Y horizontal', fontsize=13)
    ax.plot_trisurf(mesh[:, 0], mesh[:, 1], X, triangles=triang.simplices)
    plt.title(f'Triangular surface ({mesh_points} mesh points out of {len(coords)} total)', fontsize=18)
    plt.show()
    
#-------------------------------------------------------------------------------------------------------------------
# metóda robí optimalizáciu pre rôzny počet mesh bodov v cykle, slúži na vyhodnotenie výsledkov optimalizačnej úlohy
#-------------------------------------------------------------------------------------------------------------------    
def run_experiment(mesh_points_min, mesh_points_max, data_path):
    coords, alt = load_data(data_path)
    RMSE_list = []
    for i in range(mesh_points_min, mesh_points_max + 1):
        rng.seed(i) # nastavenie seedu pre reprodukovateľnosť výsledkov na zadanom intervale pre počet mesh bodov, ale zároveň rôzny seed pre jednotlivé úlohy
        X, t, A, mesh, triang = run_surface_approximation(i, coords, alt)
        t = np.sqrt(t / len(coords)) # RMSE train
        RMSE_list.append(t)
       
    plt.plot(range(mesh_points_min, mesh_points_max + 1), RMSE_list)  # graf RMSE s rastúcim počtom mesh bodov
    plt.xlabel('Number of mesh points', fontsize=13)
    plt.ylabel('RMSE', fontsize=13)
    plt.title('RMSE vs. number of mesh points', fontsize=18)
    plt.grid()
    plt.show()
    
    computed_altitudes = A @ X
    plot_surface_graphs(mesh, mesh_points_max, X, triang, coords, alt, computed_altitudes)
    
            
def main():
    run_experiment(10, 500, 'data.txt')
    
main()