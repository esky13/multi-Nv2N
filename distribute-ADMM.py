
import numpy as np
from gurobipy import Model, GRB, quicksum
import time
from greedy import greedy_round, repair_conflicts_by_j, single_i_select

import case
K = 10
D = case.case1d + K*2
c = case.case1 + K
P = 3
E = 4

P = 20
E = 40
np.random.seed(42)
K = 10.0  # constant reward for z_i
D = np.random.uniform(0, 1, size=(P, E, E))*K + 2*K - 3*K*np.eye(E)
c = np.random.uniform(0, 1, size=(P, E))*K + K

K = 100
D = np.array([[[  0.,           0.,           0.,           0.        ],
  [  0.,           0.,         294.03464873,   0.        ],
  [  0.,           0.,           0.,           0.        ],
  [  0.,           0.,           0.,           0.        ]],
 [[  0.,           0.,           0.,           0.        ],
  [  0.,           0.,         288.12953028,   0.        ],
  [  0.,           0.,           0.,           0.        ],
  [  0.,           0.,           0.,           0.        ]]])
c = np.array([[  0.,         199.01737416, 194.39424926,   0.        ],
 [  0.,         197.5045218,  196.8925854,    0.        ]])
P = 2
E = 4

data = np.load("data.npz")
D = data["D"]
c = data["c"]
P = 5
E = 9

rho = 150
sigma = rho*P

epsilon_abs = 1e-4
epsilon_rel = 1e-3

zeta = np.zeros((P,E))
lambdaij = np.zeros((P,E))
w = np.zeros(E)
x_np = np.zeros((P, E, E))
y_np = np.zeros((P, E))
z_np = np.zeros(P)
prev_zeta = zeta.copy()
total_time = 0

for iter in range(500):
    # x, y
    start = time.time()
    for i in range(P):
        mdl = Model('A')
        mdl.setParam('OutputFlag', 0)
        x = mdl.addVars(E,E,vtype=GRB.CONTINUOUS, lb=0.0, ub=1.0, name="x")
        y = mdl.addVars(E,vtype=GRB.CONTINUOUS, lb=0.0, ub=1.0, name="y")
        z = mdl.addVar(vtype=GRB.CONTINUOUS, lb=0.0, ub=1.0, name="z")
        S = mdl.addVars(E, vtype=GRB.CONTINUOUS, name="S")

        for j in range(E):
            y[j].Start = float(y_np[i, j])
            for k in range(E):
                x[j, k].Start = float(x_np[i, j, k])

        z.Start = float(z_np[i])
        for j in range(E):
            S_j_val = (
                sum(x_np[i, j, k] for k in range(E)) +
                sum(x_np[i, k, j] for k in range(E)) +
                y_np[i, j]
            )
            S[j].Start = float(S_j_val)
        lin_expr1 = quicksum(D[i,j,k]*x[j,k] for j in range(E) for k in range(E))
        lin_expr2 = quicksum(c[i,j]*y[j] for j in range(E))
        quad_expr = quicksum(rho/2*(S[j]-zeta[i,j]+lambdaij[i,j]/rho)**2 
                            for j in range(E))

        mdl.setObjective(-lin_expr1-lin_expr2-K*z+quad_expr, GRB.MINIMIZE)

        mdl.addConstr((quicksum(x[j,k] for j in range(E) for k in range(E))
                    +quicksum(y[j] for j in range(E))
                    +z)==1)
        for j in range(E):
            mdl.addConstr(quicksum(x[j,k] for k in range(E))
                        + quicksum(x[k,j] for k in range(E))
                        + y[j]-S[j] == 0)
            
        mdl.optimize()

        z_np[i] = z.X
        for j in range(E):
            y_np[i, j] = y[j].X
            for k in range(E):
                x_np[i, j, k] = x[j, k].X

    end = time.time()
    total_time += (end-start)/float(P)

    start = time.time()


    # zeta
    SUMx_k = np.sum(x_np,2)
    SUMx_j = np.sum(x_np,1)
    tmp = SUMx_k+SUMx_j+y_np+lambdaij/rho+sigma/rho-w/rho
    SUMz_i = np.sum(tmp,0)/(rho+P*sigma)
    zeta = tmp-sigma*SUMz_i

    # lambda w
    alpha = rho
    lambdaij = lambdaij + alpha*(SUMx_k+SUMx_j+y_np-zeta)
    w = w + alpha*(np.sum(zeta,0)-1)

    end = time.time()
    total_time += (end-start)

    # if np.sum(np.abs(prev_zeta-zeta))>0.5:
    # print(f"#############{iter}###############")
    # print("x:\n",x_np)
    # print("y:\n",y_np)
    # print("z:\n",z_np)
    # print("zeta:\n",zeta)
    # print(np.sum(zeta,0))
    r_norm1 = np.linalg.norm(np.maximum(np.sum(zeta,0),1)-1)
    r_norm2 = np.linalg.norm(SUMx_k+SUMx_j+y_np-zeta)
    r_norm = np.sqrt(r_norm1**2+r_norm2**2)
    s_norm = rho*np.linalg.norm(prev_zeta - zeta)
    epsilon_s = np.sqrt(P*E)*epsilon_abs + epsilon_rel*np.sqrt(np.linalg.norm(lambdaij)**2+np.linalg.norm(w)**2)
    epsilon_r = np.sqrt(P*E+E)*epsilon_abs + epsilon_rel*np.maximum(np.linalg.norm(SUMx_k+SUMx_j+y_np),np.linalg.norm(zeta))
    # if s_norm > 10*r_norm:
    #     rho /= 2
    # elif 10*s_norm < r_norm:
    #     rho *= 2
    print(s_norm,'-',epsilon_s,r_norm,f"({r_norm1},{r_norm2})",'-',epsilon_r)

    if s_norm < epsilon_s and r_norm < epsilon_r:
        break
    prev_zeta = zeta.copy()
print("############# <FINAL> ###############")
print("iter:", iter)
print("zeta:\n",zeta)
print(np.sum(zeta,0))
print("lambda:\n",lambdaij)
print("w:\n",w)
print("time:", total_time)

val = 0
for i in range(P):
    val += z_np[i]*K
    for j in range(E):
        val += y_np[i,j]*c[i,j]
        for k in range(E):
            val += x_np[i,j,k]*D[i,j,k]
print("Optimal value =", val)
for i in range(P):
    if z_np[i] > 0.5:
        print("z:",i)
    for j in range(E):
        if y_np[i,j] > 0.5:
            print("y:",i,j)
        for k in range(E):
            if x_np[i,j,k] > 0.5:
                print("x:",i,j,k)

iteration_n = 5
available_j_lst = list(range(0, E))
x_int, y_int, z_int = greedy_round(P, E, -D, -c, -K, x_np, y_np, z_np, available_j_lst, beta = 0)
x_int, y_int, z_int, available_j_lst = repair_conflicts_by_j(x_int, y_int, z_int, -D, -c)
val = np.sum(D*x_int)+np.sum(c*y_int)+K*np.sum(z_int)
print("Optimal value =", val)
prev_optiv = val
for i in range(iteration_n):
    if len(available_j_lst) == 0:
        break
    for i in range(P):
        if z_int[i] == 1:
            z_int[i] = 0
            best_choice = single_i_select(i,-D, -c, -K, x_np, y_np, z_np, available_j_lst, beta = 0)
            if best_choice[0] == 'z':
                z_int[i] = 1
            elif best_choice[0] == 'y':
                y_int[i, best_choice[1]] = 1
            else:
                j,k = best_choice[1]
                x_int[i, j, k] = 1
    x_int, y_int, z_int, available_j_lst = repair_conflicts_by_j(x_int, y_int, z_int, -D, -c)
    val = np.sum(D*x_int)+np.sum(c*y_int)+K*np.sum(z_int)
    print("Optimal value =", val)
    if np.abs(prev_optiv - val)<1e-2:
        break
    prev_optiv = val
for i in range(P):
    if z_int[i] > 0.5:
        print("z:",i)
    for j in range(E):
        if y_int[i][j] > 0.5:
            print("y:",i,j)
        for k in range(E):
            if x_int[i][j][k] > 0.5:
                print("x:",i,j,k)

###
print("######## greedy #########")
iteration_n = 5
available_j_lst = list(range(0, E))
x_int, y_int, z_int = greedy_round(P, E, -D, -c, -K, np.zeros_like(x_np), np.zeros_like(y_np), np.zeros_like(z_np), available_j_lst, beta = 1)

x_int, y_int, z_int, available_j_lst = repair_conflicts_by_j(x_int, y_int, z_int, -D, -c)
val = np.sum(D*x_int)+np.sum(c*y_int)+K*np.sum(z_int)
print("Optimal value =", val)
prev_optiv = val
for i in range(iteration_n):
    if len(available_j_lst) == 0:
        break
    for i in range(P):
        if z_int[i] == 1:
            z_int[i] = 0
            best_choice = single_i_select(i,-D, -c, -K, np.zeros_like(x_np), np.zeros_like(y_np), np.zeros_like(z_np), available_j_lst, beta = 1)
            if best_choice[0] == 'z':
                z_int[i] = 1
            elif best_choice[0] == 'y':
                y_int[i, best_choice[1]] = 1
            else:
                j,k = best_choice[1]
                x_int[i, j, k] = 1
    x_int, y_int, z_int, available_j_lst = repair_conflicts_by_j(x_int, y_int, z_int, -D, -c)
    val = np.sum(D*x_int)+np.sum(c*y_int)+K*np.sum(z_int)
    print("Optimal value =", val)
    if np.abs(prev_optiv - val)<1e-2:
        break
    prev_optiv = val
for i in range(P):
    if z_int[i] > 0.5:
        print("z:",i)
    for j in range(E):
        if y_int[i][j] > 0.5:
            print("y:",i,j)
        for k in range(E):
            if x_int[i][j][k] > 0.5:
                print("x:",i,j,k)