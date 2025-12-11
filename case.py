import numpy as np

#   agent<------------------>
# target^  
#       |
#       |
#       -     
np.random.seed(2)

case0 = np.array([[3, 4, 6, 1],
         [4, 2, 8, 6],
         [2, 6, 7, 4],
         [3, 7, 5, 6]])   

case1 = np.array([[3, 4, 7, 1],
                [4, 2, 8, 6],
                [2, 6, 7, 4]])
case1d = np.array([
        [
            [0, 5, 9, 4],
            [5, 0, 1, 5],
            [9, 1, 0, 6],
            [4, 5, 6, 0]
        ],
        [
            [0, 9, 1, 2],
            [9, 0, 5, 6],
            [1, 5, 0, 1],
            [2, 6, 1, 0]
        ],
        [
            [0, 1, 5, 9],
            [1, 0, 6, 1],
            [5, 6, 0, 2],
            [9, 1, 2, 0]
        ]
    ])

case2 = np.random.rand(3,4)*5
case2d = 20 + np.random.rand(3,4,4)*5

K = 10
case3 = np.array([[23, 0, 0, 21],
                [24, 0, 0, 26],
                [22, 0, 0, 24]])
case3d = np.array([
        [
            [0, 0, 0, 34],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [34, 0, 0, 0]
        ],
        [
            [0, 0, 0, 32],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [32, 0, 0, 0]
        ],
        [
            [0, 0, 0, 39],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [39, 0, 0, 0]
        ]
    ])

network1 = [[0,1,2],
            [0,1,3],
            [0,2],
            [1,3]]


import gurobipy
from gurobipy import GRB

mdl = gurobipy.Model('A')
N = 4
M = 3
x = mdl.addVars(M,N,N, vtype=GRB.BINARY, name="x")
y = mdl.addVars(M,N, vtype=GRB.BINARY, name="y")
z = mdl.addVars(M, vtype=GRB.BINARY, name="z")

lin_expr1 = gurobipy.quicksum(x[i,j,k]*case3d[i][j][k] for i in range(M) for j in range(N) for k in range(N))
lin_expr2 = gurobipy.quicksum(y[i,j]*case3[i][j] for i in range(M) for j in range(N))
lin_expr3 = gurobipy.quicksum(z[i]*K for i in range(M))

mdl.setObjective(lin_expr1+lin_expr2+lin_expr3, GRB.MAXIMIZE)
for i in range(M):
    mdl.addConstr((gurobipy.quicksum(x[i,j,k] for j in range(N) for k in range(N)) + gurobipy.quicksum(y[i,j] for j in range(N)) + z[i])==1)
for j in range(N):
    mdl.addConstr((gurobipy.quicksum(x[i,j,k] for i in range(M) for k in range(N))
                  + gurobipy.quicksum(x[i,k,j] for i in range(M) for k in range(N))
                  + gurobipy.quicksum(y[i,j] for i in range(M)))
                  <=1)
    
mdl.optimize()

print("case 1 Optimal value =", mdl.objVal)

x_np = np.zeros((M, N, N))
y_np = np.zeros((M, N))
z_np = np.zeros(M)
for i in range(M):
    z_np[i] = z[i].X
    for j in range(N):
        y_np[i, j] = y[i, j].X
        for k in range(N):
            x_np[i, j, k] = x[i, j, k].X

print("Selected y[i,j]:")
print(y_np)

print("Selected x[i,j,k]:")
print(x_np)

print("Selected z[i,j,k]:")
print(z_np)