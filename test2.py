import numpy as np

# Problem size
P = 50
E = 100

np.random.seed(42)

# Value matrices
K = 1.0  # constant reward for z_i
D = np.random.uniform(0, 1, size=(P, E, E)) + 2*K   # 3D value
c = np.random.uniform(0, 1, size=(P, E)) + K      # 2D value

from gurobipy import Model, GRB, quicksum

model = Model("assignment_3D")

# ================================
#  Variables
# ================================
x = model.addVars(P, E, E, vtype=GRB.BINARY, name="x")
y = model.addVars(P, E, vtype=GRB.BINARY, name="y")
z = model.addVars(P, vtype=GRB.BINARY, name="z")

# ================================
#  Objective function
# ================================
model.setObjective(
    quicksum(D[i,j,k] * x[i,j,k] for i in range(P) for j in range(E) for k in range(E)) +
    quicksum(c[i,j] * y[i,j] for i in range(P) for j in range(E)) +
    quicksum(K * z[i] for i in range(P)),
    GRB.MAXIMIZE
)

# ================================
#  Constraints
# ================================

# (1) For each i ∈ P
for i in range(P):
    model.addConstr(
        quicksum(x[i,j,k] for j in range(E) for k in range(E)) +
        quicksum(y[i,j] for j in range(E)) +
        z[i] == 1,
        name=f"P_assign_{i}"
    )

# (2) For each j ∈ E
for j in range(E):
    model.addConstr(
        quicksum(x[i,j,k] for i in range(P) for k in range(E)) +
        quicksum(x[i,k,j] for i in range(P) for k in range(E)) +
        quicksum(y[i,j] for i in range(P)) <= 1,
        name=f"E_assign_{j}"
    )

# ================================
#  Solve
# ================================
model.optimize()
