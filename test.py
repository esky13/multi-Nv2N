import numpy as np
from gurobipy import Model, GRB, quicksum

def build_model(P, E, D, c, K):
    model = Model("3D_assign")
    # create variables (binary in original model)
    x = model.addVars(P, E, E, vtype=GRB.BINARY, name="x")
    y = model.addVars(P, E, vtype=GRB.BINARY, name="y")
    z = model.addVars(P, vtype=GRB.BINARY, name="z")

    # objective
    model.setObjective(
        quicksum(D[i,j,k] * x[i,j,k] for i in range(P) for j in range(E) for k in range(E)) +
        quicksum(c[i,j] * y[i,j] for i in range(P) for j in range(E)) +
        quicksum(K * z[i] for i in range(P)),
        GRB.MAXIMIZE
    )

    # constraints: per-i
    for i in range(P):
        model.addConstr(
            quicksum(x[i,j,k] for j in range(E) for k in range(E))
            + quicksum(y[i,j] for j in range(E))
            + z[i] == 1, name=f"assignP_{i}"
        )

    # constraints: per-j (<= 1)
    for j in range(E):
        model.addConstr(
            quicksum(x[i,j,k] for i in range(P) for k in range(E))
            + quicksum(x[i,k,j] for i in range(P) for k in range(E))
            + quicksum(y[i,j] for i in range(P)) <= 1,
            name=f"capE_{j}"
        )

    model.update()
    return model, x, y, z

# ---------------------------
# Main workflow
# ---------------------------
def solve_with_relax_then_mip(P, E, D, c, K):

    x_np = np.zeros((P, E, E))
    y_np = np.zeros((P, E))
    z_np = np.zeros(P)
    
    # build original model (binary)
    model, xvars, yvars, zvars = build_model(P, E, D, c, K)

    # # create copy for relaxation
    # relax = model.copy()
    # # set all binary vars continuous in relaxation
    # for v in relax.getVars():
    #     if v.VType == GRB.BINARY:
    #         v.VType = GRB.CONTINUOUS
    # relax.update()

    # # solve relaxation
    # relax.setParam('OutputFlag', 1)
    # relax.optimize()
    # for i in range(P):
    #     for j in range(E):
    #         for k in range(E):
    #             v = relax.getVarByName(f"x[{i},{j},{k}]")
    #             x_np[i,j,k] = v.X

    # for i in range(P):
    #     for j in range(E):
    #         v = relax.getVarByName(f"y[{i},{j}]")
    #         y_np[i,j] = v.X

    # for i in range(P):
    #     v = relax.getVarByName(f"z[{i}]")
    #     z_np[i] = v.X


    x_np, y_np, z_np = ADMM_distributed(P,E,D,c,K)

    for i in range(P):
        zvars[i].start = z_np[i]
        for j in range(E):
            yvars[i,j].start = y_np[i][j]
            for k in range(E):
                xvars[i,j,k].start = x_np[i][j][k]

    print("Provided fractional MIP start (may be repaired/ignored by Gurobi).")

    # now optimize the original MIP with start
    model.setParam('OutputFlag', 1)  # show output if desired
    model.optimize()

    return model

def greedy_round(I, E, cost_x, cost_y, cost_z, x_rel, y_rel, z_rel, available_j_lst, beta=1.0):
    """
    Per-i greedy rounding: choose one option for each i.
    Returns binary arrays x_int, y_int, z_int.
    score = cost - beta * rel_value  (lower better)
    """
    x_int = np.zeros((I, E, E), dtype=np.int8)
    y_int = np.zeros((I, E), dtype=np.int8)
    z_int = np.zeros((I,), dtype=np.int8)

    for i in range(I):
        best_choice = single_i_select(i, cost_x, cost_y, cost_z, x_rel, y_rel, z_rel, available_j_lst, beta)
        # assign
        if best_choice[0] == 'z':
            z_int[i] = 1
        elif best_choice[0] == 'y':
            y_int[i, best_choice[1]] = 1
        else:
            j,k = best_choice[1]
            x_int[i, j, k] = 1

    return x_int, y_int, z_int

def single_i_select(i, cost_x, cost_y, cost_z, x_rel, y_rel, z_rel, available_j_lst, beta=1.0):
    # best initial: z
    best_score = cost_z - beta * float(z_rel[i])
    best_choice = ('z', None)

    # y candidates
    scores_y = cost_y[i] - beta * y_rel[i]
    j_y = int(np.argmin(scores_y[available_j_lst]))
    j_y = available_j_lst[j_y]
    if scores_y[j_y] < best_score:
        best_score = float(scores_y[j_y])
        best_choice = ('y', j_y)

    # x candidates: take best j,k by score
    scores_x = cost_x[i] - beta * x_rel[i]  # shape (E,E)
    avail = np.array(available_j_lst)
    sub_scores = scores_x[np.ix_(avail, avail)]  # shape (len(avail), len(avail))
    idx_flat = int(np.argmin(sub_scores))
    jj, kk = divmod(idx_flat, len(avail))
    j_x = int(avail[jj])
    k_x = int(avail[kk])
    if scores_x[j_x, k_x] < best_score:
        best_score = float(scores_x[j_x, k_x])
        best_choice = ('x', (j_x, k_x))
    return best_choice


def repair_conflicts_by_j(x_int, y_int, z_int, cost_x, cost_y):
    """
    For each j where usage>1, keep the best user(s) by true cost, 
    and demote others to z (or mark for reassign).
    Returns repaired x_int, y_int, z_int.
    """
    I, E, _ = x_int.shape
    available_j_lst = []
    for j in range(E):
        users = []  # list of (i, type, info, cost)
        # y users
        yi_idx = np.where(y_int[:, j] == 1)[0]
        for i in yi_idx:
            users.append((i, 'y', j, cost_y[i,j]))
        # x users where j is first index
        for i in range(I):
            ks = np.where(x_int[i, j, :] == 1)[0]
            for k in ks:
                users.append((i, 'x', (j, k), cost_x[i, j, k]))
        # x users where j is second index
        for i in range(I):
            ks = np.where(x_int[i, :, j] == 1)[0]
            for k in ks:
                users.append((i, 'x', (k, j), cost_x[i, k, j]))
        if len(users) <= 1:
            available_j_lst.append(j)
            continue
        # sort by cost ascending (keep smallest cost)
        users_sorted = sorted(users, key=lambda t: t[3])
        to_remove = users_sorted[1:]
        for rem in to_remove:
            i_rem, tp, idx, _c = rem
            if tp == 'y':
                y_int[i_rem, idx] = 0
            else:
                j_rem, k_rem = idx
                x_int[i_rem, j_rem, k_rem] = 0
            # give it fallback z
            z_int[i_rem] = 1
    return x_int, y_int, z_int, available_j_lst

def ADMM_distributed(P, E, D, c, K, x_np = None, y_np = None, z_np = None):
    print("############# <ADMM START> ###############")
    rho = 2
    sigma = rho

    epsilon_abs = 3e-3
    epsilon_rel = 2e-3

    zeta = np.zeros((P,E))
    lambdaij = np.zeros((P,E))
    w = np.zeros(E)
    if x_np == None:
        x_np = np.zeros((P, E, E))
    if y_np == None:
        y_np = np.zeros((P, E))
    if z_np == None:
        z_np = np.zeros(P)
    prev_zeta = zeta.copy()

    while True:
        # x, y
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

        # zeta
        SUMx_k = np.sum(x_np,2)
        SUMx_j = np.sum(x_np,1)
        tmp = SUMx_k+SUMx_j+y_np+lambdaij/rho+sigma/rho-w/rho

        SUMz_i = np.sum(tmp,0)/(rho+P*sigma)
        zeta = tmp-sigma*SUMz_i

        # lambda w
        alpha = rho
        lambdaij = lambdaij + alpha*(SUMx_k+SUMx_j+y_np-zeta)
        w = w + alpha*(np.maximum(np.sum(zeta,0),1)-1)
        r_norm1 = np.linalg.norm(np.maximum(np.sum(zeta,0),1)-1)
        r_norm2 = np.linalg.norm(SUMx_k+SUMx_j+y_np-zeta)
        r_norm = np.sqrt(r_norm1**2+r_norm2**2)
        s_norm = rho*np.linalg.norm(prev_zeta - zeta)
        epsilon_s = np.sqrt(P*E)*epsilon_abs + epsilon_rel*np.sqrt(np.linalg.norm(lambdaij)**2+np.linalg.norm(w)**2)
        epsilon_r = np.sqrt(P*E+E)*epsilon_abs + epsilon_rel*np.maximum(np.linalg.norm(SUMx_k+SUMx_j+y_np),np.linalg.norm(zeta))
        if s_norm < epsilon_s and r_norm < epsilon_r:
            break
        print(s_norm,'-',epsilon_s,r_norm,'-',epsilon_r)
        prev_zeta = zeta.copy()
    
    iteration_n = 5
    available_j_lst = list(range(0, E))
    x_int, y_int, z_int = greedy_round(P, E, -D, -c, -K, x_np, y_np, z_np, available_j_lst, beta = 50)
    x_int, y_int, z_int, available_j_lst = repair_conflicts_by_j(x_int, y_int, z_int, -D, -c)
    val = np.sum(D*x_int)+np.sum(c*y_int)+K*np.sum(z_int)
    prev_optiv = val
    for i in range(iteration_n):
        for i in range(P):
            if z_int[i] == 1:
                z_int[i] = 0
                best_choice = single_i_select(i,-D, -c, -K, x_np, y_np, z_np, available_j_lst, beta = 50)
                if best_choice[0] == 'z':
                    z_int[i] = 1
                elif best_choice[0] == 'y':
                    y_int[i, best_choice[1]] = 1
                else:
                    j,k = best_choice[1]
                    x_int[i, j, k] = 1
        x_int, y_int, z_int, available_j_lst = repair_conflicts_by_j(x_int, y_int, z_int, -D, -c)
        val = np.sum(D*x_int)+np.sum(c*y_int)+K*np.sum(z_int)
        if prev_optiv == val:
            break
        prev_optiv = val
    print("############# <ADMM FINAL> ###############")
    print("iter:", iter)
    val = 0
    for i in range(P):
        val += z_int[i]*K
        for j in range(E):
            val += y_int[i,j]*c[i,j]
            for k in range(E):
                val += x_int[i,j,k]*D[i,j,k]
    print("Optimal value =", val)
    return x_int, y_int, z_int

# ---------------------------
# Example usage
# ---------------------------
if __name__ == "__main__":
    P = 50
    E = 100
    np.random.seed(42)
    K = 1.0  # constant reward for z_i
    D = np.random.uniform(0, 1, size=(P, E, E)) + 2*K
    c = np.random.uniform(0, 1, size=(P, E)) + K

    model = solve_with_relax_then_mip(P, E, D, c, K)

    # print solution indices
    if model.status == GRB.OPTIMAL or model.status == GRB.TIME_LIMIT:
        print("Solution status:", model.status)
        # iterate and print x=1 etc (careful with large models)
        for v in model.getVars():
            if v.X > 0.5:
                print(v.VarName, "=", v.X)
