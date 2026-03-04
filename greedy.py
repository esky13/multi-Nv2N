import numpy as np

def greedy_round(I, E, cost_x, cost_y, cost_z, x_rel, y_rel, z_rel, available_j_lst, beta=1.0):
    """
    Per-i greedy rounding: choose one option for each i.
    Returns binary arrays x_int, y_int, z_int.
    score = beta * cost - rel_value  (lower better)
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
    # # best initial: z
    # best_score = beta * cost_z - float(z_rel[i])
    # best_choice = ('z', None)

    best_score = np.inf
    # y candidates
    scores_y = beta * cost_y[i] - y_rel[i]
    j_y = int(np.argmin(scores_y[available_j_lst]))
    j_y = available_j_lst[j_y]
    if scores_y[j_y] < best_score:
        best_score = float(scores_y[j_y])
        best_choice = ('y', j_y)

    # x candidates: take best j,k by score
    scores_x = beta * cost_x[i] - x_rel[i]  # shape (E,E)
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
    new_available_j_lst = []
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
        if len(users)  == 0:
            new_available_j_lst.append(j)
    return x_int, y_int, z_int, new_available_j_lst