import numpy as np
import case

def locate(idx,N):
    if idx < N:       
        j = idx
        return (j,-1)
    else:                                   
        idx_u = idx - N
        j, k = divmod(idx_u, N)
        return (j, k)

cij = case.case1        # 每行为拍卖者i对j的估价
dijk = case.case1d+10      # 拍卖者i对先j后k的估价
# P = 20
# E = 40
# np.random.seed(42)
# K = 10.0  # constant reward for z_i
# dijk = np.random.uniform(0, 10, size=(P, E, E)) + 2*K
# cij = np.random.uniform(0, 10, size=(P, E)) + K

N = cij.shape[1]        # 商品数量
M = cij.shape[0]        # 拍卖者数量
if N < 2:
    exit
pj = np.zeros(N)        # 商品j的出价
theta = 0.05
S = -1 * np.ones((M,2), dtype=int)     # 指派 S[player i] = object j
S_flag = np.zeros(M)                    # 是否拍得商品

UB = 40
#
kk = 0
print("################## Auction Alogrithm Begins ###################")
while True:
    prev_S = S.copy()
    g_price = np.sum(pj)
    bid_for_j = [{} for _ in range(N)]
    gap_for_j = [{} for _ in range(N)]
    # bidding phase
    for i in range(M):

        vij = cij[i] - pj
        uijk = dijk[i] - pj[:, None] - pj[None, :]

        v_flat = vij                
        u_flat = uijk.flatten()    
        all_vals = np.concatenate([v_flat, u_flat])

        idx_sorted = np.argsort(all_vals)
        idx_max = locate(idx_sorted[-1],N)
        idx_second = locate(idx_sorted[-2],N)

        # if max_v >= max_u:
        j_max = idx_max[0]
        k_max = idx_max[1]
        if k_max != -1:
            v_max = uijk[j_max][k_max]
            price = pj[j_max]+pj[k_max]
        else:
            v_max = vij[j_max]
            price = pj[j_max]
        S[i] = [j_max, k_max]
        j = idx_second[0]
        k = idx_second[1]
        if k != -1:
            v_second = uijk[j][k]
        else:
            v_second = vij[j]
        bid_for_j[j_max][i] = price + v_max - v_second
        g_price += v_max
        gap_for_j[j_max][i] = v_max - v_second

        if k_max != -1:
            bid_for_j[k_max][i] = price + v_max - v_second
            gap_for_j[k_max][i] = v_max-v_second


    # 中间结果输出
    kk += 1
    print(f'################### Round {kk} ######################')
    # print('choice:', S)
    # print('g(pj):',g_price)
    # print("bid: ", bid_for_j)
    # print("gap: ", gap_for_j)
        
    # auction phase
    v = 0
    for j in range(N):
        v += np.pow(float(len(bid_for_j[j])-1),2)
    S_flag = np.ones(M)

    for j in range(N):
        vals = list(bid_for_j[j].values())
        gaps = list(gap_for_j[j].values())
        gaps_sorted = np.unique(gaps)
        keys = list(bid_for_j[j].keys())
        if len(gaps_sorted) != 1:
            # alpha = (theta*(g_price-UB)/v)+np.random.randn()*0.1
            # print(alpha)
            alpha = 0.5+np.random.rand()*0.1
            pj[j] += alpha*(len(vals)-1)
        else:
            if len(vals) >= 2:  # 加入扰动避免重复
                for key in keys:
                    j,k = S[key]
                    if k == -1:
                        cij[key][j] += np.random.randn()*0.1
                    else:
                        dijk[key][j][k] += np.random.randn()*0.1
        if len(vals) >= 2:
            for key in keys:
                S_flag[key] = 0

    if all(bool(sflag) for sflag in S_flag):
        break

    print("price:", pj)
    # print("have bid:", S_flag)
    a = 0

print("######################### Auction Alogrithm Ends #######################")
# output
print("S:",S)

sum_val = 0

for i in range(M):
    j, k = S[i]

    if k == -1:      
        sum_val += cij[i][j]
    else:            
        sum_val += dijk[i][j][k]

print("Assignment problem cost: ", sum_val)