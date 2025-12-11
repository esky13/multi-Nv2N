import numpy as np
import case

aij = case.case0        # 每行为拍卖者i的估价
N = aij.shape[0]
if N < 2:
    exit
pj = np.zeros(N)        # 商品j的出价
epsilon = 0.05
bid = [{} for _ in range(N)]
S = -1 * np.ones(N, dtype=int)     # 指派 S[player i] = object j

#
kk = 0
print("######### Auction Alogrithm Begins #########")
while not all(bool(d) for d in bid):
    # bidding phase
    for i in range(N):
        if S[i] == -1:
            vij = aij[i]-pj
            idx_sorted = np.argsort(vij)    # 商品编号按照估值排序
            bid[idx_sorted[-1]][i] = pj[idx_sorted[-1]]+vij[idx_sorted[-1]]-vij[idx_sorted[-2]]+epsilon     # 记录出价
    # auction phase
    S = -1 * np.ones(N, dtype=int)
    for j in range(N):
        if bid[j]:
            i, b = max(bid[j].items(), key=lambda x: x[1])
            bid[j] = {i: b}
            pj[j] = b   # 取价高者
            S[i] = j
    
    # 中间结果输出
    kk += 1
    print(f'## Round {kk} ##')
    print("object {person: price}: ",bid)

print("######### Auction Alogrithm Ends #########")
# output
BOLD = '\033[1m'
RESET = '\033[0m'

for i in range(N):
    row_str = ""
    for j in range(N):
        val_str = f"{aij[i,j]:>4}"
        if j == S[i]:
            val_str = f"{BOLD}{val_str}{RESET}"  # 加粗
        row_str += val_str + " "  # 每个数字宽度 4
    print(row_str)

print("Assignment problem cost: ", np.sum(aij[np.arange(N),S]))