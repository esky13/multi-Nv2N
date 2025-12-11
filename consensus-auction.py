import numpy as np
import case

BOLD = '\033[1m'
RESET = '\033[0m'

aij = case.case1        # 每行为拍卖者i的估价
network = case.network1
N = aij.shape[0]
if N < 2:
    exit
p = np.zeros((N,N))        # p(i,j): 竞拍者i得知的商品j的出价
epsilon = 0.05
S = -1 * np.ones(N, dtype=int)     # 指派 S[player i] = object j

#
kk = 0
token = [{} for _ in range(N)]
token_id = 0
rev_token_box = np.zeros(N,dtype = int)

print("######### Auction Alogrithm Begins #########")
while not np.all(rev_token_box):
    kk += 1
    print(f'## Round {kk} ##')

    # auction process
    for i in range(N):
        if S[i] == -1:
            # bidding phase
            vij = aij[i]-p[i]
            idx_sorted = np.argsort(vij)    # 商品编号按照估值排序
            optimal_object = idx_sorted[-1]
            bid_i = p[i][optimal_object]+vij[optimal_object]-vij[idx_sorted[-2]]+epsilon    # 记录出价
            # auction phase
            S[i] = optimal_object           # 竞拍者按照局部信息，认为自己拍得了商品
            p[i][optimal_object] = bid_i
    # consensus process
    price_buffer = p.copy()
    token_buffer = [{} for _ in range(N)]
    for i in range(N):
        # collect price from neighbor
        p_neighbor = p[network[i],:].copy()
        p_update = np.max(p_neighbor,axis=0)
        # token
        if i == 0:
            if np.all(p[i] == p_update):    # 如果出价没有变化，竞拍者0发布token/维持token有效
                token_buffer[0] = {0:token_id}
                rev_token_box[0] = True
                for k in network[0]:
                    keys = [idx for idx, v in token[k].items() if v == token_id]
                    rev_token_box[keys] = True
            else:
                token_id += 1
                rev_token_box = np.zeros(N,dtype = bool)
        else:                               # 回复token
            for k in network[i]:
                for idx, id in token[k].items():
                    if idx in token_buffer[i]:
                        token_buffer[i][idx] = max(token_buffer[i][idx],id)
                    else:
                        token_buffer[i][idx] = id
                    if i in token_buffer[i]:
                        token_buffer[i][i] = max(token_buffer[i][i],id)
                    else:
                        token_buffer[i][i] = id

        # update
        if p_update[S[i]] > p[i][S[i]]:     # 如果存在智能体以更高价格拍得商品，那么竞拍者让出商品
            S[i] = -1
        price_buffer[i] = p_update.copy()                     

    p = price_buffer.copy()
    token = token_buffer.copy()

    # 中间结果输出
    print("price:")
    for i in range(N):
        row_str = ""
        for j in range(N):
            val_str = f"{p[i,j]:>4}"
            if j == S[i]:
                val_str = f"{BOLD}{val_str}{RESET}"  # 加粗
            row_str += val_str + " "  # 每个数字宽度 4
        print(row_str)

print("######### Auction Alogrithm Ends #########")
# output

for i in range(N):
    row_str = ""
    for j in range(N):
        val_str = f"{aij[i,j]:>4}"
        if j == S[i]:
            val_str = f"{BOLD}{val_str}{RESET}"  # 加粗
        row_str += val_str + " "  # 每个数字宽度 4
    print(row_str)

print("Assignment problem cost: ", np.sum(aij[np.arange(N),S]))