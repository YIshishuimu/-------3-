from math import inf
import numpy as np
from addcost import TicTacToeGame1

# 权重常量（仅用于评估分，不包含成本）
ROW_WEIGHTS = (80, 40, 20)   # 第一行、第二行、第三行的落子权重
KILL_SCORE = 20              # 每次击落的分值
WEAPON_SCORE = 3             # 每个武器的价值
WIN_SCORE = 1_000_000_000    # 胜利的巨大常数


def evaluate(state: TicTacToeGame1) -> int:
    """
    评估函数（严格只返回“局面分”，不包含任何成本因素）：
      - X 赢: +WIN_SCORE
      - O 赢: -WIN_SCORE
      - 平局: 0
      - 否则: 按行权重、击落数、武器数等计算局面价值（从 X 的视角，越大越利于 X）
    成本（x_cost / o_cost）不在此函数内被考虑 —— 成本会在搜索过程中单独作为 tie-breaker 使用。
    """
    is_terminal, winner = state.is_terminal()
    if is_terminal:
        if winner == 1:
            return WIN_SCORE
        elif winner == -1:
            return -WIN_SCORE
        else:
            return 0  # 和棋 -> 0（成本独立考虑）

    # 非终局：按行、击落、武器计算局面分（X 的视角）
    score1 = score2 = score3 = 0

    first_row = state.board[0, :]
    x_in_first_row = int(np.sum(first_row == 1))
    o_in_first_row = int(np.sum(first_row == -1))
    score1 += x_in_first_row * ROW_WEIGHTS[0]
    score1 -= o_in_first_row * ROW_WEIGHTS[0]

    second_row = state.board[1, :]
    x_in_second_row = int(np.sum(second_row == 1))
    o_in_second_row = int(np.sum(second_row == -1))
    score2 += x_in_second_row * ROW_WEIGHTS[1]
    score2 -= o_in_second_row * ROW_WEIGHTS[1]

    third_row = state.board[2, :]
    x_in_third_row = int(np.sum(third_row == 1))
    o_in_third_row = int(np.sum(third_row == -1))
    score3 += x_in_third_row * ROW_WEIGHTS[2]
    score3 -= o_in_third_row * ROW_WEIGHTS[2]

    score = score1 + score2 + score3

    # 击落分与武器价值（同样只反映局面资源，不包含成本）
    score += state.x_kills * KILL_SCORE
    score -= state.o_kills * KILL_SCORE

    score += (state.x_weapons - state.o_weapons) * WEAPON_SCORE

    return int(score)


def _better_for_max(curr_value, curr_cost_x, cand_value, cand_cost_x):
    """
    对于最大化玩家（X）判断候选子节点是否更好：
    - 主要比较值（cand_value 更大更好）
    - 若值相等，则选择对 X 成本更小的（cand_cost_x 更小）
    """
    if cand_value > curr_value:
        return True
    if cand_value < curr_value:
        return False
    # 值相等时，优先成本更小的路径（对 X 更省成本）
    if cand_cost_x < curr_cost_x:
        return True
    return False


def _better_for_min(curr_value, curr_cost_o, cand_value, cand_cost_o):
    """
    对于最小化玩家（O）判断候选子节点是否更好：
    - 主要比较值（cand_value 更小更好）
    - 若值相等，则选择对 O 成本更小的（cand_cost_o 更小）
    """
    if cand_value < curr_value:
        return True
    if cand_value > curr_value:
        return False
    # 值相等时，优先成本更小的路径（对 O 更省成本）
    if cand_cost_o < curr_cost_o:
        return True
    return False


def alpha_beta(state: TicTacToeGame1, depth: int,
               alpha: float, beta: float,
               maximizing_player: bool):
    """
    Alpha-Beta 搜索（成本与分数分离）：
    返回一个四元组 (value, best_move_desc, resulting_x_cost, resulting_o_cost)
      - value: 评估分（来自 evaluate，未包含成本）
      - best_move_desc: 本层选出的最佳走法描述（字符串或 None）
      - resulting_x_cost / resulting_o_cost: 在该最佳子树最终到达叶子/返回点时的累积成本值（用于上层 tie-break）
    比较规则：
      - 优先比较 value（对 X 越大越好，对 O 越小越好）
      - 若 value 相等，则最大化方（X）在平局下选择自身成本更低的路径；最小化方（O）同理
    """
    is_terminal, _ = state.is_terminal()
    if depth == 0 or is_terminal:
        # 叶节点或终局：返回评估分以及当前的成本作为该路径的成本结果
        return evaluate(state), None, int(state.x_cost), int(state.o_cost)

    next_states = state.generate_next_states()
    if not next_states:
        # 没有可行后续，同样视为终局（evaluate 会处理胜负/和棋）
        return evaluate(state), None, int(state.x_cost), int(state.o_cost)

    best_move_desc = None
    if maximizing_player:
        best_value = -inf
        # 初始化为 +inf 成本（便于第一次比较）
        best_cost_x = 10**18
        best_cost_o = 10**18
        for child_state, move_desc in next_states:
            next_max = (child_state.current_player == 1)
            child_value, _, child_x_cost, child_o_cost = alpha_beta(
                child_state, depth - 1, alpha, beta, next_max
            )

            # 使用 value 为主，x_cost 为次要比较准则（X 希望降低自己的成本）
            if _better_for_max(best_value, best_cost_x, child_value, child_x_cost):
                best_value = child_value
                best_move_desc = move_desc
                best_cost_x = child_x_cost
                best_cost_o = child_o_cost

            alpha = max(alpha, best_value)
            if alpha >= beta:
                break  # β 剪枝

        return best_value, best_move_desc, best_cost_x, best_cost_o
    else:
        best_value = inf
        best_cost_x = 10**18
        best_cost_o = 10**18
        for child_state, move_desc in next_states:
            next_max = (child_state.current_player == 1)
            child_value, _, child_x_cost, child_o_cost = alpha_beta(
                child_state, depth - 1, alpha, beta, next_max
            )

            # 使用 value 为主，o_cost 为次要比较准则（O 希望降低自己的成本）
            if _better_for_min(best_value, best_cost_o, child_value, child_o_cost):
                best_value = child_value
                best_move_desc = move_desc
                best_cost_x = child_x_cost
                best_cost_o = child_o_cost

            beta = min(beta, best_value)
            if alpha >= beta:
                break  # α 剪枝

        return best_value, best_move_desc, best_cost_x, best_cost_o


def best_move_search(state: TicTacToeGame1, depth: int):
    """
    根层搜索：返回 (best_value, best_next_state, best_move_desc, resulting_x_cost, resulting_o_cost)
    - best_value: 局面分（evaluate 返回的值）
    - best_next_state: 选择的子状态对象（None 若无子状态）
    - best_move_desc: 描述字符串
    - resulting_x_cost / resulting_o_cost: 该选择在搜索深度内导致的成本结果（用于外部决策/记录）
    选择规则同 alpha_beta：以分数为主，成本为次要（各自对自身成本敏感）。
    """
    maximizing = (state.current_player == 1)

    next_states = state.generate_next_states()
    if not next_states:
        val, _, cx, co = evaluate(state), None, int(state.x_cost), int(state.o_cost)
        return val, None, None, cx, co

    best_state = None
    best_move_desc = None
    if maximizing:
        best_value = -inf
        best_cost_x = 10**18
        best_cost_o = 10**18
        alpha, beta = -inf, inf
        for child_state, move_desc in next_states:
            next_max = (child_state.current_player == 1)
            value, _, child_x_cost, child_o_cost = alpha_beta(
                child_state, depth - 1, alpha, beta, next_max
            )

            if _better_for_max(best_value, best_cost_x, value, child_x_cost):
                best_value = value
                best_state = child_state
                best_move_desc = move_desc
                best_cost_x = child_x_cost
                best_cost_o = child_o_cost

            alpha = max(alpha, best_value)
            if alpha >= beta:
                break
        return best_value, best_state, best_move_desc, best_cost_x, best_cost_o
    else:
        best_value = inf
        best_cost_x = 10**18
        best_cost_o = 10**18
        alpha, beta = -inf, inf
        for child_state, move_desc in next_states:
            next_max = (child_state.current_player == 1)
            value, _, child_x_cost, child_o_cost = alpha_beta(
                child_state, depth - 1, alpha, beta, next_max
            )

            if _better_for_min(best_value, best_cost_o, value, child_o_cost):
                best_value = value
                best_state = child_state
                best_move_desc = move_desc
                best_cost_x = child_x_cost
                best_cost_o = child_o_cost

            beta = min(beta, best_value)
            if alpha >= beta:
                break
        return best_value, best_state, best_move_desc, best_cost_x, best_cost_o