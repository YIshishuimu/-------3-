import numpy as np

class TicTacToeGame1:
    def __init__(self, board=None, x_weapons=0, o_weapons=0, current_player=1,
                 x_kills=0, o_kills=0 , x_cost=0, o_cost=0):
        if board is None:
            board = np.zeros((3, 3), dtype=np.int8)
        self.board = np.array(board, dtype=np.int8)
        self.x_weapons = int(x_weapons)
        self.o_weapons = int(o_weapons)
        self.current_player = int(current_player)
        self.x_kills = int(x_kills)
        self.o_kills = int(o_kills)
        self.x_cost = int(x_cost)
        self.o_cost = int(o_cost)
                            
    def clone(self):
        return TicTacToeGame1(
            board=self.board.copy(),
            x_weapons=self.x_weapons,
            o_weapons=self.o_weapons,
            current_player=self.current_player,
            x_kills=self.x_kills,
            o_kills=self.o_kills,
            x_cost=self.x_cost,
            o_cost=self.o_cost
        )

    def set_initial_state(self, board, x_weapons, o_weapons, current_player=None):
        self.board = np.array(board, dtype=np.int8)
        self.x_weapons = int(x_weapons)
        self.o_weapons = int(o_weapons)
        if current_player is not None:
            self.current_player = int(current_player)

    def _check_win(self, player):
        """
        胜利条件：纵向或对角线连成一线。
        """
        # 列（纵向）
        if np.any(np.all(self.board == player, axis=0)):
            return True
        # 对角线
        if np.all(np.diag(self.board) == player):
            return True
        if np.all(np.diag(np.fliplr(self.board)) == player):
            return True
        return False

    def is_terminal(self):
        """
        检查当前状态是否为终端状态（游戏结束）。
        返回: (is_terminal, winner)
        winner: 1 = X 赢, -1 = O 赢, 0 = 平局, None = 未结束

        新增规则：如果任意一方的累计成本 > 100，则视为和棋（winner = 0）。
        """
        # 胜利判定优先
        if self._check_win(1):
            return True, 1
        if self._check_win(-1):
            return True, -1

        # 成本判定：当任意一方成本超过 100 时，视为和棋
        if self.x_cost > 100 or self.o_cost > 100:
            return True, 0

        # 继续判断是否有空格或当前玩家有武器能行动
        has_empty_cell = np.any(self.board == 0)
        if self.current_player == 1:
            has_weapon = self.x_weapons > 0
        else:
            has_weapon = self.o_weapons > 0

        if not has_empty_cell and not has_weapon:
            # 没空格也没武器，谁也不能动 -> 和棋
            return True, 0

        return False, None

    def generate_next_states(self):
        """
        生成从当前状态出发的所有可能的下一步状态。
        返回: 列表 [ (next_state, move_desc) ]

        规则更新：
        - 每次放棋子时，会为该放子动作增加一个"成本"（累加到 x_cost 或 o_cost）。
          成本是随机的，且第一行的成本范围高于第二行，第二行高于第三行，
          使得第一行的平均成本 > 第二行 > 第三行。
        - 如果放子后某一方累计成本 > 100，则该后续状态将会被 is_terminal 视为和棋。
        - 武器攻击（如果可用）仍然生成对应的移除敌子动作（每次攻击消耗一个武器并增加击落计数）。
        """
        is_terminal, _ = self.is_terminal()
        if is_terminal:
            return []

        next_states = []
        player = self.current_player
        player_symbol = 'X' if player == 1 else 'O'
        has_empty_cell = np.any(self.board == 0)
        has_weapon = (self.x_weapons > 0) if player == 1 else (self.o_weapons > 0)

        # 1) 使用武器攻击（对于每个敌方棋子都可以选择用武器击落）
        if has_weapon:
            enemy_positions = np.where(self.board == -player)
            for i, j in zip(enemy_positions[0], enemy_positions[1]):
                new_state = self.clone()
                new_state.board[i, j] = 0  # 击落敌方棋子
                # 消耗武器并记录击落
                if player == 1:
                    new_state.x_weapons = max(0, new_state.x_weapons - 1)
                    new_state.x_kills += 1
                else:
                    new_state.o_weapons = max(0, new_state.o_weapons - 1)
                    new_state.o_kills += 1
                # 切换当前玩家
                new_state.current_player = -player
                move_desc = f"{player_symbol} 用武器击落 ({i+1}, {j+1})"
                next_states.append((new_state, move_desc))

        # 2) 正常下子（放置棋子并产生随机成本）
        if has_empty_cell:
            empty_positions = np.where(self.board == 0)
            for i, j in zip(empty_positions[0], empty_positions[1]):
                new_state = self.clone()
                new_state.board[i, j] = player
                if i == 0:
                    cost_added = int(np.random.randint(15, 20))
                elif i == 1:
                    cost_added = int(np.random.randint(3, 15))
                else:
                    cost_added = int(np.random.randint(1, 11))

                if player == 1:
                    new_state.x_cost += cost_added
                else:
                    new_state.o_cost += cost_added

                new_state.current_player = -player

                move_desc = f"{player_symbol} 放置棋子到 ({i+1}, {j+1}), 成本+{cost_added}"
                next_states.append((new_state, move_desc))

        return next_states