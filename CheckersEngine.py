"""
Хранение информации о текущем положении в игре, валидностьхода и тд
"""
import numpy as np

class GameState():
    def __init__(self):
        self.board = np.array([
            ["--", "--", "--", "--", "--", "--", "--", "--"],
            ["bp", "bp", "bp", "bp", "bp", "bp", "bp", "bp"],
            ["bp", "bp", "bp", "bp", "bp", "bp", "bp", "bp"],
            ["--", "--", "--", "--", "--", "--", "--", "--"],
            ["--", "--", "--", "--", "--", "--", "--", "--"],
            ["wp", "wp", "wp", "wp", "wp", "wp", "wp", "wp"],
            ["wp", "wp", "wp", "wp", "wp", "wp", "wp", "wp"],
            ["--", "--", "--", "--", "--", "--", "--", "--"]
        ])
        self.white_pieces = 16
        self.black_pieces = 16
        self.white_queen = 0
        self.black_queen = 0
        self.is_winner = False
        self.white_to_move = True
        self.move_log = []

    '''
    Сделать ход
    '''
    def make_move(self, move):
        self.board[move.start_row][move.start_col] = "--"
        self.board[move.end_row][move.end_col] = move.piece_moved
        for captured_r, captured_c, piece in move.captured:
            self.board[captured_r][captured_c] = "--"
            if piece[0] == "w":
                self.white_pieces -= 1
            else:
                self.black_pieces -= 1
        self.move_log.append(move)
        self.white_to_move = not self.white_to_move #смена хода
        if move.piece_promotion:
            self.board[move.end_row][move.end_col] = move.piece_moved[0] + "Q"
            if move.piece_moved[0] == "w":
                self.white_queen += 1
            else:
                self.black_queen += 1
        

    def winner(self):
        if self.black_pieces == 0:
            self.is_winner = True
            return self.is_winner
        elif self.white_pieces == 0:
            self.is_winner = True
            return self.is_winner
        elif len(self.get_valid_moves()) == 0:
            self.is_winner = True
            return self.is_winner
        return None

    def is_draw(self):
        return self.white_pieces == 1 and self.black_pieces == 1

    '''
    Отменить ход
    '''
    def undo_move(self):
        if len(self.move_log) > 0:
            move = self.move_log.pop()
            self.board[move.start_row][move.start_col] = move.piece_moved
            self.board[move.end_row][move.end_col] = "--"
            for captured_r, captured_c, piece in move.captured:
                self.board[captured_r][captured_c] = piece
                if piece[0] == "w":
                    self.white_pieces += 1
                else:
                    self.black_pieces += 1
            if move.piece_promotion:
                if move.piece_moved[0] == "w":
                    self.white_queen -= 1
                else:
                    self.black_queen -= 1
            self.white_to_move = not self.white_to_move

    '''
    Генерация валидных ходов на основе результата от всех ходов
    '''
    def get_valid_moves(self):
        return self.get_all_posible_moves()

    '''
    Генерация всех возможных ходов
    '''
    def get_all_posible_moves(self):
        moves = []
        for r in range(len(self.board)):
            for c in range(len(self.board[r])):
                turn = self.board[r][c][0] #С помощью 0 можно определить какой цвет фигуры, мы берем клетку и первый ее символ
                if (turn == "w" and self.white_to_move) or (turn == "b" and not self.white_to_move):
                    if self.board[r][c][1] == "p":
                        self.get_piece_moves(r, c, moves)
                    else:
                        self.get_queen_moves(r, c, moves)
        capture_moves = [move for move in moves if len(move.captured) > 0]
        if capture_moves:
            max_captures = max(len(move.captured) for move in capture_moves)
            return [move for move in capture_moves if len(move.captured) == max_captures]

        return moves

    '''
    Генерация ходов шашки
    '''
    def get_piece_moves(self, r, c, moves):
        enemy_color = "b" if self.white_to_move else "w"

        if self.white_to_move:
            directions = [(-1, 0), (0, -1), (0, 1)]
        else:
            directions = [(1, 0), (0, -1), (0, 1)]

        capture_moves = []
        queue = [(r, c, [], [])]

        while queue:
            curr_r, curr_c, captured, path = queue.pop(0)
            found_capture = False

            for dr, dc in directions:
                next_r, next_c = curr_r + dr, curr_c + dc
                if (0 <= next_r < 8 and 0 <= next_c < 8) and (self.board[next_r][next_c][0] == enemy_color):
                    behind_r, behind_c = next_r + dr, next_c + dc
                    if (0 <= behind_r < 8 and 0 <= behind_c < 8) and (self.board[behind_r][behind_c] == "--") and ((next_r, next_c) not in captured):
                        found_capture = True
                        new_captured = captured + [(next_r, next_c)]
                        new_path = path + [(behind_r, behind_c)]
                        queue.append((behind_r, behind_c, new_captured, new_path))
            if not found_capture and len(captured) > 0:
                end_r, end_c = curr_r, curr_c
                move = Move((r,c), (end_r, end_c), self.board)
                move.captured = [(cr, cc, self.board[cr][cc]) for cr, cc in captured]
                capture_moves.append(move)
        if capture_moves:
            moves.extend(capture_moves)
        else:
            for dr, dc in directions:
                next_r, next_c = r + dr, c + dc
                if 0 <= next_r < 8 and 0 <= next_c < 8 and self.board[next_r][next_c] == "--":
                    moves.append(Move((r, c), (next_r, next_c), self.board))
                

    '''
    Генерация ходов королевы
    '''
    def get_queen_moves(self, r, c, moves):
        enemy_color = "b" if self.white_to_move else "w"
        directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]

        capture_moves = []
        queue = [(r, c, [], [])]
        while queue:
            curr_r, curr_c, captured, path = queue.pop(0)
            found_capture = False

            for dr, dc in directions:
                for i in range(1,8):
                    next_r, next_c = curr_r + dr * i, curr_c + dc * i
                    if not (0 <= next_r < 8 and 0 <= next_c < 8):
                        break
                    if self.board[next_r][next_c] == "--":
                        continue
                    elif (self.board[next_r][next_c][0] == enemy_color):
                        behind_r, behind_c = next_r + dr, next_c + dc
                        if (0 <= behind_r < 8 and 0 <= behind_c < 8) and (self.board[behind_r][behind_c] == "--") and ((next_r, next_c) not in captured):
                            found_capture = True
                            new_captured = captured + [(next_r, next_c)]
                            new_path = path + [(behind_r, behind_c)]
                            queue.append((behind_r, behind_c, new_captured, new_path))
                            break
                        else:
                            break
                    else:
                        break
                    
            if not found_capture and len(captured) > 0:
                end_r, end_c = curr_r, curr_c
                move = Move((r,c), (end_r, end_c), self.board)
                move.captured = [(cr, cc, self.board[cr][cc]) for cr, cc in captured]
                capture_moves.append(move)
        if capture_moves:
            moves.extend(capture_moves)
        else:
            for dr, dc in directions:
                for i in range(1, 8):
                    next_r, next_c = r + dr * i, c + dc * i
                    if 0 <= next_r < 8 and 0 <= next_c < 8 and self.board[next_r][next_c] == "--":
                        moves.append(Move((r,c), (next_r, next_c), self.board))
                    else:
                        break

    def evaluate(self):
        return self.black_pieces - self.white_pieces + (self.black_queen * 0.5 - self.white_queen * 0.5)
    
    def get_all_pieces(self, color):
        pieces = []
        for r in range(8):
            for c in range(8):
                if self.board[r][c][0] == color:
                    pieces.append((r,c))
        return pieces

    def get_board(self):
        return self.board
    
    def ai_move(self, new_board):
        self.board = new_board.board
        self.white_pieces = new_board.white_pieces
        self.black_pieces = new_board.black_pieces
        self.white_queen = new_board.white_queen
        self.black_queen = new_board.black_queen
        self.white_to_move = not self.white_to_move

class Move():
    #для чтения хода 
    name_to_row = {"1": 7, "2": 6, "3": 5, "4": 4, "5": 3, "6": 2, "7": 1, "8": 0}
    #для читаемого отображения хода
    row_to_name = {v: k for k, v in name_to_row.items()}

    name_to_col = {"a": 0, "b": 1, "c": 2, "d": 3, "e": 4, "f": 5, "g": 6, "h": 7}
    col_to_name = {v: k for k, v in name_to_col.items()}

    def __init__(self, start_sq, end_sq, board):
        self.start_row = start_sq[0]
        self.start_col = start_sq[1]
        self.end_row = end_sq[0]
        self.end_col = end_sq[1]
        self.piece_moved = board[self.start_row][self.start_col]
        self.piece_captured = board[self.end_row][self.end_col]
        self.captured = []
        self.piece_promotion = False
        if (self.piece_moved == "wp" and self.end_row == 0) or (self.piece_moved == "bp" and self.end_row == 7):
            self.piece_promotion = True

        self.move_id = self.start_row * 1000 + self.start_col * 100 + self.end_row * 10 + self.end_col

    '''
    Переопредление equals
    '''
    def __eq__(self, other):
        if isinstance(other, Move):
            return self.move_id == other.move_id
        return False

    def checkers_notation(self):
        return self.get_rank_name(self.start_row, self.start_col) + self.get_rank_name(self.end_row, self.end_col)

    def to_action_key(self):
        captured_key = tuple((captured_r, captured_c, piece) for captured_r, captured_c, piece in self.captured)
        return self.start_row, self.start_col, self.end_row, self.end_col, captured_key

    def get_rank_name(self, r, c):
        return self.col_to_name[c] + self.row_to_name[r]
        
 
