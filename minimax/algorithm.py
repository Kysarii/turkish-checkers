from copy import deepcopy

def minimax(position, depth, max_player):
    if position.is_draw():
        return 0, position
    if depth == 0 or position.winner() is not None:
        return position.evaluate(), position
    
    if max_player:
        max_eval = float("-inf")
        best_move = None
        for move in get_all_moves(position, "b"):
            evaluation = minimax(move, depth-1, False)[0]
            max_eval = max(max_eval, evaluation)
            #print('Eval: ', evaluation, 'Max. Eval: ', max_eval)
            if max_eval == evaluation:
                best_move = move
        return max_eval, best_move
    else:
        min_eval = float("inf")
        best_move = None
        for move in get_all_moves(position, "w"):
            evaluation = minimax(move, depth-1, True)[0]
            min_eval = min(min_eval, evaluation)
            #print('Eval: ', evaluation, 'Min. Eval: ', min_eval)
            if min_eval == evaluation:
                best_move = move
        return min_eval, best_move

def get_piece_moves(board, row, col):
    moves = []
    piece = board.board[row][col]
    if piece[1] == "p":
        board.get_piece_moves(row, col, moves)
    else:
        board.get_queen_moves(row, col, moves)
    return moves

def get_all_moves(board, color):
    moves = []
    for r, c in board.get_all_pieces(color):
        piece = board.board[r][c]
        temp_moves = []
        if piece[1] == "p":
            board.get_piece_moves(r, c, temp_moves)
        else:
            board.get_queen_moves(r, c, temp_moves)
        
        for move in temp_moves:
            temp_board = deepcopy(board)
            temp_board.make_move(move)
            moves.append(temp_board)
    return moves