from random import Random
from time import perf_counter

import chess
import numpy as np

METHODS = ("PSO", "GA", "ANN", "Hybrid")
TRAIN_GAMES, VALIDATION_GAMES = 100, 25
MODEL_SEEDS = {"GA": 42, "PSO": 43, "ANN": 44, "Hybrid": 45}
MIN_DEPTH, DEFAULT_DEPTH, MAX_DEPTH = 2, 4, 6
MATE, MATE_LIMIT, INF = 100000, 99000, 1000000

VALUE = (0, 1, 3.2, 3.3, 5, 9, 0)
CENTER = chess.BB_D4 | chess.BB_E4 | chess.BB_D5 | chess.BB_E5

# material, risk, mobility, central pawns, castling, shelter, development
SCALE = np.array([10, 8, 24, 4, 2, 8, 4], dtype=float)
HIDDEN = 4
SIZE = (len(SCALE) + 1) * HIDDEN

def book_moves(board, draw):
    """Select one compatible line using a draw in [0, 1)."""
    lines = {
        "Italian":   "e2e4 e7e5 g1f3 b8c6",
        "Spanish":   "e2e4 e7e5 g1f3 b8c6",
        "Napoleon":  "e2e4 e7e5 d1f3 b8c6",
        "Caro-Kann": "e2e4 c7c6 d2d4 d7d5",
        "Sicilian":  "e2e4 c7c5 g1f3 d7d6",
    }
    history = [move.uci() for move in board.move_stack]
    if len(history) >= 4 or board.root().fen() != chess.STARTING_FEN:
        return None, []
    choices = list(lines.items())
    Random(draw).shuffle(choices)
    for name, line in choices:
        moves = line.split()
        if moves[:len(history)] == history:
            return chess.Move.from_uci(moves[len(history)]), [name]
    return None, []

def evaluation(board, with_features=False):
    """White-positive static score in centipawns, optionally with training inputs."""
    sides = []
    for color in (chess.WHITE, chess.BLACK):
        own = board.occupied_co[color]
        king = board.king(color)
        home, step = (0, 1) if color else (7, -1)
        material = risk = 0.0
        mobility = developed = 0
        for kind in range(chess.PAWN, chess.QUEEN + 1):
            for square in board.pieces(kind, color):
                material += VALUE[kind]
                if kind != chess.PAWN:
                    mobility += (board.attacks_mask(square) & ~own).bit_count()
                if kind in (chess.KNIGHT, chess.BISHOP) and chess.square_rank(square) != home:
                    developed += 1
                if board.is_attacked_by(not color, square) and not board.is_attacked_by(color, square):
                    risk += VALUE[kind]
        pawns = board.pawns & own
        central_pawns = (pawns & CENTER).bit_count()
        file = chess.square_file(king)
        rank = chess.square_rank(king)
        rights = int(board.has_kingside_castling_rights(color))
        rights += int(board.has_queenside_castling_rights(color))
        if not rights and rank == home and file in (1, 2, 6, 7):
            rights = 1
        shelter = 0.0
        for f in range(max(0, file - 1), min(8, file + 2)):
            for distance in (1, 2):
                r = rank + step * distance
                if 0 <= r < 8 and pawns & chess.BB_SQUARES[chess.square(f, r)]:
                    shelter += 1 / distance
                    break
        for square in chess.scan_forward(chess.BB_KING_ATTACKS[king]):
            if board.is_attacked_by(not color, square):
                shelter -= 0.5
        sides.append([material, -risk, mobility, central_pawns, rights, shelter, developed])

    x = np.subtract(*sides)
    units = (
        board.knights.bit_count() + board.bishops.bit_count()
        + 2 * board.rooks.bit_count() + 4 * board.queens.bit_count()
    )

    # reduce king-safety and development bonuses in the endgame
    x[4:] *= min(1.0, units / 24)
    positional = np.dot(x[2:], (0.008, 0.035, 0.075, 0.040, 0.070))
    positional = max(-0.25, min(0.25, positional))
    score = round(100 * (x[0] + 0.22 * x[1] + positional))
    return (score, x / SCALE) if with_features else score

def alpha_beta(board, depth, weights=None, *, forced=None, cancelled=None,
               alpha=-INF, beta=INF, ply=0, cache=None):
    """Return (move, score). Model predictions only order root moves."""
    if cancelled and cancelled():
        raise InterruptedError
    moves = list(board.legal_moves) if depth else None
    has_move = bool(moves) if depth else any(board.legal_moves)
    if not has_move:
        score = (ply - MATE if board.turn else MATE - ply) if board.is_check() else 0
        return None, score
    if (board.is_insufficient_material() or board.halfmove_clock >= 150
            or (board.halfmove_clock >= 16 and board.is_fivefold_repetition())):
        return None, 0
    if cache is None:
        cache = {}
    if depth == 0:
        key = (board.pawns, board.knights, board.bishops, board.rooks, board.queens,
               board.kings, board.occupied_co[chess.WHITE], board.castling_rights, board.promoted)
        if key not in cache:
            score = evaluation(board)
            if len(cache) < 80000:
                cache[key] = score
            return None, score
        return None, cache[key]

    white = board.turn
    def priority(move):
        victim = chess.PAWN if board.is_en_passant(move) else board.piece_type_at(move.to_square)
        gain = 10 * VALUE[victim] - VALUE[board.piece_type_at(move.from_square)] if victim else 0
        prediction = 0
        if ply == 0 and weights is not None:
            board.push(move)
            try:
                _, x = evaluation(board, with_features=True)
                hidden = np.tanh(x @ weights[:-HIDDEN].reshape(len(SCALE), HIDDEN))
                prediction = (1 if white else -1) * (hidden @ weights[-HIDDEN:])
            finally:
                board.pop()
        return move.promotion or 0, gain, prediction

    if forced is not None:
        if forced not in moves:
            raise ValueError("Illegal book move")
        moves = [forced]
    else:
        moves.sort(key=priority, reverse=True)
    best = -INF if white else INF
    choice = moves[0]
    for move in moves:
        board.push(move)
        try:
            _, score = alpha_beta(board, depth - 1, cancelled=cancelled, alpha=alpha,
                                  beta=beta, ply=ply + 1, cache=cache)
        finally:
            board.pop()
        if (white and score > best) or (not white and score < best):
            best, choice = score, move
        if white:
            alpha = max(alpha, best)
        else:
            beta = min(beta, best)
        if alpha >= beta:
            break
    return choice, best

def GA(loss, rng=None):
    rng = np.random.default_rng(MODEL_SEEDS["GA"]) if rng is None else rng
    population = rng.uniform(-1, 1, (16, SIZE))

    for _ in range(25):
        ranked = sorted(population, key=loss)
        children = [ranked[0]]
        while len(children) < len(population):
            a, b = rng.choice(8, 2, replace=False)
            cut = rng.integers(1, SIZE)
            child = np.concatenate((ranked[a][:cut], ranked[b][cut:]))
            child[rng.integers(SIZE)] += rng.normal(0, 0.2)
            children.append(child)
        population = np.array(children)

    return np.array(sorted(population, key=loss))

def PSO(loss, seeds=None, rng=None):
    rng = np.random.default_rng(MODEL_SEEDS["PSO"]) if rng is None else rng
    pos = rng.uniform(-1, 1, (16, SIZE))
    if seeds is not None:
        pos[:len(seeds)] = seeds

    velocity = np.zeros_like(pos)
    personal = pos.copy()
    errors = np.array([loss(w) for w in personal])

    for _ in range(30):
        best = personal[np.argmin(errors)]
        r1, r2 = rng.random((2, *pos.shape))
        velocity = (
            0.65 * velocity
            + 1.45 * r1 * (personal - pos)
            + 1.45 * r2 * (best - pos)
        )
        pos = np.clip(pos + velocity, -3, 3)
        current = np.array([loss(w) for w in pos])
        improved = current < errors
        personal[improved] = pos[improved]
        errors[improved] = current[improved]

    return personal[np.argmin(errors)].copy()

def ANN(x, y, start=None, rng=None):
    rng = np.random.default_rng(MODEL_SEEDS["ANN"]) if rng is None else rng
    w = rng.normal(0, 0.25, SIZE) if start is None else start.copy()

    for _ in range(200):
        hidden = np.tanh(x @ w[:-HIDDEN].reshape(len(SCALE), HIDDEN))
        predicted = hidden @ w[-HIDDEN:]
        delta = 2 * (predicted - y) / len(y)
        hidden_delta = delta[:, None] * w[-HIDDEN:] * (1 - hidden ** 2)
        gradient = np.concatenate((
            (x.T @ hidden_delta).ravel(),
            hidden.T @ delta,
        ))
        w -= 0.04 * gradient

    return w

def hybrid(x, y, loss, validation_loss):
    seeds = np.random.SeedSequence(MODEL_SEEDS["Hybrid"]).spawn(3)
    ga_rng, pso_rng, ann_rng = map(np.random.default_rng, seeds)
    population = GA(loss, rng=ga_rng)
    swarm_best = PSO(loss, seeds=population[:4], rng=pso_rng)
    refined = ANN(x, y, start=swarm_best, rng=ann_rng)
    return min((population[0], swarm_best, refined), key=validation_loss)

def training(status=print):
    datasets = []
    for seed, games in ((101, TRAIN_GAMES), (202, VALIDATION_GAMES)):
        status("Preparing training positions" if seed == 101 else "Preparing validation positions")
        rng = np.random.default_rng(seed)
        samples = {chess.WHITE: [], chess.BLACK: []}
        for _ in range(games):
            board = chess.Board()
            for ply in range(32):
                if board.is_game_over():
                    break
                moves = list(board.legal_moves)
                board.push(moves[rng.integers(len(moves))])
                if ply % 6 in (4, 5) and not board.is_game_over():
                    samples[board.turn].append(board.copy(stack=False))
        count = min(len(samples[chess.WHITE]), len(samples[chess.BLACK]))
        if count == 0:
            raise ValueError("No balanced training positions were generated")
        rows, targets = [], []
        for positions in samples.values():
            for index in rng.choice(len(positions), count, replace=False):
                board = positions[index]
                base, x = evaluation(board, with_features=True)
                replies = []
                for move in list(board.legal_moves):
                    board.push(move)
                    try:
                        outcome = board.outcome()
                        if outcome is None:
                            value = evaluation(board) / 100
                        elif outcome.winner is None:
                            value = 0.0
                        else:
                            value = 30.0 if outcome.winner else -30.0
                        replies.append(value)
                    finally:
                        board.pop()
                target = max(replies) if board.turn else min(replies)
                rows.append(x)
                targets.append(np.clip(target - base / 100, -2, 2))
        datasets.append((np.array(rows), np.array(targets)))

    (x, y), (vx, vy) = datasets
    predict = lambda data, w: np.tanh(data @ w[:-HIDDEN].reshape(len(SCALE), HIDDEN)) @ w[-HIDDEN:]
    loss = lambda w: np.mean((predict(x, w) - y) ** 2)
    validation_loss = lambda w: np.mean((predict(vx, w) - vy) ** 2)
    models = {}
    print(f"Training positions: {len(x)} | Validation positions: {len(vx)}")
    for name in METHODS:
        status(f"Training {name}")
        start = perf_counter()
        if name == "GA":
            weights = GA(loss)[0]
        elif name == "PSO":
            weights = PSO(loss)
        elif name == "ANN":
            weights = ANN(x, y)
        else:
            weights = hybrid(x, y, loss, validation_loss)
        models[name] = weights
        print(f"{name}: train loss {loss(weights):.6f}, validation loss {validation_loss(weights):.6f}, "
              f"time {perf_counter() - start:.3f}s")
    return models
