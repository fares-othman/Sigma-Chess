from pathlib import Path

import chess
import pygame

from ai import DEFAULT_DEPTH, MIN_DEPTH, MAX_DEPTH, METHODS, MATE, MATE_LIMIT

SQ = 72
BOARD = SQ * 8
BX, BY = 48, 20
PX = BX + BOARD + 20
WIDTH, HEIGHT = PX + 460, BOARD + 60
IMAGES = Path(__file__).resolve().parent / "images"

BG, TEXT = (36, 38, 39), (239, 239, 234)
MUTED, GREEN = (180, 185, 177), (167, 210, 145)
LIGHT, DARK = (238, 238, 210), (118, 150, 86)
PROMOTIONS = (chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT)

def move_text(move):
    suffix = "=" + chess.piece_symbol(move.promotion).upper() if move.promotion else ""
    return f"{chess.square_name(move.from_square)} {chess.square_name(move.to_square)}{suffix}"

def score_text(score):
    if abs(score) >= MATE_LIMIT:
        moves = (MATE - abs(score) + 1) // 2
        return f"{'+' if score > 0 else '-'}M{moves}"
    return f"{score / 100:+.2f}"

def table_values(board, row):
    sign = 1 if board.turn else -1
    ms = row["ms"]
    elapsed = f"{ms:.1f} ms" if ms < 1000 else f"{ms / 1000:.2f} s"
    return move_text(row["move"]), score_text(sign * row["score"]), elapsed

class GUI:
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        pygame.display.set_caption("Sigma Chess")
        self.font = pygame.font.SysFont("segoeui", 17)
        self.small = pygame.font.SysFont("segoeui", 15)
        self.title = pygame.font.SysFont("segoeui", 23, bold=True)
        self.depth = DEFAULT_DEPTH
        self.minus = pygame.Rect(PX + 75, 96, 36, 32)
        self.plus = pygame.Rect(PX + 158, 96, 36, 32)
        self.clear_selection()
        self.images = {}
        for color in (chess.WHITE, chess.BLACK):
            for kind in chess.PIECE_TYPES:
                prefix = "w" if color else "b"
                symbol = chess.piece_symbol(kind).upper()
                path = IMAGES / f"{prefix}{symbol}.png"
                if path.is_file():
                    image = pygame.image.load(str(path)).convert_alpha()
                    self.images[color, kind] = pygame.transform.smoothscale(image, (SQ, SQ))

    def clear_selection(self):
        self.selected = None
        self.promotion = []
        self.promo_buttons = []

    def label(self, text, x, y, color=TEXT, font=None):
        surface = (font or self.font).render(str(text), True, color)
        self.screen.blit(surface, (x, y))

    def draw_piece(self, color, kind, rect):
        image = self.images.get((color, kind))
        if image is not None:
            self.screen.blit(image, rect)
            return
        fill = LIGHT if color else BG
        ink = BG if color else TEXT
        pygame.draw.circle(self.screen, fill, rect.center, SQ // 3)
        symbol = chess.piece_symbol(kind).upper()
        glyph = self.title.render(symbol, True, ink)
        self.screen.blit(glyph, glyph.get_rect(center=rect.center))

    def draw_board(self, board, results):
        last = board.peek() if board.move_stack else None
        king = board.king(board.turn) if board.is_check() else None
        targets = {m.to_square for m in self.selected_moves(board)}
        for square in chess.SQUARES:
            rank, file = divmod(square, 8)
            rect = pygame.Rect(BX + file * SQ, BY + (7 - rank) * SQ, SQ, SQ)
            color = DARK if (file + rank) % 2 == 0 else LIGHT
            if last and square in (last.from_square, last.to_square):
                color = (189, 185, 95)
            if square == self.selected:
                color = (126, 164, 198)
            if square == king:
                color = (210, 92, 88)
            pygame.draw.rect(self.screen, color, rect)
            piece = board.piece_at(square)
            if piece:
                self.draw_piece(piece.color, piece.piece_type, rect)
            if square in targets:
                radius, width = (SQ // 2 - 5, 3) if piece else (8, 0)
                pygame.draw.circle(self.screen, (75, 95, 75), rect.center, radius, width)
        for i in range(8):
            self.label(chr(97 + i), BX + i * SQ + 30, BY + BOARD, MUTED, self.small)
            self.label(8 - i, BX - 16, BY + i * SQ + 25, MUTED, self.small)
        score = results["Hybrid"]["score"] if "Hybrid" in results else 0
        if board.is_checkmate():
            score = -MATE if board.turn else MATE
        bar = pygame.Rect(6, BY, 16, BOARD)
        pygame.draw.rect(self.screen, (65, 65, 65), bar)
        height = round(BOARD * (max(-800, min(800, score)) + 800) / 1600)
        pygame.draw.rect(self.screen, TEXT, (bar.x, bar.bottom - height, 16, height))

    def draw_panel(self, board, results, message):
        self.label("Move comparison", PX, 20, font=self.title)
        self.label(message, PX, 60, GREEN, self.small)
        self.label("Depth", PX, 100)
        for rect, symbol in ((self.minus, "-"), (self.plus, "+")):
            active = self.depth_delta(rect.center) != 0
            color = (65, 85, 69) if active else (52, 52, 52)
            pygame.draw.rect(self.screen, color, rect, border_radius=5)
            self.label(symbol, rect.x + 12, rect.y + 3)
        self.label(self.depth, PX + 130, 100, GREEN)
        offsets = (0, 125, 240, 365)
        for dx, title in zip(offsets, ("Algorithm", "Best move", "Score", "Time")):
            self.label(title, PX + dx, 158, MUTED, self.small)
        for i, name in enumerate(METHODS):
            y = 201 + 42 * i
            if name == "Hybrid":
                pygame.draw.rect(self.screen, (53, 69, 56), (PX - 5, y - 5, 445, 35), border_radius=4)
            self.label(name, PX, y)
            if name in results:
                for dx, value in zip(offsets[1:], table_values(board, results[name])):
                    self.label(value, PX + dx, y)
        if "Hybrid" in results:
            names = results["Hybrid"]["openings"]
            opening = next(iter(names), "Out of book")
            if len(names) > 1:
                opening = f"Shared line ({len(names)} openings)"
            self.label(f"Hybrid opening: {opening}", PX, 393, GREEN)
        if len(results) == len(METHODS):
            sign = 1 if board.turn else -1
            hybrid = sign * results["Hybrid"]["score"]
            solo = max(sign * results[n]["score"] for n in METHODS[:3])
            if hybrid == solo:
                gap = "Equal"
            elif max(abs(hybrid), abs(solo)) >= MATE_LIMIT:
                gap = "Hybrid better" if hybrid > solo else "Solo better"
            else:
                gap = f"{(hybrid - solo) / 100:+.2f} pawns"
            self.label(f"Hybrid vs best solo: {gap}", PX, 433, MUTED, self.small)
        if board.move_stack:
            moves = "     ".join(move_text(m) for m in board.move_stack[-2:])
            self.label(f"Last moves:  {moves}", PX, 483)
        self.label("U: undo     N: new game", PX, HEIGHT - 43, MUTED, self.small)

    def render(self, board, results, message):
        self.screen.fill(BG)
        self.draw_board(board, results)
        self.draw_panel(board, results, message)
        self.promo_buttons = []
        if self.promotion:
            for i, kind in enumerate(PROMOTIONS):
                rect = pygame.Rect(BX + (2 + i) * SQ, BY + 3 * SQ, SQ, SQ)
                pygame.draw.rect(self.screen, (90, 104, 126), rect)
                self.draw_piece(board.turn, kind, rect)
                self.promo_buttons.append((rect, kind))
        pygame.display.flip()

    def depth_delta(self, pos):
        if self.minus.collidepoint(pos) and self.depth > MIN_DEPTH:
            return -1
        if self.plus.collidepoint(pos) and self.depth < MAX_DEPTH:
            return 1
        return 0

    def selected_moves(self, board):
        mask = 0 if self.selected is None else chess.BB_SQUARES[self.selected]
        return board.generate_legal_moves(from_mask=mask)

    def click_board(self, board, pos):
        if self.promotion:
            for rect, kind in self.promo_buttons:
                if rect.collidepoint(pos):
                    move = next(m for m in self.promotion if m.promotion == kind)
                    self.clear_selection()
                    return move
            return None
        col, row = (pos[0] - BX) // SQ, (pos[1] - BY) // SQ
        if not (0 <= col < 8 and 0 <= row < 8) or board.is_game_over():
            return None
        square = chess.square(col, 7 - row)
        moves = [m for m in self.selected_moves(board) if m.to_square == square]
        if moves:
            if moves[0].promotion:
                self.promotion = moves
                return None
            self.clear_selection()
            return moves[0]
        piece = board.piece_at(square)
        self.selected = square if piece and piece.color == board.turn else None
        return None
