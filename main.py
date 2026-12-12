from queue import Empty, Queue
from threading import Event, Thread
from random import Random
from time import perf_counter
import traceback

import chess
import pygame

from ai import METHODS, alpha_beta, book_moves, training
from gui import GUI, table_values

class ChessGame:
    def __init__(self):
        self.gui = GUI()
        self.board = chess.Board()
        self.clock = pygame.time.Clock()
        self.new_book_draws()
        self.requests, self.events = Queue(), Queue()
        self.cancel = Event()
        self.version = 0
        self.ready = self.failed = False
        self.results = {}
        self.message = "Preparing models"

    def new_book_draws(self):
        rng = Random()
        self.book_draws = {name: rng.random() for name in METHODS}

    def worker(self):
        try:
            models = training(lambda text: self.events.put(("status", 0, text)))
            self.events.put(("ready", 0, None))
            while (request := self.requests.get()) is not None:
                version, board, depth, cancel, draws = request
                if cancel.is_set():
                    continue
                cache = {}
                try:
                    for name in METHODS:
                        forced, openings = book_moves(board, draws[name])
                        start = perf_counter()
                        move, score = alpha_beta(board, depth, models[name], forced=forced,
                                                 cancelled=cancel.is_set, cache=cache)
                        row = {"move": move, "score": score, "openings": openings,
                               "ms": (perf_counter() - start) * 1000}
                        if not cancel.is_set():
                            self.events.put(("row", version, (name, row)))
                except InterruptedError:
                    continue
        except Exception as error:
            traceback.print_exc()
            self.events.put(("error", 0, str(error)))

    def board_status(self):
        outcome = self.board.outcome()
        if outcome is not None:
            reason = outcome.termination.name.replace("_", " ").title()
            return f"{outcome.result()}  {reason}"
        side = "White" if self.board.turn else "Black"
        return f"{side} to move" + (" | Check" if self.board.is_check() else "")

    def progress(self):
        text = self.board_status()
        if self.board.is_game_over() or len(self.results) == len(METHODS):
            return text
        name = METHODS[len(self.results)]
        return f"{text} | {name} at depth {self.gui.depth}"

    def request_analysis(self):
        self.cancel.set()
        self.cancel = Event()
        self.version += 1
        self.results = {}
        if self.failed:
            return
        if self.ready:
            self.message = self.progress()
        if not self.board.is_game_over():
            request = self.version, self.board.copy(), self.gui.depth, self.cancel, self.book_draws
            self.requests.put(request)

    def receive_events(self):
        while True:
            try:
                kind, version, value = self.events.get_nowait()
            except Empty:
                return
            if kind == "status":
                self.message = value
            elif kind == "ready":
                self.ready = True
                self.message = self.progress()
            elif kind == "error":
                self.failed = True
                self.message = "Engine error | See terminal"
            elif kind == "row" and version == self.version:
                name, row = value
                if not self.results:
                    print(f"\nDepth {self.gui.depth} | {self.board_status()}")
                    print("Algorithm  Best move        Score   Move time")
                self.results[name] = row
                move, score, elapsed = table_values(self.board, row)
                print(f"{name:<10} {move:<10} {score:>7}   {elapsed}")
                self.message = self.progress()

    def handle_click(self, pos):
        delta = self.gui.depth_delta(pos)
        if delta:
            self.gui.depth += delta
            self.request_analysis()
            return
        move = self.gui.click_board(self.board, pos)
        if move is not None and move in self.board.legal_moves:
            self.board.push(move)
            self.request_analysis()

    def run(self):
        Thread(target=self.worker, daemon=True).start()
        self.request_analysis()
        running = True
        try:
            while running:
                self.receive_events()
                self.gui.render(self.board, self.results, self.message)
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        running = False
                        break
                    if event.type == pygame.KEYDOWN:
                        if event.key == pygame.K_n:
                            self.board.reset()
                            self.new_book_draws()
                        elif event.key == pygame.K_u and self.board.move_stack:
                            self.board.pop()
                        else:
                            continue
                        self.gui.clear_selection()
                        self.request_analysis()
                    elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                        self.handle_click(event.pos)
                self.clock.tick(60)
        finally:
            self.cancel.set()
            self.requests.put(None)
            pygame.quit()

if __name__ == "__main__":
    ChessGame().run()
