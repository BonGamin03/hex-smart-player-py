import argparse
from board import HexBoard
from random_player import RandomPlayer
from solution import SmartPlayer

from visualize import visualize   # tu archivo pygame
from visualize import show_board_once
import time


def play_game(size=9):

    board = HexBoard(size)

    p1 = SmartPlayer(1)
    p2 = RandomPlayer(2)

    turn = 1

    while True:
        start = time.time()

        if turn == 1:
            move = p1.play(board.clone())
        else:
            move = p2.play(board.clone())

        think_time = time.time() - start

        board.place_piece(move[0], move[1], turn)

        print("Jugador", turn, "jugó", move)
        print(board)
        show_board_once(board, turn, move, think_time)

        if board.check_connection(turn):
            print("Gana jugador", turn)
            visualize(board, turn)
            break

        if board.is_full():
            print("Empate")
            break

        turn = 2 if turn == 1 else 1

def main():
    parser = argparse.ArgumentParser(description="Hex Game")
    parser.add_argument("--size", type=int, default=9)
    args = parser.parse_args()

    play_game(size=args.size)

if __name__ == "__main__":
    main()