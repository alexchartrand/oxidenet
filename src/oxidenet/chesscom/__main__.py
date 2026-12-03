"""Demo: ``uv run python -m oxidenet.chesscom [username]``."""

import sys

from . import ChessComClient


def main() -> None:
    username = sys.argv[1] if len(sys.argv) > 1 else "1znogoud"
    with ChessComClient() as api:
        print(api.players.profile(username))
        print(api.players.stats(username))
        games = api.games.all(username)
        print(f"{len(games)} games loaded")
        if games:
            last = games[-1]
            print(f"Last game: {last.url} -> {last.player(username).result} vs {last.opponent(username).username}")


if __name__ == "__main__":
    main()
