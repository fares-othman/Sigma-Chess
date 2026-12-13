# Sigma Chess

A desktop chess analyzer that compares four ways to train a small neural network for move ordering. Play a move, change the search depth and compare the suggested replies, evaluations and search times side by side.

**Python · python-chess · NumPy · Pygame**

![Sigma Chess after 1.e4 e5 2.Nf3 Nc6 3.Bc4 Nf6, with all four methods suggesting Ng5](docs/results.png)

In this depth-3 run, all four methods recommended **Ng5** and evaluated the position at **+1.00** for White. They share the same evaluation and Alpha-Beta search. The network helps order candidate moves at the root, so different weights can still produce the same decision.

## Run locally

Use Python 3.12 with a graphical desktop. From the repository root, run the following in a virtual environment.

```bash
python -m pip install numpy python-chess pygame
python main.py
```

Keep the `images/` folder alongside the Python files. The models train at startup. The terminal reports training and validation loss, then the interface fills in the comparison table.

| Control | Action |
| --- | --- |
| Click a piece, then a destination | Play a legal move |
| − / + | Set search depth from 2 to 6, default 4 |
| U | Undo one move |
| N | Reset the board and draw new opening choices |

## How the comparison works

- [ai.py](ai.py) generates training and validation positions, evaluates seven position features and runs the search. The opening book covers up to four half-moves.
- **GA** evolves candidate weights. **PSO** searches with a swarm. **ANN** updates weights using backpropagation and gradient descent.
- **Hybrid** seeds PSO with the top GA candidates, refines the swarm result with gradient descent and selects the candidate with the lowest validation loss.
- [main.py](main.py) runs analysis in a background thread and discards stale results when the position changes. [gui.py](gui.py) renders the board and comparison table.

The methods run sequentially and share a search cache for each position. The displayed times include that effect. A controlled speed comparison would require a fresh cache for each method and identical opening choices.

## My contribution

I built the search and training comparison, integrated it with the Pygame board and added the controls and live results table so I could inspect all four approaches on the same position.
