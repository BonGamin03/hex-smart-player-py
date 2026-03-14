from player import Player
from board import HexBoard
from math import inf
from collections import deque


# Vecinos en even-r offset layout (hex grid)
# Para fila par e impar los vecinos son distintos

def get_neighbors(row: int, col: int, size: int):

    EVEN_ROW_NEIGHBORS = [(-1, -1), (-1, 0), (0, -1), (0, 1), (1, -1), (1, 0)]
    ODD_ROW_NEIGHBORS  = [(-1,  0), (-1, 1), (0, -1), (0, 1), ( 1, 0), (1,  1)]
    
    """Devuelve vecinos válidos en even-r hex layout."""
    deltas = EVEN_ROW_NEIGHBORS if row % 2 == 0 else ODD_ROW_NEIGHBORS
    for dr, dc in deltas:
        r, c = row + dr, col + dc
        if 0 <= r < size and 0 <= c < size:
            yield r, c


# ---------------------------------------------------------------------------
# Heurística: Dijkstra de costo mínimo (resistencia)
# ---------------------------------------------------------------------------
def resistance_heuristic(board_matrix: list, player_id: int, size: int) -> float:
    """
    Estima la distancia mínima de conexión para `player_id` usando
    Dijkstra sobre el tablero hexagonal.

    Costo de una celda:
      - Si es del jugador         → 0  (ya ocupada, gratis)
      - Si está vacía             → 1  (hay que ocuparla)
      - Si es del oponente        → INF (bloqueada)

    Jugador 1 (id=1): conecta columna 0 → columna size-1  (izquierda-derecha)
    Jugador 2 (id=2): conecta fila 0  → fila  size-1    (arriba-abajo)

    Retorna distancia_rival - distancia_yo  (mayor = mejor para yo)
    """
    opp = 3 - player_id

    def dijkstra(pid: int) -> float:
        dist = [[inf] * size for _ in range(size)]
        heap = []  # (cost, row, col)

        if pid == 1:
            # Fuente: columna 0
            for r in range(size):
                cell = board_matrix[r][0]
                if cell != opp:
                    c0 = 0 if cell == pid else 1
                    if c0 < dist[r][0]:
                        dist[r][0] = c0
                        _heap_push(heap, c0, r, 0)
        else:
            # Fuente: fila 0
            for c in range(size):
                cell = board_matrix[0][c]
                if cell != opp:
                    c0 = 0 if cell == pid else 1
                    if c0 < dist[0][c]:
                        dist[0][c] = c0
                        _heap_push(heap, c0, 0, c)

        while heap:
            cost, r, c = _heap_pop(heap)
            if cost > dist[r][c]:
                continue
            for nr, nc in get_neighbors(r, c, size):
                cell = board_matrix[nr][nc]
                if cell == opp:
                    continue
                nc_cost = cost + (0 if cell == pid else 1)
                if nc_cost < dist[nr][nc]:
                    dist[nr][nc] = nc_cost
                    _heap_push(heap, nc_cost, nr, nc)

        if pid == 1:
            return min(dist[r][size - 1] for r in range(size))
        else:
            return min(dist[size - 1][c] for c in range(size))

    my_dist  = dijkstra(player_id)
    opp_dist = dijkstra(opp)

    if opp_dist == inf and my_dist == inf:
        return 0.0
    if opp_dist == inf:
        return 1000.0
    if my_dist == inf:
        return -1000.0
    return float(opp_dist - my_dist)


# ---------------------------------------------------------------------------
# Min-heap manual (para no importar heapq — aunque heapq es stdlib)
# ---------------------------------------------------------------------------
import heapq

def _heap_push(h, cost, r, c):
    heapq.heappush(h, (cost, r, c))

def _heap_pop(h):
    return heapq.heappop(h)


# ---------------------------------------------------------------------------
# Verificación rápida de victoria vía BFS
# ---------------------------------------------------------------------------
def check_winner(board_matrix: list, size: int, player_id: int) -> bool:
    """BFS para verificar si player_id ganó."""
    opp_set = set()
    queue = deque()
    visited = [[False] * size for _ in range(size)]

    if player_id == 1:
        for r in range(size):
            if board_matrix[r][0] == player_id and not visited[r][0]:
                queue.append((r, 0))
                visited[r][0] = True
    else:
        for c in range(size):
            if board_matrix[0][c] == player_id and not visited[0][c]:
                queue.append((0, c))
                visited[0][c] = True

    while queue:
        r, c = queue.popleft()
        if player_id == 1 and c == size - 1:
            return True
        if player_id == 2 and r == size - 1:
            return True
        for nr, nc in get_neighbors(r, c, size):
            if not visited[nr][nc] and board_matrix[nr][nc] == player_id:
                visited[nr][nc] = True
                queue.append((nr, nc))
    return False


# ---------------------------------------------------------------------------
# Ordenamiento de movimientos (move ordering) para mejorar poda
# ---------------------------------------------------------------------------
def order_moves(moves: list, board_matrix: list, player_id: int, size: int) -> list:
    """
    Prioriza movimientos cerca del centro y de las propias fichas.
    Heurística ligera para mejorar la poda alpha-beta.
    """
    center = size / 2.0
    opp = 3 - player_id

    def score(move):
        r, c = move
        # Distancia al centro (menos = mejor)
        dist_center = abs(r - center) + abs(c - center)
        # Adyacencia a ficha propia (más = mejor)
        adj_own = sum(
            1 for nr, nc in get_neighbors(r, c, size)
            if board_matrix[nr][nc] == player_id
        )
        # Adyacencia a ficha rival (bloqueo)
        adj_opp = sum(
            1 for nr, nc in get_neighbors(r, c, size)
            if board_matrix[nr][nc] == opp
        )
        return -(adj_own * 2 + adj_opp * 1.5 - dist_center * 0.3)

    return sorted(moves, key=score)


# ---------------------------------------------------------------------------
# Minimax con poda Alpha-Beta e iterative deepening
# ---------------------------------------------------------------------------
class SmartPlayer(Player):
    """
    Jugador autónomo para HEX usando Minimax + poda Alpha-Beta.

    Estrategia:
    - Heurística basada en distancia de resistencia (Dijkstra) para cada
      jugador: evalúa qué tan cerca está cada uno de conectar sus lados.
    - Move ordering para maximizar la poda alpha-beta.
    - Iterative Deepening: profundidad adaptativa según tamaño del tablero.
    - Límite de tiempo implícito vía profundidad máxima controlada.
    - Detección inmediata de victorias/derrotas en el árbol.
    """

    def __init__(self, player_id: int):
        super().__init__(player_id)
        self.opponent_id = 3 - player_id

    # ------------------------------------------------------------------
    # Punto de entrada
    # ------------------------------------------------------------------
    def play(self, board: HexBoard) -> tuple:
        size = board.size
        matrix = board.board

        # Profundidad máxima según tamaño del tablero
        # Tableros grandes → menos profundidad para respetar el tiempo
        if size <= 5:
            max_depth = 6
        elif size <= 7:
            max_depth = 4
        elif size <= 11:
            max_depth = 3
        else:
            max_depth = 2

        moves = self._get_empty_cells(matrix, size)

        # Si hay muy pocos movimientos, podemos ir más profundo
        if len(moves) <= 10:
            max_depth = min(max_depth + 2, 8)

        # Si es la primera jugada, jugar en el centro
        if len(moves) == size * size:
            center = size // 2
            return (center, center)

        best_move = moves[0]
        best_val = -inf

        # Iterative deepening desde profundidad 1 hasta max_depth
        for depth in range(1, max_depth + 1):
            val, move = self._minimax_root(matrix, size, depth)
            if move is not None:
                best_move = move
                best_val = val
            # Poda temprana: si encontramos victoria segura
            if best_val >= 900:
                break

        return best_move

    # ------------------------------------------------------------------
    # Raíz del minimax
    # ------------------------------------------------------------------
    def _minimax_root(self, matrix, size, depth):
        moves = self._get_empty_cells(matrix, size)
        moves = order_moves(moves, matrix, self.player_id, size)

        best_val = -inf
        best_move = None
        alpha = -inf
        beta = inf

        for r, c in moves:
            matrix[r][c] = self.player_id

            # Victoria inmediata → retornar sin buscar más
            if check_winner(matrix, size, self.player_id):
                matrix[r][c] = 0
                return 1000.0, (r, c)

            val = self._minimax(
                matrix, size, depth - 1,
                alpha, beta,
                is_maximizing=False
            )
            matrix[r][c] = 0

            if val > best_val:
                best_val = val
                best_move = (r, c)
            alpha = max(alpha, best_val)

        return best_val, best_move

    # ------------------------------------------------------------------
    # Minimax recursivo con poda alpha-beta
    # ------------------------------------------------------------------
    def _minimax(
        self,
        matrix: list,
        size: int,
        depth: int,
        alpha: float,
        beta: float,
        is_maximizing: bool,
    ) -> float:

        current_player = self.player_id if is_maximizing else self.opponent_id

        # --- Nodo terminal ---
        if depth == 0:
            return resistance_heuristic(matrix, self.player_id, size)

        moves = self._get_empty_cells(matrix, size)
        if not moves:
            return resistance_heuristic(matrix, self.player_id, size)

        moves = order_moves(moves, matrix, current_player, size)

        if is_maximizing:
            max_eval = -inf
            for r, c in moves:
                matrix[r][c] = self.player_id

                if check_winner(matrix, size, self.player_id):
                    matrix[r][c] = 0
                    return 1000.0

                eval_ = self._minimax(matrix, size, depth - 1, alpha, beta, False)
                matrix[r][c] = 0

                max_eval = max(max_eval, eval_)
                alpha = max(alpha, eval_)
                if beta <= alpha:
                    break  # Poda beta
            return max_eval

        else:
            min_eval = inf
            for r, c in moves:
                matrix[r][c] = self.opponent_id

                if check_winner(matrix, size, self.opponent_id):
                    matrix[r][c] = 0
                    return -1000.0

                eval_ = self._minimax(matrix, size, depth - 1, alpha, beta, True)
                matrix[r][c] = 0

                min_eval = min(min_eval, eval_)
                beta = min(beta, eval_)
                if beta <= alpha:
                    break  # Poda alpha
            return min_eval

    # ------------------------------------------------------------------
    # Utilidad
    # ------------------------------------------------------------------
    def _get_empty_cells(self, matrix: list, size: int) -> list:
        """Retorna lista de celdas vacías."""
        return [
            (r, c)
            for r in range(size)
            for c in range(size)
            if matrix[r][c] == 0
        ]
