"""Mo Reversi entry point. The search uses only the Python standard library."""

import math
import random
from functools import lru_cache
from time import perf_counter


FULL = (1 << 64) - 1
FILE_A = 0x0101010101010101
FILE_H = FILE_A << 7
CORNERS = 0x8100000000000081
QUADRANT = 0x000000000F0F0F0F
QUADRANTS = (QUADRANT, QUADRANT << 4, QUADRANT << 32, QUADRANT << 36)
EMPTY_CORNER_NEIGHBORS = (
    (1, 0x0302),
    (1 << 7, 0xC040),
    (1 << 56, 0x0203000000000000),
    (1 << 63, 0x40C0000000000000),
)
POSITION = (
     30, -8,  7,  4,  4,  7, -8, 30,
     -8,-16, -2, -2, -2, -2,-16, -8,
      7, -2,  2,  1,  1,  2, -2,  7,
      4, -2,  1,  0,  0,  1, -2,  4,
      4, -2,  1,  0,  0,  1, -2,  4,
      7, -2,  2,  1,  1,  2, -2,  7,
     -8,-16, -2, -2, -2, -2,-16, -8,
     30, -8,  7,  4,  4,  7, -8, 30,
)
popcount = getattr(int, "bit_count", lambda value: bin(value).count("1"))


def _square_rays():
    rays = []
    directions = ((0, 1), (1, -1), (1, 0), (1, 1),
                  (0, -1), (-1, 1), (-1, 0), (-1, -1))
    for square in range(64):
        row, col = divmod(square, 8)
        lines = []
        for row_step, col_step in directions:
            r, c = row + row_step, col + col_step
            line = 0
            while 0 <= r < 8 and 0 <= c < 8:
                line |= 1 << (8 * r + c)
                r, c = r + row_step, c + col_step
            lines.append(line)
        rays.append((lines[:4], lines[4:]))
    return rays


SQUARE_RAYS = _square_rays()


def _ray(player, opponent, shift):
    """Find opponent runs on both sides of the player's anchors."""
    forward = (player << shift) & opponent
    backward = (player >> shift) & opponent
    pairs = opponent & (opponent << shift)
    forward |= (forward << shift) & opponent
    backward |= (backward >> shift) & opponent
    forward |= (forward << (2 * shift)) & pairs
    backward |= (backward >> (2 * shift)) & (pairs >> shift)
    forward |= (forward << (2 * shift)) & pairs
    backward |= (backward >> (2 * shift)) & (pairs >> shift)
    return forward, backward


@lru_cache(maxsize=32768)
def legal_moves(player, opponent):
    moves = 0
    inner = opponent & ~(FILE_A | FILE_H)
    for shift, mask in ((1, inner), (7, inner), (8, opponent), (9, inner)):
        forward, backward = _ray(player, mask, shift)
        moves |= (forward << shift) | (backward >> shift)
    return moves & (FULL ^ (player | opponent))


@lru_cache(maxsize=32768)
def apply_move(player, opponent, move):
    flips = 0
    inner = opponent & ~(FILE_A | FILE_H)
    for shift, mask in ((1, inner), (7, inner), (8, opponent), (9, inner)):
        forward, backward = _ray(move, mask, shift)
        if (forward << shift) & player:
            flips |= forward
        if (backward >> shift) & player:
            flips |= backward
    return player | move | flips, opponent ^ flips


def bits(mask):
    while mask:
        lowest = mask & -mask
        yield lowest
        mask ^= lowest


def boards_from_mo(board, color):
    player = opponent = 0
    for row in range(8):
        for col in range(8):
            piece = board[row][col]
            if piece == color:
                player |= 1 << (8 * row + col)
            elif piece in ("X", "O"):
                opponent |= 1 << (8 * row + col)
    return player, opponent


def coordinate(move):
    row, col = divmod(move.bit_length() - 1, 8)
    return "ABCDEFGH"[col] + str(row + 1)


def _position_value(move, occupied):
    value = POSITION[move.bit_length() - 1]
    if value in (-8, -16):
        for corner, neighbors in EMPTY_CORNER_NEIGHBORS:
            if neighbors & move:
                return 2 if occupied & corner else value
    return value


def _move_value(move, player, opponent, next_player, next_opponent, replies):
    value = _position_value(move, player | opponent)
    value -= 3 * popcount(replies)
    value -= 25 * popcount(replies & CORNERS)
    if popcount(player | opponent) >= 52:
        value += popcount(next_player) - popcount(next_opponent)
    return value


def _neighbors(mask):
    west = (mask & ~FILE_A) >> 1
    east = (mask & ~FILE_H) << 1
    row = mask | west | east
    return (west | east | (row >> 8) | (row << 8)) & FULL


@lru_cache(maxsize=32768)
def _evaluate(player, opponent):
    """Estimate the value to the side to move, including access to corners."""
    my_moves = legal_moves(player, opponent)
    their_moves = legal_moves(opponent, player)
    empty = FULL ^ (player | opponent)
    diff = popcount(player) - popcount(opponent)
    if not (my_moves | their_moves):
        return (1000 if diff > 0 else -1000 if diff < 0 else 0) + diff
    frontier = _neighbors(empty)
    remaining = popcount(empty)
    score = 9 * (popcount(my_moves) - popcount(their_moves))
    score += 5 * (popcount(opponent & frontier) - popcount(player & frontier))
    score += 3 * (popcount(_neighbors(opponent) & empty) - popcount(_neighbors(player) & empty))
    score += 110 * (popcount(player & CORNERS) - popcount(opponent & CORNERS))
    score += 45 * popcount(my_moves & CORNERS) - 24 * popcount(their_moves & CORNERS)
    for corner, neighbors in EMPTY_CORNER_NEIGHBORS:
        weight = -17 if empty & corner else 9
        score += weight * (popcount(player & neighbors) - popcount(opponent & neighbors))
    # Edge runs anchored to an owned corner cannot be flipped.
    for discs, sign in ((player, 1), (opponent, -1)):
        for corner in bits(discs & CORNERS):
            horizontal = 1 if corner & FILE_A else -1
            vertical = 8 if corner < 256 else -8
            for step in (horizontal, vertical):
                square = corner
                for _ in range(7):
                    square = square << step if step > 0 else square >> -step
                    if not square & discs:
                        break
                    score += sign * 12
    score += (4 if remaining <= 16 else -1) * diff
    return score


EXACT, LOWER, UPPER = 0, 1, -1


def _tactical(player, opponent, depth, alpha, beta, deadline, table, cache_bounds):
    if perf_counter() >= deadline:
        raise _SearchDeadline
    if depth == 0:
        return _evaluate(player, opponent)

    key = (player, opponent)
    entry = table.get(key)
    preferred = 0
    if entry is not None:
        saved_depth, value, bound, preferred = entry
        if cache_bounds and saved_depth == depth:
            if bound == EXACT or (bound == LOWER and value >= beta) or (bound == UPPER and value <= alpha):
                return value

    legal = legal_moves(player, opponent)
    if not legal:
        if legal_moves(opponent, player):
            return -_tactical(opponent, player, depth, -beta, -alpha, deadline, table, cache_bounds)
        return _evaluate(player, opponent)

    initial_alpha = alpha
    best = -2000
    occupied = player | opponent
    moves = sorted(
        bits(legal), key=lambda move: (move == preferred, _position_value(move, occupied)), reverse=True
    )
    best_move = moves[0]
    for move in moves:
        after, other = apply_move(player, opponent, move)
        score = -_tactical(other, after, depth - 1, -beta, -alpha, deadline, table, cache_bounds)
        if score > best:
            best, best_move = score, move
        alpha = max(alpha, best)
        if alpha >= beta:
            break

    bound = LOWER if best >= beta else UPPER if best <= initial_alpha else EXACT
    table[key] = depth, best, bound, best_move
    return best


def _root_priors(root, deadline):
    ordered = sorted(root.pending, key=lambda m: _position_value(m, root.player | root.opponent), reverse=True)
    scores = {}
    table = {}
    cache_bounds = 14 < popcount(root.player | root.opponent) <= 46
    for depth in range(1, 8):
        current = {}
        best = -2000
        try:
            for move in ordered:
                after, other = apply_move(root.player, root.opponent, move)
                score = -_tactical(
                    other, after, depth - 1, -2000, 45 - best, deadline, table, cache_bounds
                )
                current[move] = score
                best = max(best, score)
        except _SearchDeadline:
            break
        scores = current
        ordered.sort(key=scores.get, reverse=True)
    if not scores:
        return {}
    peak = max(scores.values())
    return {move: math.tanh((score - peak + 25) / 55) for move, score in scores.items()}


def _rollout(player, opponent, perspective, rng, guided):
    steps = 0
    horizon = 5 if guided and rng.randrange(3) else 64
    while True:
        legal = legal_moves(player, opponent)
        if not legal:
            if not legal_moves(opponent, player):
                return perspective * (popcount(player) - popcount(opponent))
            player, opponent, perspective = opponent, player, -perspective
            continue

        if guided and steps >= horizon:
            score = _evaluate(player, opponent)
            return 64 * perspective * score / (abs(score) + 140.0)
        steps += 1
        choices = list(bits(legal))
        corners = legal & CORNERS
        if guided and corners:
            move = rng.choice(list(bits(corners)))
            next_player, next_opponent = apply_move(player, opponent, move)
        elif guided and len(choices) > 1 and rng.randrange(8):
            best_value = -1000
            for move in rng.sample(choices, min(3, len(choices))):
                after, other = apply_move(player, opponent, move)
                reply = legal_moves(other, after)
                value = _move_value(move, player, opponent, after, other, reply)
                if value > best_value:
                    best_value, next_player, next_opponent = value, after, other
        else:
            next_player, next_opponent = apply_move(player, opponent, rng.choice(choices))
        player, opponent, perspective = next_opponent, next_player, -perspective


class _Node:
    # player and opponent are relative to this node's side to move.
    __slots__ = (
        "player", "opponent", "side", "move", "prior", "pending",
        "children", "visits", "total", "terminal",
    )

    def __init__(self, player, opponent, side, move=0, prior=0.0, legal=None):
        self.player = player
        self.opponent = opponent
        self.side = side
        self.move = move
        self.prior = prior
        if legal is None:
            legal = legal_moves(player, opponent)
        self.terminal = not legal and not legal_moves(opponent, player)
        self.pending = list(bits(legal)) if legal else ([] if self.terminal else [0])
        self.children = []
        self.visits = 0
        self.total = 0.0

    def expand(self, rng, guided):
        index = rng.randrange(len(self.pending))
        move = self.pending[index]
        self.pending[index] = self.pending[-1]
        self.pending.pop()
        prior = 0.0
        if move:
            player, opponent = apply_move(self.player, self.opponent, move)
            replies = legal_moves(opponent, player)
            if guided:
                value = _move_value(move, self.player, self.opponent, player, opponent, replies)
                prior = max(-1.0, min(1.0, (value + 15) / 35))
        else:
            player, opponent = self.player, self.opponent
            replies = legal_moves(opponent, player)
        child = _Node(opponent, player, -self.side, move, prior, replies)
        self.children.append(child)
        return child

    def select(self):
        exploration = 1.15 * math.sqrt(math.log(self.visits))
        return max(
            self.children,
            key=lambda child: (
                self.side * child.total / child.visits
                + exploration / math.sqrt(child.visits)
                + 1.3 * child.prior / (1 + child.visits)
            ),
        )


class _SearchDeadline(Exception):
    """Endgame time budget expired."""


def _final_flips(player, square):
    increasing, decreasing = SQUARE_RAYS[square]
    flips = 0
    for ray in increasing:
        anchors = player & ray
        if anchors:
            flips |= ray & ((anchors & -anchors) - 1)
    for ray in decreasing:
        anchors = player & ray
        if anchors:
            flips |= ray & -(1 << anchors.bit_length())
    return flips


def _last_square(player, opponent, empty):
    diff = popcount(player) - popcount(opponent)
    if empty:
        square = empty.bit_length() - 1
        flips = _final_flips(player, square)
        if flips:
            return diff + 1 + 2 * popcount(flips)
        flips = _final_flips(opponent, square)
        if flips:
            return diff - 1 - 2 * popcount(flips)
    return diff


def _two_empty_value(player, opponent, empty, beta):
    best = -65
    for move in bits(empty):
        after, other = apply_move(player, opponent, move)
        if other != opponent:
            # The opponent moves first on the last square when both sides can place.
            score = -_last_square(other, after, empty ^ move)
            best = max(best, score)
            if best >= beta:
                break
    return best


def _endgame_candidates(player, opponent, legal, empty, preferred=0):
    if legal & (legal - 1) == 0:
        after, other = apply_move(player, opponent, legal)
        return [((), legal, after, other)]
    odd_regions = 0
    for region in QUADRANTS:
        if popcount(empty & region) & 1:
            odd_regions |= region
    candidates = []
    for move in bits(legal):
        after, other = apply_move(player, opponent, move)
        replies = legal_moves(other, after)
        order = (move == preferred, bool(move & CORNERS), bool(move & odd_regions) - 2 * popcount(replies))
        candidates.append((order, move, after, other))
    candidates.sort(reverse=True)
    return candidates


def _endgame(player, opponent, alpha, beta, deadline, table):
    empty = FULL ^ (player | opponent)
    if empty & (empty - 1) == 0:
        return _last_square(player, opponent, empty)
    remaining = popcount(empty)
    if remaining == 2:
        value = _two_empty_value(player, opponent, empty, beta)
        if value > -65:
            return value
        value = _two_empty_value(opponent, player, empty, -alpha)
        if value > -65:
            return -value
        return popcount(player) - popcount(opponent)
    if remaining > 4 and perf_counter() >= deadline:
        raise _SearchDeadline
    key = (player, opponent)
    entry = table.get(key)
    if entry is not None:
        low, high, preferred = entry
        if low == high or low >= beta:
            return low
        if high <= alpha:
            return high
        alpha, beta = max(alpha, low), min(beta, high)
    else:
        low, high, preferred = -65, 65, 0
    initial_alpha, initial_beta = alpha, beta
    legal = legal_moves(player, opponent)
    if not legal:
        if legal_moves(opponent, player):
            return -_endgame(opponent, player, -beta, -alpha, deadline, table)
        return popcount(player) - popcount(opponent)

    candidates = _endgame_candidates(player, opponent, legal, empty, preferred)
    best = -65
    for _, move, after, other in candidates:
        if best == -65:
            score = -_endgame(other, after, -beta, -alpha, deadline, table)
        else:
            score = -_endgame(other, after, -alpha - 1, -alpha, deadline, table)
            if alpha < score < beta:
                score = -_endgame(other, after, -beta, -alpha, deadline, table)
        if score > best:
            best, preferred = score, move
        alpha = max(alpha, best)
        if alpha >= beta:
            break
    if best <= initial_alpha:
        high = min(high, best)
    elif best >= initial_beta:
        low = max(low, best)
    else:
        low = high = best
    table[key] = low, high, preferred
    return best


class AIPlayer:
    """Platform API: AIPlayer(color).get_move(board) returns 'A1' or None."""

    def __init__(self, color):
        self.color = color
        self.time_limit = 0.46
        self.max_iterations = None
        self.guided = True
        self.solve_endgame = True
        self.rng = random.Random()
        self._endgame_table = {}

    def get_move(self, board):
        deadline = perf_counter() + self.time_limit
        player, opponent = boards_from_mo(board, self.color)
        legal = legal_moves(player, opponent)
        if not legal:
            return None
        if legal & (legal - 1) == 0:
            return coordinate(legal)

        occupied = player | opponent
        fallback = max(bits(legal), key=lambda move: _position_value(move, occupied))
        empty_count = 64 - popcount(occupied)
        if self.solve_endgame and empty_count <= 12:
            # The additional two plies get a larger reserve for an inconclusive solve.
            early = empty_count > 10
            exact_seconds = 0.85 if early else 0.65
            reserve = 0.65 if early else 0.35
            endgame_deadline = perf_counter() + min(exact_seconds, self.time_limit * 2.5)
            deadline = endgame_deadline + self.time_limit * reserve
            candidates = sorted(
                bits(legal), key=lambda move: _position_value(move, occupied), reverse=True
            )
            best_score = -65
            unsolved = legal
            if len(self._endgame_table) > 75000:
                self._endgame_table.clear()
            try:
                for move in candidates:
                    after, other = apply_move(player, opponent, move)
                    score = -_endgame(
                        other, after, -65, -best_score, endgame_deadline, self._endgame_table
                    )
                    if score > best_score:
                        best_score, fallback = score, move
                    unsolved ^= move
                return coordinate(fallback)
            except _SearchDeadline:
                # Keep the exact incumbent and moves whose values remain unknown.
                legal = unsolved | fallback

        root = _Node(player, opponent, 1, legal=legal)
        tactical_deadline = perf_counter() + 0.58 * max(0, deadline - perf_counter())
        priors = _root_priors(root, tactical_deadline) if self.guided else {}
        while perf_counter() < deadline and (
            self.max_iterations is None or root.visits < self.max_iterations
        ):
            path = [root]
            node = root
            while not node.pending and node.children:
                node = node.select()
                path.append(node)
            if node.pending:
                node = node.expand(self.rng, self.guided)
                if len(path) == 1 and node.move in priors:
                    node.prior = priors[node.move]
                path.append(node)

            if node.terminal:
                diff = node.side * (popcount(node.player) - popcount(node.opponent))
            else:
                diff = _rollout(node.player, node.opponent, node.side, self.rng, self.guided)
            sign = (diff > 0) - (diff < 0)
            reward = 0.35 * sign + 0.65 * diff / 64
            for ancestor in path:
                ancestor.visits += 1
                ancestor.total += reward

        if root.children:
            def root_score(child):
                if not self.guided:
                    return child.visits, child.total / child.visits
                return (0.64 * child.prior + 0.36 * child.total / child.visits), child.visits

            best = max(root.children, key=root_score)
            fallback = best.move

        if self.solve_endgame and 13 <= empty_count <= 14:
            fallback = self._verify_endgame_move(player, opponent, legal, fallback)
        return coordinate(fallback)

    def _verify_endgame_move(self, player, opponent, legal, move):
        """Only change the chosen move when an exact search proves a better margin."""
        if len(self._endgame_table) > 75000:
            self._endgame_table.clear()
        empty = FULL ^ (player | opponent)
        deadline = perf_counter() + min(2.0, self.time_limit * 4.0)
        try:
            after, other = apply_move(player, opponent, move)
            score = -_endgame(other, after, -65, 65, deadline, self._endgame_table)
            for _, candidate, after, other in _endgame_candidates(player, opponent, legal ^ move, empty):
                value = -_endgame(other, after, -65, -score, deadline, self._endgame_table)
                if value > score:
                    move, score = candidate, value
        except _SearchDeadline:
            pass
        return move
