import os
import sys


def color_sort(cands, adj):
    """Greedy colouring of cands in the complement graph.

    Returns (vertices, colours) with colours non-decreasing; colour k
    bounds any clique inside the prefix ending at that vertex by k.
    """
    classes = []
    pairs = []
    for v in cands:
        av = adj[v]
        k = 0
        for mask in classes:
            if not av & mask:
                break
            k += 1
        else:
            classes.append(0)
        classes[k] |= 1 << v
        pairs.append((k + 1, v))
    pairs.sort()
    return [v for _, v in pairs], [c for c, _ in pairs]


def max_clique_size(adj, n):
    """Size of a maximum clique of the graph given by bitmask adjacency."""
    # Greedy clique first, as a lower bound: repeatedly take the vertex
    # with most neighbours among those still available.
    avail = (1 << n) - 1
    best = 0
    while avail:
        v = -1
        deg = -1
        m = avail
        while m:
            lsb = m & -m
            u = lsb.bit_length() - 1
            d = (adj[u] & avail).bit_count()
            if d > deg:
                deg = d
                v = u
            m ^= lsb
        best += 1
        avail &= adj[v]

    order = sorted(range(n), key=lambda v: -adj[v].bit_count())
    cands, colors = color_sort(order, adj)

    def expand(cands, colors, depth):
        nonlocal best
        for i in range(len(cands) - 1, -1, -1):
            if depth + colors[i] <= best:
                return
            v = cands[i]
            av = adj[v]
            new = [u for u in cands[:i] if av >> u & 1]
            if new:
                nc, ncol = color_sort(new, adj)
                expand(nc, ncol, depth + 1)
            elif depth + 1 > best:
                best = depth + 1

    expand(cands, colors, 0)
    return best


def bipartite_cover(adj, n):
    """Minimum vertex cover size if bipartite (Koenig), else None."""
    color = [-1] * n
    left = []
    for s in range(n):
        if color[s] >= 0:
            continue
        color[s] = 0
        stack = [s]
        while stack:
            v = stack.pop()
            if color[v] == 0:
                left.append(v)
            m = adj[v]
            while m:
                lsb = m & -m
                u = lsb.bit_length() - 1
                m ^= lsb
                if color[u] < 0:
                    color[u] = color[v] ^ 1
                    stack.append(u)
                elif color[u] == color[v]:
                    return None
    match_r = [-1] * n

    def augment(v, seen):
        m = adj[v]
        while m:
            lsb = m & -m
            u = lsb.bit_length() - 1
            m ^= lsb
            if seen[u]:
                continue
            seen[u] = True
            if match_r[u] < 0 or augment(match_r[u], seen):
                match_r[u] = v
                return True
        return False

    size = 0
    for v in left:
        if augment(v, [False] * n):
            size += 1
    return size


def component_cover(adj, verts):
    """Minimum vertex cover of one connected component.

    adj holds global bitmasks; verts are the component's vertices.
    """
    n = len(verts)
    if n == 1:
        return 0
    index = {v: i for i, v in enumerate(verts)}
    local = [0] * n
    edges = 0
    for i, v in enumerate(verts):
        mask = 0
        m = adj[v]
        while m:
            lsb = m & -m
            u = lsb.bit_length() - 1
            m ^= lsb
            mask |= 1 << index[u]
        local[i] = mask
        edges += mask.bit_count()
    edges //= 2
    # A bipartite graph on n vertices has at most floor(n^2/4) edges.
    if edges <= n * n // 4:
        got = bipartite_cover(local, n)
        if got is not None:
            return got
    # Cover = complement of a maximum independent set, which is a
    # maximum clique of the complement graph.
    full = (1 << n) - 1
    comp = [full & ~local[i] & ~(1 << i) for i in range(n)]
    return n - max_clique_size(comp, n)


def solve(data):
    nums = iter(map(int, data.split()))
    t = next(nums, 0)
    out = []
    for _ in range(t):
        n = next(nums)
        m = next(nums)
        adj = [0] * n
        for _ in range(m):
            u = next(nums)
            v = next(nums)
            adj[u] |= 1 << v
            adj[v] |= 1 << u
        seen = 0
        total = 0
        for s in range(n):
            if seen >> s & 1 or not adj[s]:
                seen |= 1 << s
                continue
            comp = []
            stack = [s]
            seen |= 1 << s
            while stack:
                v = stack.pop()
                comp.append(v)
                m2 = adj[v] & ~seen
                while m2:
                    lsb = m2 & -m2
                    u = lsb.bit_length() - 1
                    m2 ^= lsb
                    seen |= 1 << u
                    stack.append(u)
            total += component_cover(adj, comp)
        out.append(str(total))
    return "\n".join(out) + ("\n" if out else "")


def main():
    names = []
    if os.path.isdir("/input"):
        names = [f for f in os.listdir("/input") if f.endswith(".in")]
    if names:
        os.makedirs("/output", exist_ok=True)
        for name in names:
            with open(os.path.join("/input", name), "rb") as fh:
                data = fh.read()
            with open(os.path.join("/output", name[:-3] + ".out"), "w") as fh:
                fh.write(solve(data))
    else:
        sys.stdout.write(solve(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()
