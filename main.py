import os
import sys

BIT = [1 << i for i in range(40)]


def mis_branch(adj, alive):
    """Maximum independent set size by branch and bound on bitmasks.

    Vertices of degree at most one are always taken (with their neighbour
    removed); otherwise branch on a vertex of maximum degree, taking it or
    leaving it out. Strong on sparse graphs.
    """
    def rec(alive):
        cnt = 0
        while alive:
            m = alive
            leaf = -1
            leaf_nb = 0
            bv = -1
            bd = -1
            while m:
                b = m & -m
                v = b.bit_length() - 1
                m ^= b
                nb = adj[v] & alive
                d = nb.bit_count()
                if d <= 1:
                    leaf = v
                    leaf_nb = nb
                    break
                if d > bd:
                    bd = d
                    bv = v
            if leaf >= 0:
                cnt += 1
                alive &= ~(BIT[leaf] | leaf_nb)
                continue
            a = rec(alive & ~(BIT[bv] | adj[bv]))
            b = rec(alive & ~BIT[bv])
            return cnt + (1 + a if a >= b else b)
        return cnt

    return rec(alive)


def mis_clique(adj, alive, deg_sum=0, deg_range=0):
    """Maximum independent set size as a maximum clique of the complement.

    Tomita-style branch and bound: candidates are greedily coloured in the
    complement graph, and the colour number bounds how much a branch can
    still add. Strong on medium and dense graphs. On irregular graphs of
    middling density, relabelling vertices by increasing degree first
    makes the colouring bound much tighter.
    """
    k = alive.bit_count()
    if deg_range >= 6 and 4 * k <= deg_sum <= 9 * k:
        verts = []
        m = alive
        while m:
            b = m & -m
            verts.append(b.bit_length() - 1)
            m ^= b
        verts.sort(key=lambda v: (adj[v] & alive).bit_count())
        idx = {v: i for i, v in enumerate(verts)}
        sub = [0] * k
        for i, v in enumerate(verts):
            mask = 0
            nb = adj[v] & alive
            while nb:
                b = nb & -nb
                mask |= BIT[idx[b.bit_length() - 1]]
                nb ^= b
            sub[i] = mask
        return mis_clique(sub, (1 << k) - 1)
    cadj = [0] * len(adj)
    m = alive
    while m:
        b = m & -m
        v = b.bit_length() - 1
        m ^= b
        cadj[v] = alive & ~adj[v] & ~b
    best = 0

    def colour_sort(pmask):
        verts = []
        colours = []
        k = 0
        while pmask:
            k += 1
            avail = pmask
            while avail:
                b = avail & -avail
                v = b.bit_length() - 1
                verts.append(v)
                colours.append(k)
                pmask &= ~b
                avail &= ~b & ~cadj[v]
        return verts, colours

    def expand(depth, verts, colours, cand):
        nonlocal best
        for i in range(len(verts) - 1, -1, -1):
            if depth + colours[i] <= best:
                return
            v = verts[i]
            cand &= ~BIT[v]
            new_p = cand & cadj[v]
            if new_p:
                nv, nc = colour_sort(new_p)
                expand(depth + 1, nv, nc, new_p)
            elif depth + 1 > best:
                best = depth + 1

    verts, colours = colour_sort(alive)
    expand(0, verts, colours, alive)
    return best


def cover_size(adj, n):
    """Exact minimum vertex cover size: n minus the largest independent set,
    summed over connected components."""
    if n == 0:
        return 0
    unseen = (1 << n) - 1
    total = 0
    while unseen:
        frontier = unseen & -unseen
        comp = 0
        deg_sum = 0
        min_d = 99
        max_d = 0
        while frontier:
            comp |= frontier
            nxt = 0
            m = frontier
            while m:
                b = m & -m
                v = b.bit_length() - 1
                m ^= b
                nxt |= adj[v]
                d = adj[v].bit_count()
                deg_sum += d
                if d < min_d:
                    min_d = d
                if d > max_d:
                    max_d = d
            frontier = nxt & unseen & ~comp
        unseen &= ~comp
        k = comp.bit_count()
        if k == 1:
            continue
        if deg_sum >= 7 * k:
            total += k - mis_clique(adj, comp, deg_sum, max_d - min_d)
            continue
        if deg_sum <= 4 * k and min_d <= 2:
            total += k - mis_branch(adj, comp)
            continue
        # Middle ground: peel forced leaves, then choose by kernel density.
        alive = comp
        forced = 0
        while alive:
            m = alive
            leaf = -1
            leaf_nb = 0
            while m:
                b = m & -m
                v = b.bit_length() - 1
                m ^= b
                nb = adj[v] & alive
                if nb.bit_count() <= 1:
                    leaf = v
                    leaf_nb = nb
                    break
            if leaf < 0:
                break
            forced += 1
            alive &= ~(BIT[leaf] | leaf_nb)
        if not alive:
            total += k - forced
            continue
        kk = alive.bit_count()
        dsum = 0
        kmin = 99
        kmax = 0
        m = alive
        while m:
            b = m & -m
            v = b.bit_length() - 1
            m ^= b
            d = (adj[v] & alive).bit_count()
            dsum += d
            if d < kmin:
                kmin = d
            if d > kmax:
                kmax = d
        if dsum >= 3 * kk:
            total += k - forced - mis_clique(adj, alive, dsum, kmax - kmin)
        else:
            total += k - forced - mis_branch(adj, alive)
    return total


def solve(data):
    nums = list(map(int, data.split()))
    if not nums:
        return ""
    t = nums[0]
    i = 1
    out = []
    for _ in range(t):
        n = nums[i]
        m = nums[i + 1]
        i += 2
        adj = [0] * n
        for _ in range(m):
            u = nums[i]
            v = nums[i + 1]
            i += 2
            adj[u] |= BIT[v]
            adj[v] |= BIT[u]
        out.append(str(cover_size(adj, n)))
    return "\n".join(out) + "\n"


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = [f for f in os.listdir(in_dir) if f.endswith(".in")]
    except OSError:
        names = []
    if names:
        os.makedirs(out_dir, exist_ok=True)
        for name in names:
            with open(os.path.join(in_dir, name), "rb") as fh:
                result = solve(fh.read())
            with open(os.path.join(out_dir, name[:-3] + ".out"), "w") as fh:
                fh.write(result)
    else:
        sys.stdout.write(solve(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()
