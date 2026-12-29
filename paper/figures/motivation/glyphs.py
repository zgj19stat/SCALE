"""TikZ glyphs for panel (a): the m-way arrays of possible hyperedges. Writes glyphs.tex.
Usage: python3 glyphs.py"""
import itertools, math, random
random.seed(4)
L = []
def add(s): L.append(s)
# m = 2: upper-triangular matrix of pairs, centre (1.45, 2.4), side 1.3, 8 x 8
def square(cx, cy, side, k, dark):
    x0, y0, h = cx - side / 2, cy + side / 2, side / k
    for i in range(k):
        for j in range(k):
            x, y = x0 + j * h, y0 - (i + 1) * h
            if j <= i:
                add(r'\fill[white,draw=cLine!45,line width=.2pt] (%.3f,%.3f) rectangle ++(%.3f,%.3f);' % (x, y, h, h))
                continue
            fill = 'cNavy' if (i, j) in dark else 'cRedBg'
            add(r'\fill[%s,draw=cRed!35,line width=.25pt] (%.3f,%.3f) rectangle ++(%.3f,%.3f);' % (fill, x, y, h, h))
square(1.05, 2.55, 0.96, 8, {(0, 2), (0, 5), (1, 3), (1, 7), (2, 6), (3, 4), (4, 7), (5, 6), (2, 3)})
# m = 3: cube with gridded visible faces
def cube(cx, cy, side, k, depth, dark):
    dx, dy = depth
    x0, y0 = cx - (side + dx) / 2, cy - (side + dy) / 2
    h = side / k
    def quad(p, u, v, fill):
        add(r'\fill[%s,draw=cRed!35,line width=.25pt] (%.3f,%.3f) -- ++(%.3f,%.3f) -- ++(%.3f,%.3f) -- ++(%.3f,%.3f) -- cycle;'
            % (fill, p[0], p[1], u[0], u[1], v[0], v[1], -u[0], -u[1]))
    for i in range(k):  # front face
        for j in range(k):
            quad((x0 + j * h, y0 + i * h), (h, 0), (0, h), 'cNavy' if ('f', i, j) in dark else 'cRedBg')
    du, dv = (dx / k, dy / k), None
    for i in range(k):  # top face
        for j in range(k):
            quad((x0 + j * h + i * dx / k, y0 + side + i * dy / k), (h, 0), (dx / k, dy / k), 'cNavy' if ('t', i, j) in dark else 'cRedBg!70!white')
    for i in range(k):  # right face
        for j in range(k):
            quad((x0 + side + j * dx / k, y0 + i * h + j * dy / k), (dx / k, dy / k), (0, h), 'cNavy' if ('r', i, j) in dark else 'cRed!16!white')
cube(2.6, 2.55, 0.84, 6, (.36, .26), {('f', 0, 4), ('f', 1, 1), ('f', 1, 2), ('f', 2, 5), ('f', 3, 0), ('f', 3, 3), ('f', 4, 4), ('f', 5, 1), ('f', 5, 5), ('r', 2, 1), ('r', 4, 3)})
# m = 4: tesseract wireframe, outer and inner cube joined at corresponding corners
def cubepts(cx, cy, side, depth):
    dx, dy = depth
    x0, y0 = cx - (side + dx) / 2, cy - (side + dy) / 2
    return [(x0 + a * side + c * dx, y0 + b * side + c * dy) for a in (0, 1) for b in (0, 1) for c in (0, 1)]
O = cubepts(4.2, 2.55, 0.92, (.4, .29)); I = cubepts(4.2, 2.55, .44, (.19, .14))
edges = [(i, j) for i in range(8) for j in range(i) if bin(i ^ j).count('1') == 1]
# faint faces of the outer cube
for f in [(0, 2, 3, 1), (1, 3, 7, 5), (2, 3, 7, 6)]:
    add(r'\fill[cRedBg,opacity=.9] ' + ' -- '.join('(%.3f,%.3f)' % O[i] for i in f) + ' -- cycle;')
for P in (O, I):
    for i, j in edges:
        add(r'\draw[cRed!55,line width=.5pt] (%.3f,%.3f) -- (%.3f,%.3f);' % (*P[i], *P[j]))
for i in range(8):
    add(r'\draw[cRed!40,line width=.4pt] (%.3f,%.3f) -- (%.3f,%.3f);' % (*O[i], *I[i]))
for P in (O, I):
    for p in P: add(r'\fill[cRed!55] (%.3f,%.3f) circle (.028);' % p)
for p in (O[1], O[5], O[6], I[2], I[3], I[4], I[7]): add(r'\fill[cNavy,draw=white,line width=.3pt] (%.3f,%.3f) rectangle ++(.08,.08);' % (p[0] - .04, p[1] - .04))
# m = 10: Petrie projection of the 10-cube
d, R = 10, .193
vec = [(math.cos(math.pi * k / d), math.sin(math.pi * k / d)) for k in range(d)]
pts = {}
for v in itertools.product((0, 1), repeat=d):
    x = sum(b * c[0] for b, c in zip(v, vec)); y = sum(b * c[1] for b, c in zip(v, vec))
    pts[v] = (x, y)
cxm = sum(p[0] for p in pts.values()) / len(pts); cym = sum(p[1] for p in pts.values()) / len(pts)
CX, CY = 6.0, 2.55
P10 = {v: (CX + R * (p[0] - cxm), CY + R * (p[1] - cym)) for v, p in pts.items()}
for v in P10:
    for k in range(d):
        if v[k] == 0:
            w = v[:k] + (1,) + v[k + 1:]
            add(r'\draw[cRed,opacity=.065,line width=.18pt] (%.3f,%.3f) -- (%.3f,%.3f);' % (*P10[v], *P10[w]))
for v, p in P10.items(): add(r'\fill[cRed!60] (%.3f,%.3f) circle (.011);' % p)
for v in random.sample([w for w in sorted(P10) if math.hypot(P10[w][0] - CX, P10[w][1] - CY) > .22], 20): add(r'\fill[cNavy,draw=white,line width=.3pt] (%.3f,%.3f) rectangle ++(.08,.08);' % (P10[v][0] - .04, P10[v][1] - .04))
ext = max(abs(p[0] - CX) for p in P10.values()), max(abs(p[1] - CY) for p in P10.values())
print('10-cube half extents', [round(e, 2) for e in ext], 'lines', len(L))
open('glyphs.tex', 'w').write('\n'.join(L) + '\n')
