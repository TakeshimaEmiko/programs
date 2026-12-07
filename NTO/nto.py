import numpy as np
import sys

nocc =       #占有軌道の数
args = sys.argv

datfile = args[1]
logfile = args[2]
outfile = args[3]


# ---------- $VEC の読み込み (書式 I2, I3, 5E15.8) ----------
def read_vec(datfile):
    with open(datfile) as f:
        lines = f.readlines()
        f.seek(0)
        for i, line in enumerate(f):
            if '$VEC' in line:
                start = i
        end = next(i for i in range(start + 1, len(lines)) if lines[i].strip().upper().startswith('$END'))
        

    mos, cur = [], []
    for l in lines[start + 1:]:
        if '$END' in l:
            break
        else:
            l = l.rstrip('\n')
            lineno = int(l[2:5])
            body = l[5:]            #MO係数
            vals = [float(body[k:k + 15]) for k in range(0, len(body), 15)
                if body[k:k + 15].strip()]
            if lineno == 1 and cur:       # 新しいMOの開始（mosにそれまでのMO係数を追加）
                mos.append(cur)
                cur = []
            cur.extend(vals)              #新しいMOでない場合、curにMO係数を追加
    mos.append(cur)                   #最後のMO係数を追加
    C = np.array(mos).T               # (nao, nmo)に変形
    return C, lines, start, end


# ---------- 励起振幅の読み込み (full TD-DFT, X と Y) ----------
def read_state(logfile):
    amp_line = 0
    with open(logfile) as f:
        lines = f.readlines()
        f.seek(0)
        for i,line in enumerate(f):
            if 'STATE #   1  ENERGY =' in line:
                amp_line = i

        f.seek(0)

        trans=[]

        for line in lines[amp_line+8:]:
            if not line.strip():
                break
            else:  
                line = line.strip().split()
                trans.append((int(line[0]), int(line[1]), float(line[2]), float(line[3])))

    return trans



# ---------- メイン ----------
C, lines, start, end = read_vec(datfile)
nao, nmo = C.shape
print("nao, nmo =", nao, nmo)

trans = read_state(logfile)
T = np.zeros((nocc, nmo - nocc))     
for i, a, x, y in trans:
    T[i - 1, a - nocc - 1] += x + y         #遷移密度行列Tを生成

U, s, Vt = np.linalg.svd(T, full_matrices=True)   # U:(nocc,nocc), Vt:(nvirt,nvirt), sが新たなdiagonalな遷移密度行列
w = s**2 / np.sum(s**2)
print("NTO weights:", w[:5])

C_occ, C_virt = C[:, :nocc], C[:, nocc:]
C_hole = (C_occ @ U)[:, ::-1]        # 最後の列(=寄与最大)が nocc 番目 = HOMO になる　Uの1列目が寄与最大のholeなので逆にする必要あり
C_part = C_virt @ Vt.T               # 先頭の列(=寄与最大)が nocc+1 番目 = LUMO になる

# 注意: hole側は特異値の個数 nocc 個ぶんをすべて逆順にしているので、
# U の列 k (特異値 s[k]) は軌道番号 nocc-k に入る
C_new = np.hstack([C_hole, C_part])     #C_honeとC_partを連結、hole1~nocc, part1~nmo-noccの順にAO係数が並ぶ


def replace_mos(logfile, outfile, C_new, which="last"):
    """
    log の MOLECULAR ORBITALS ブロックの係数を C_new で置き換える。
    C_new: (nao, nmo)。列k = k+1番目のMO。
    """
    mo_line= 0
    with open(logfile) as f:
        lines = f.readlines()
        f.seek(0)
        for i, l in enumerate(f):
            if 'MOLECULAR ORBITALS' in l:
                mo_line = i

    nao, nmo = C_new.shape
    new = lines[:]
    done = 0          # 処理したMO数
    i = mo_line + 3                       
    replaced =[]

    while i < len(lines):
        # MO番号の行 (整数だけが並ぶ行) を探す
        toks = lines[i].split()
        if toks and len(toks) <= 5 and all(t.isdigit() for t in toks):
            mo_ids = [int(t) for t in toks]
            if replaced and mo_ids[0] != replaced[-1] + 1:
                break
            # i+1: エネルギー, i+2: 対称性, i+3 から nao 行ぶんがAOの行
            for a in range(nao):
                ln = lines[i + 3 + a]
                head = ln[:15]        # 'AO番号 原子 番号 種類' の部分 (後述の注意)
                vals = "".join(f"{C_new[a, m - 1]:11.6f}" for m in mo_ids)
                new[i + 3 + a] = head + vals + "\n"
            replaced.extend(mo_ids)
            i += 3 + nao
        elif replaced and toks:
            break
        else:
            i += 1

    with open(outfile, "w") as f:
        f.writelines(new)
    print("置き換えたMO数:", replaced[0], "~", replaced[-1], "個数:", len(replaced))


replace_mos(logfile, outfile, C_new, which="last")

print(np.abs(U @ U.T - np.eye(nocc)).max())                # ほぼ0
print(np.abs(C_hole @ C_hole.T - C_occ @ C_occ.T).max())   # ほぼ0
