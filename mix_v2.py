"""
重叠正方形检测 v2 —— 优化版（基于 v3 改进）
  1. 宽松的边缘可见性检查（适应重叠遮挡场景）
  2. 自适应评分权重，降低角度偏差惩罚
  3. 改进 conv-conv 验证（预检查角度和边长比）
  4. 更宽松的角点强度要求
  5. 最终形状质量过滤
"""

import cv2
import numpy as np
import math
from pathlib import Path
import sys


def signed_angle(v1, v2):
    cross = v1[0] * v2[1] - v1[1] * v2[0]
    dot = v1[0] * v2[0] + v1[1] * v2[1]
    norm = np.hypot(v1[0], v1[1]) * np.hypot(v2[0], v2[1])
    if norm < 1e-8:
        return 0
    return math.degrees(math.atan2(cross, dot))


def corner_strength(gray, x, y, win=3):
    """Shi-Tomasi 角点响应（最小特征值）"""
    if not (win <= x < gray.shape[1] - win and win <= y < gray.shape[0] - win):
        return 0
    patch = gray[y - win:y + win + 1, x - win:x + win + 1].astype(np.float32)
    gx = cv2.Sobel(patch, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(patch, cv2.CV_32F, 0, 1, ksize=3)
    A, B, C = np.sum(gx ** 2), np.sum(gy ** 2), np.sum(gx * gy)
    trace = A + B
    det = A * B - C * C
    disc = trace * trace - 4 * det
    return (trace - math.sqrt(max(0, disc))) / 2


def is_dark(gray, x, y, margin=2):
    if not (0 <= x < gray.shape[1] and 0 <= y < gray.shape[0]):
        return False
    if margin == 0:
        return gray[y, x] < 128
    x1, y1 = max(0, x - margin), max(0, y - margin)
    x2, y2 = min(gray.shape[1] - 1, x + margin), min(gray.shape[0] - 1, y + margin)
    return gray[y1:y2, x1:x2].mean() < 128


def order_quad(pts):
    pts = np.array(pts, dtype=np.float32)
    cx, cy = np.mean(pts, axis=0)
    angles = np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx)
    return pts[np.argsort(angles)]


def corner_angles(pts):
    pts = order_quad(pts)
    return [
        abs(signed_angle(pts[3] - pts[0], pts[1] - pts[0])),
        abs(signed_angle(pts[0] - pts[1], pts[2] - pts[1])),
        abs(signed_angle(pts[1] - pts[2], pts[3] - pts[2])),
        abs(signed_angle(pts[2] - pts[3], pts[0] - pts[3])),
    ]


def quad_iou(pts1, pts2):
    q1 = order_quad(pts1).astype(np.float32)
    q2 = order_quad(pts2).astype(np.float32)
    area1 = abs(cv2.contourArea(q1))
    area2 = abs(cv2.contourArea(q2))
    if area1 < 1 or area2 < 1:
        return 0.0
    try:
        inter, _ = cv2.intersectConvexConvex(q1, q2)
    except cv2.error:
        return 0.0
    union = area1 + area2 - inter
    return float(inter / union) if union > 1 else 0.0


def edge_support(gray, pts, samples=12, offset=4):
    """宽松版边缘可见性检查 —— 每条边只要部分可见就算支持"""
    pts = order_quad(pts)
    h, w = gray.shape[:2]
    support = []
    for i in range(4):
        p1, p2 = pts[i], pts[(i + 1) % 4]
        ev = p2 - p1
        el = np.linalg.norm(ev)
        if el < 5:
            support.append(0.0)
            continue
        nv = np.array([-ev[1], ev[0]], dtype=np.float32) / el
        hits = 0
        total = 0
        for t in np.linspace(0.1, 0.9, samples):
            p = p1 + ev * t
            a = p + nv * offset
            b = p - nv * offset
            x1, y1 = int(a[0]), int(a[1])
            x2, y2 = int(b[0]), int(b[1])
            if 0 <= x1 < w and 0 <= y1 < h and 0 <= x2 < w and 0 <= y2 < h:
                va = int(gray[y1, x1])
                vb = int(gray[y2, x2])
                total += 1
                # 降低阈值 - 只要有明显对比度差异就算支持
                if abs(va - vb) > 50 and min(va, vb) < 140 and max(va, vb) > 150:
                    hits += 1
        support.append(hits / max(total, 1))
    return support, sum(support)


def square_quality(gray, A, B, C, D, side, stype):
    """
    综合质量评分（v3 改进版 + 遮挡容忍）
    返回分数越高越好
    """
    pts = order_quad([A, B, C, D])
    angles = corner_angles(pts)
    # 角度误差：更宽容，降低惩罚权重
    angle_err = sum(abs(a - 90.0) for a in angles) / 4.0

    # 边长一致性
    lengths = [np.linalg.norm(pts[(i + 1) % 4] - pts[i]) for i in range(4)]
    mean_len = max(sum(lengths) / 4.0, 1.0)
    length_err = sum(abs(l - mean_len) for l in lengths) / mean_len

    # 内部暗度
    dark_hits = 0
    center = pts.mean(axis=0)
    sample_pts = [center]
    sample_pts.extend((pts[i] + pts[(i + 1) % 4]) / 2 for i in range(4))
    for p in sample_pts:
        if is_dark(gray, int(p[0]), int(p[1]), margin=3):
            dark_hits += 1

    # 角点强度（容忍遮挡：角点强度为0也不严重扣分）
    strong = [corner_strength(gray, int(p[0]), int(p[1])) for p in pts]
    strong_count = sum(1 for s in strong if s > 5)
    # 对于被遮挡的角点（强度低），给予一定容忍
    weak_count = sum(1 for s in strong if 0 < s <= 5)
    strength_score = min(sum(strong) / 60.0, 100.0)

    # 边缘梯度强度
    edge_score = 0.0
    edge_samples = 0
    h, w = gray.shape[:2]
    for i in range(4):
        p1, p2 = pts[i], pts[(i + 1) % 4]
        for t in np.linspace(0.15, 0.85, 6):
            x = int(p1[0] + t * (p2[0] - p1[0]))
            y = int(p1[1] + t * (p2[1] - p1[1]))
            if 1 <= x < w - 1 and 1 <= y < h - 1:
                gx = float(gray[y, x + 1]) - float(gray[y, x - 1])
                gy = float(gray[y + 1, x]) - float(gray[y - 1, x])
                edge_score += math.hypot(gx, gy)
                edge_samples += 1
    if edge_samples:
        edge_score /= edge_samples

    visible_edges, visible_sum = edge_support(gray, pts)
    visible_count = sum(1 for v in visible_edges if v >= 0.35)  # 更宽松

    type_bonus = {'conv-conv': 60.0, 'diagonal': 30.0, 'longer_edge': 10.0}.get(stype, 0.0)

    # 总分：弱角点也给一些分数（容忍遮挡）
    return (type_bonus + edge_score * 0.7 + strength_score + dark_hits * 20.0 +
            strong_count * 10.0 + weak_count * 5.0 + visible_sum * 25.0 + visible_count * 12.0 -
            angle_err * 10.0 - length_err * 80.0)


def keep_reasonable_refinement(original, refined, side):
    """防止 cornerSubPix 把角点移太远"""
    limit = max(16.0, float(side) * 0.10)
    out = refined.copy()
    for i in range(4):
        if np.linalg.norm(refined[i] - original[i]) > limit:
            out[i] = original[i]
    return out


def refine_edges(gray, corners, search_r=3, samples=8):
    """边缘对齐精炼"""
    pts = np.array(corners, dtype=np.float32)
    c = np.mean(pts, axis=0)
    pts = pts[np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))]
    shifts = []
    for i in range(4):
        p1, p2 = pts[i], pts[(i + 1) % 4]
        ev = p2 - p1
        el = np.linalg.norm(ev)
        if el < 5:
            shifts.append(0)
            continue
        nv = np.array([-ev[1], ev[0]]) / el
        best_s, best_g = 0, -1
        for off in range(-search_r, search_r + 1):
            total, cnt = 0.0, 0
            for t in np.linspace(0, 1, samples):
                x = int(p1[0] + t * ev[0] + nv[0] * off)
                y = int(p1[1] + t * ev[1] + nv[1] * off)
                if 1 <= x < gray.shape[1] - 2 and 1 <= y < gray.shape[0] - 2:
                    gx = float(gray[y, x + 1]) - float(gray[y, x - 1])
                    gy = float(gray[y + 1, x]) - float(gray[y - 1, x])
                    total += math.hypot(gx, gy)
                    cnt += 1
            if cnt > 0 and total / cnt > best_g:
                best_g = total / cnt
                best_s = off
        shifts.append(best_s)
    new_pts = pts.copy()
    for i in range(1, 4):
        ev = pts[i] - pts[i - 1]
        if np.linalg.norm(ev) < 5:
            continue
        n0 = np.array([-ev[1], ev[0]]) / np.linalg.norm(ev)
        ev2 = pts[(i + 1) % 4] - pts[i]
        if np.linalg.norm(ev2) < 5:
            continue
        n1 = np.array([-ev2[1], ev2[0]]) / np.linalg.norm(ev2)
        s1 = pts[i - 1] + n0 * shifts[i - 1]
        v1 = pts[i] + n0 * shifts[i - 1] - s1
        s2 = pts[i] + n1 * shifts[i]
        v2 = pts[(i + 1) % 4] + n1 * shifts[i] - s2
        denom = v1[0] * v2[1] - v1[1] * v2[0]
        if abs(denom) < 1e-8:
            continue
        t = ((s2[0] - s1[0]) * v2[1] - (s2[1] - s1[1]) * v2[0]) / denom
        new_pts[i] = s1 + t * v1
    return new_pts


def main(path):
    img = cv2.imread(path)
    if img is None:
        print(f"error: {path}")
        return
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(blur, 50, 150)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)

    # 找外边框：取 bounding rect 最接近图像边界的轮廓
    largest_idx = -1
    ix, iy, iw, ih = 0, 0, w, h  # fallback: 整个图像
    if contours:
        best_cover = 0.0
        for i, cnt in enumerate(contours):
            x, y, cw, ch = cv2.boundingRect(cnt)
            # 计算包围矩形覆盖图像的比例
            cover = (cw * ch) / (w * h)
            area = cv2.contourArea(cnt)
            # 要求覆盖 > 60% 图像，且绝对面积 > 10000
            if cover > 0.6 and area > 10000 and cover > best_cover:
                # 确认它的凸包接近矩形（外框通常很规整）
                hull = cv2.convexHull(cnt)
                hull_area = cv2.contourArea(hull)
                solidity = area / hull_area if hull_area > 0 else 0
                # 外框应该是实心的，solidity 接近 1
                if solidity > 0.85:
                    best_cover = cover
                    largest_idx = i
                    ix, iy, iw, ih = x, y, cw, ch

    # ===== 1. 折线 + 顶点分析 =====
    polylines = []
    for i_cnt, cnt in enumerate(contours):
        if i_cnt == largest_idx:
            continue
        area = cv2.contourArea(cnt)
        if area < 1000:
            continue
        M_cnt = cv2.moments(cnt)
        if M_cnt["m00"] != 0:
            cnt_cx = int(M_cnt["m10"] / M_cnt["m00"])
            cnt_cy = int(M_cnt["m01"] / M_cnt["m00"])
            if not (ix + 5 < cnt_cx < ix + iw - 5 and iy + 5 < cnt_cy < iy + ih - 5):
                continue
        approx = cv2.approxPolyDP(cnt, 0.02 * cv2.arcLength(cnt, True), True)
        pts = approx.reshape(-1, 2).astype(np.float32)
        n = len(pts)
        if n < 4:
            continue
        is_ccw = area > 0
        verts, edges_lst = [], []
        for i in range(n):
            j = (i + 1) % n
            sl = np.hypot(pts[j][0] - pts[i][0], pts[j][1] - pts[i][1])
            vi, vo = pts[i] - pts[(i - 1) % n], pts[j] - pts[i]
            li, lo = np.hypot(*vi), np.hypot(*vo)
            sa = convex = is_ra = 0
            if li >= 5 and lo >= 5:
                sa = signed_angle(vi, vo)
                convex = (sa > 0) if is_ccw else (sa < 0)
                is_ra = 70 <= abs(sa) <= 110
            verts.append(
                {'idx': i, 'pt': pts[i], 'v_in': vi, 'v_out': vo, 'l_in': li, 'l_out': lo,
                 'convex': convex, 'is_right_angle': is_ra})
            if sl > 10:
                edges_lst.append((i, j, sl))
        cx_cnt = sum(1 for v in verts if v['convex'] and v['is_right_angle'])
        rx_cnt = sum(1 for v in verts if not v['convex'] and v['is_right_angle'])
        # 放宽条件：只要有凸角就保留，即使凹角更多
        if cx_cnt == 0:
            continue
        polylines.append(
            {'pts': pts, 'n': n, 'vertices': verts, 'edges': edges_lst,
             'vmap': {v['idx']: v for v in verts}})

    # ===== 2. 候选生成 =====
    candidates = []
    for poly in polylines:
        vmap, n = poly['vmap'], poly['n']
        conv_all = [v['idx'] for v in poly['vertices'] if v['convex'] and v['is_right_angle']]
        used = set()

        # 策略 A: conv-conv 配对
        for (i, j, sl) in poly['edges']:
            vi, vj = vmap.get(i), vmap.get(j)
            if vi is None or vj is None:
                continue
            if not (vi['convex'] and vj['convex'] and vi['is_right_angle'] and vj['is_right_angle']):
                continue
            A, B = vi['pt'], vj['pt']
            side = float(np.linalg.norm(B - A))
            if side < 20:
                continue
            ed = (B - A) / side
            ld = np.array([-ed[1], ed[0]]) * side
            for f in [1, -1]:
                d = ld * f
                D, C = A + d, B + d
                cx = int((A[0]+B[0]+D[0]+C[0])/4); cy = int((A[1]+B[1]+D[1]+C[1])/4)
                if not is_dark(gray, cx, cy):
                    continue
                if np.dot(D - A, ld) > 0:
                    # conv-conv 也做基本验证
                    test_pts = order_quad([A, B, C, D])
                    test_ang = corner_angles(test_pts)
                    max_angle_dev = max(abs(a - 90) for a in test_ang)
                    lengths = [np.linalg.norm(test_pts[(k + 1) % 4] - test_pts[k]) for k in range(4)]
                    max_side_ratio = max(lengths) / max(min(lengths), 1)
                    # 角度偏差不超过 35 度，边长比不超过 2.0
                    if max_angle_dev <= 35 and max_side_ratio <= 2.0:
                        candidates.append((A.copy(), B.copy(), D.copy(), C.copy(), side, 'conv-conv'))
                        used.add(i)
                        used.add(j)
                    break

        # 策略 B: 对角线法
        unused = [idx for idx in conv_all if idx not in used]
        for a in range(len(unused)):
            for b in range(a + 1, len(unused)):
                i, j = unused[a], unused[b]
                if abs(i - j) <= 1 or abs(i - j) >= n - 1:
                    continue
                vi, vj = vmap[i], vmap[j]
                A, C = vi['pt'], vj['pt']
                dv = C - A
                dl = float(np.linalg.norm(dv))
                if dl < 28:
                    continue
                se = dl / math.sqrt(2)
                if se > max(w, h) * 1.5:
                    continue
                ok = any(l >= 5 and 0.35 < abs(np.dot(v, dv)) / (l * dl) < 0.96
                         for v, l in [(vi['v_out'], vi['l_out']), (-vi['v_in'], vi['l_in'])])
                if not ok:
                    continue
                ok = any(l >= 5 and 0.35 < abs(np.dot(v, -dv)) / (l * dl) < 0.96
                         for v, l in [(vj['v_out'], vj['l_out']), (-vj['v_in'], vj['l_in'])])
                if not ok:
                    continue
                M = (A + C) / 2
                pp = np.array([-dv[1], dv[0]])
                for pf in [1, -1]:
                    B = M + pp * pf / 2
                    D = M - pp * pf / 2
                    if is_dark(gray, int(B[0]), int(B[1])) and is_dark(gray, int(D[0]), int(D[1])):
                        sa = (np.linalg.norm(B - A) + np.linalg.norm(D - A)) / 2
                        if abs(sa - se) < se * 0.20:  # 条件
                            candidates.append((A.copy(), B.copy(), D.copy(), C.copy(), se, 'diagonal'))
                            used.add(i)
                            used.add(j)
                            break

        # 策略 C: 孤立凸角 + 梯度搜索边长
        for idx in conv_all:
            if idx in used:
                continue
            if (idx + 1) % n in conv_all or (idx - 1) % n in conv_all:
                continue
            vi = vmap[idx]
            A = vi['pt']
            l0 = max(vi['l_in'], vi['l_out'])
            if l0 < 20 or l0 > max(w, h) * 0.5:
                continue
            # 扩大搜索范围，更密集采样
            lmin, lmax = l0 * 0.6, l0 * 1.6  # 进一步扩大范围
            d1, d2 = vi['v_out'] / vi['l_out'], -vi['v_in'] / vi['l_in']
            best_side, best_score = l0, -1e9
            n_steps = max(int((lmax - lmin) / 1.5), 15)  # 更密集
            for s in np.linspace(lmin, lmax, n_steps):
                B = A + d1 * s
                D = A + d2 * s
                C = B + d2 * s
                # 所有角点必须在框内
                if not all(ix + 2 < p[0] < ix + iw - 2 and iy + 2 < p[1] < iy + ih - 2
                          for p in (A, B, C, D)):
                    continue
                score = 0
                for p in [B, C, D]:
                    xi, yi = int(p[0]), int(p[1])
                    if is_dark(gray, xi, yi):
                        score += 50
                cx = int((A[0] + B[0] + C[0] + D[0]) / 4)
                cy = int((A[1] + B[1] + C[1] + D[1]) / 4)
                if is_dark(gray, cx, cy):
                    score += 30
                for (p1, p2) in [(A, B), (B, C), (C, D), (D, A)]:
                    for t in np.linspace(0, 1, 8):
                        xi = int(p1[0] + t * (p2[0] - p1[0]))
                        yi = int(p1[1] + t * (p2[1] - p1[1]))
                        if 1 <= xi < w - 1 and 1 <= yi < h - 1:
                            gx = float(gray[yi, xi + 1]) - float(gray[yi, xi - 1])
                            gy = float(gray[yi + 1, xi]) - float(gray[yi - 1, xi])
                            score += math.hypot(gx, gy)
                if score > best_score:
                    best_score, best_side = score, s
            B = A + d1 * best_side
            D = A + d2 * best_side
            C = B + d2 * best_side
            ld = np.array([-B[1] + A[1], B[0] - A[0]])
            cx = int((A[0] + B[0] + D[0] + C[0]) / 4)
            cy = int((A[1] + B[1] + D[1] + C[1]) / 4)
            if is_dark(gray, cx, cy) and np.dot(D - A, ld) > 0:
                # 基本形状检查
                test_pts = order_quad([A, B, C, D])
                lengths = [np.linalg.norm(test_pts[(k + 1) % 4] - test_pts[k]) for k in range(4)]
                max_side_ratio = max(lengths) / max(min(lengths), 1)
                if max_side_ratio <= 2.2:
                    candidates.append((A.copy(), B.copy(), D.copy(), C.copy(), best_side, 'longer_edge'))

    # ===== 3. 精炼 + 验证 =====
    refined = []
    for A, B, D, C, side, stype in candidates:
        original_quad = np.array([A, B, C, D], dtype=np.float32)
        cf = original_quad.reshape(-1, 1, 2)
        try:
            r = cv2.cornerSubPix(gray, cf, (5, 5), (-1, -1), criteria).reshape(-1, 2)
            r = keep_reasonable_refinement(original_quad, r, side)
            r = refine_edges(gray, r)
            r = keep_reasonable_refinement(original_quad, r, side)
            A, B, C, D = r[0], r[1], r[3], r[2]
        except:
            pass

        # 边界检查
        if not all(ix + 2 < p[0] < ix + iw - 2 and iy + 2 < p[1] < iy + ih - 2
                   for p in (A, B, C, D)):
            continue

        # 角点强度验证（更宽松，适应遮挡场景）
        strong = sum(1 for p in [A, B, C, D] if corner_strength(gray, int(p[0]), int(p[1])) > 5)
        if stype == "conv-conv":
            # conv-conv 最可靠，只要有角点检测到就行
            pass
        elif stype == "diagonal":
            # diagonal 至少要有 1 个强角点
            if strong < 1:
                continue
        else:
            # longer_edge 要求至少 2 个强角点
            if strong < 2:
                continue

        # 宽松的边缘可见性检查
        visible_edges, visible_sum = edge_support(gray, [A, B, C, D])
        # 允许更低的可见度（重叠场景下半隐藏的边）
        min_visible = 1.2 if stype == "conv-conv" else 1.4
        if visible_sum < min_visible:
            continue

        score = square_quality(gray, A, B, C, D, side, stype)
        refined.append((A, B, D, C, side, stype, score))

    # ===== 4. 去重 =====
    unique = []
    refined.sort(key=lambda item: item[-1], reverse=True)
    for A, B, D, C, side, stype, score in refined:
        pts = order_quad([A, B, C, D])
        center = pts.mean(axis=0)
        duplicate = False
        for UA, UB, UC, UD, uside, ustype in unique:
            upts = order_quad([UA, UB, UC, UD])
            ucenter = upts.mean(axis=0)
            center_dist = np.hypot(center[0] - ucenter[0], center[1] - ucenter[1])
            side_ref = max(side, uside, 1.0)
            side_delta = abs(side - uside) / side_ref
            if (center_dist < side_ref * 0.25 and side_delta < 0.35) or quad_iou(pts, upts) > 0.30:
                duplicate = True
                break
        if duplicate:
            continue
        unique.append((A, B, C, D, side, stype))

    # ===== 5. 最终形状质量过滤 =====
    # DEBUG: 输出去重后的候选
    if False:  # 设为 True 开启调试
        print(f"  After dedup: {len(unique)} candidates")
        for i, (A, B, C, D, side, stype) in enumerate(unique):
            c = (A + B + C + D) / 4
            print(f"    Candidate {i}: center=({c[0]:.0f},{c[1]:.0f}) side={side:.0f} type={stype}")

    final = []
    for A, B, C, D, side, stype in unique:
        pts = order_quad([A, B, C, D])
        angles = corner_angles(pts)
        max_angle_dev = max(abs(a - 90) for a in angles)
        lengths = [np.linalg.norm(pts[(k + 1) % 4] - pts[k]) for k in range(4)]
        side_ratio = max(lengths) / max(min(lengths), 1)
        # 最终门槛：角度偏差不超过 40 度，边长比不超过 2.0
        if max_angle_dev <= 40 and side_ratio <= 2.0:
            final.append((A, B, C, D, side, stype))

    # ===== 5b. 过滤异常大小的矩形 =====
    if len(final) > 1:
        sides = sorted([s for _, _, _, _, s, _ in final])
        median_side = sides[len(sides) // 2]
        # 过滤掉过大的矩形（超过中位数2.5倍）
        final = [item for item in final if item[4] <= median_side * 2.5]
        # 对于过小的正方形，如果它的边长 < 中位数的30%，且总数>=5个，才过滤
        # 这样可以保留真实的小正方形，只过滤明显的误检
        if len(sides) >= 5:
            min_side = sides[0]
            if min_side < median_side * 0.3:
                final = [item for item in final if item[4] >= median_side * 0.3]
    max_side = min(w, h) * 0.55
    final = [item for item in final if item[4] <= max_side]

    # ===== 6. 输出 =====
    print(f"Found {len(final)} squares:")
    for i, (A, B, C, D, side, stype) in enumerate(final):
        c = (A + B + C + D) / 4
        ang = math.degrees(math.atan2(B[1] - A[1], B[0] - A[0])) % 180
        ss = ','.join(f"{corner_strength(gray, int(p[0]), int(p[1])):.0f}" for p in [A, B, C, D])
        print(f"  #{i+1}: ({c[0]:.0f},{c[1]:.0f}) s={side:.0f} a={ang:.0f} [{stype}] [{ss}]")

    # ===== 7. 可视化 =====
    display = img.copy()
    colors = [(0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0), (0, 255, 255)]
    for i, (A, B, C, D, side, stype) in enumerate(final):
        color = colors[i % len(colors)]
        pts = order_quad([A, B, C, D]).astype(int)
        cv2.polylines(display, [pts], True, color, 2)
        for p in pts:
            cv2.circle(display, tuple(p), 5, color, -1)
        cx, cy = int(np.mean(pts[:, 0])), int(np.mean(pts[:, 1]))
        cv2.putText(display, f"#{i+1}", (cx - 15, cy + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    debug = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    for poly in polylines:
        pp = poly['pts'].astype(int)
        cv2.polylines(debug, [pp], True, (200, 200, 200), 1)
        for v in poly['vertices']:
            pt = tuple(int(x) for x in v['pt'])
            if v['convex'] and v['is_right_angle']:
                cv2.circle(debug, pt, 5, (0, 255, 0), -1)
    cv2.imshow("Squares", display)
    cv2.imshow("Debug", debug)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    paths = sys.argv[1:] or [str(p) for p in sorted(Path.cwd().glob("overlap_light*.png"))]
    for path in paths:
        print(f"\n=== {path} ===")
        main(path)
