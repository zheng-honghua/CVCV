"""
重叠正方形检测 —— 实时摄像头版本 (基于 mix_v2)
  1. 轮廓顶点先 subpix 精炼再检测
  2. 长边法 + 梯度搜索最优边长
  3. 角点强度（Shi-Tomasi）验证
  4. 逐角点局部亚像素精炼
  5. 帧间跟踪 + EMA 时序平滑
"""

import cv2
import numpy as np
import math
import time


# ============================================================
#  基础工具函数
# ============================================================

def signed_angle(v1, v2):
    cross = v1[0] * v2[1] - v1[1] * v2[0]
    dot = v1[0] * v2[0] + v1[1] * v2[1]
    norm = math.hypot(v1[0], v1[1]) * math.hypot(v2[0], v2[1])
    if norm < 1e-8:
        return 0
    return math.degrees(math.atan2(cross, dot))


def corner_strength(gray, x, y, win=3):
    """Shi-Tomasi 角点响应（最小特征值）"""
    h, w = gray.shape[:2]
    if not (win <= x < w - win and win <= y < h - win):
        return 0
    patch = gray[y - win:y + win + 1, x - win:x + win + 1].astype(np.float32)
    gx = cv2.Sobel(patch, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(patch, cv2.CV_32F, 0, 1, ksize=3)
    A = (gx ** 2).sum()
    B = (gy ** 2).sum()
    C = (gx * gy).sum()
    trace = A + B
    det = A * B - C * C
    disc = trace * trace - 4 * det
    if disc <= 0:
        return 0
    return (trace - math.sqrt(disc)) / 2


def is_dark(gray, x, y, margin=2):
    h, w = gray.shape[:2]
    if not (0 <= x < w and 0 <= y < h):
        return False
    if margin == 0:
        return gray[y, x] < 128
    x1 = x - margin if x - margin > 0 else 0
    y1 = y - margin if y - margin > 0 else 0
    x2 = x + margin if x + margin < w - 1 else w - 1
    y2 = y + margin if y + margin < h - 1 else h - 1
    return gray[y1:y2, x1:x2].mean() < 128


def order_quad(pts):
    """顺时针排列四个角点，返回 np.float32 (4,2)"""
    if not isinstance(pts, np.ndarray) or pts.dtype != np.float32:
        pts = np.array(pts, dtype=np.float32)
    cx, cy = pts[:, 0].mean(), pts[:, 1].mean()
    angles = np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx)
    return pts[np.argsort(angles)]


def corner_angles(pts):
    """返回四个角点的角度（度），pts 为 (4,2) np.float32"""
    a0 = abs(signed_angle(pts[3] - pts[0], pts[1] - pts[0]))
    a1 = abs(signed_angle(pts[0] - pts[1], pts[2] - pts[1]))
    a2 = abs(signed_angle(pts[1] - pts[2], pts[3] - pts[2]))
    a3 = abs(signed_angle(pts[2] - pts[3], pts[0] - pts[3]))
    return [a0, a1, a2, a3]


def square_orientation(pts):
    """Return the first-edge angle modulo 90 degrees for square matching."""
    pts = order_quad(pts)
    v = pts[1] - pts[0]
    return math.degrees(math.atan2(v[1], v[0])) % 90.0


def angle_delta90(a, b):
    d = abs(a - b) % 90.0
    return min(d, 90.0 - d)


def quad_iou(pts1, pts2):
    """Convex quadrilateral IoU, used only as a stabilizer."""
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


def edge_support(gray, pts, samples=14, offset=4):
    """Return per-edge visible black/white contrast support and the sum."""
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
                if abs(va - vb) > 50 and min(va, vb) < 140 and max(va, vb) > 150:
                    hits += 1
        support.append(hits / max(total, 1))
    return support, sum(support)


def square_quality(gray, A, B, C, D, side, stype):
    """Score candidate stability before de-duplication."""
    pts = order_quad([A, B, C, D])
    angles = corner_angles(pts)
    angle_err = sum(abs(a - 90.0) for a in angles) / 4.0
    lengths = [np.linalg.norm(pts[(i + 1) % 4] - pts[i]) for i in range(4)]
    mean_len = max(sum(lengths) / 4.0, 1.0)
    length_err = sum(abs(l - mean_len) for l in lengths) / mean_len

    dark_hits = 0
    center = pts.mean(axis=0)
    sample_pts = [center]
    sample_pts.extend((pts[i] + pts[(i + 1) % 4]) / 2 for i in range(4))
    for p in sample_pts:
        if is_dark(gray, int(p[0]), int(p[1]), margin=3):
            dark_hits += 1

    strong = [corner_strength(gray, int(p[0]), int(p[1])) for p in pts]
    strong_count = sum(1 for s in strong if s > 5)
    strength_score = min(sum(strong) / 60.0, 100.0)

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
    visible_count = sum(1 for v in visible_edges if v >= 0.45)
    type_bonus = {'conv-conv': 60.0, 'diagonal': 30.0, 'longer_edge': 10.0}.get(stype, 0.0)

    # 边长比惩罚（鼓励正方形）
    max_len = max(lengths)
    min_len = max(min(lengths), 1.0)
    aspect_penalty = abs(1.0 - max_len / min_len) * 60.0

    return (type_bonus + edge_score * 0.7 + strength_score + dark_hits * 20.0 +
            strong_count * 10.0 + visible_sum * 25.0 + visible_count * 12.0 -
            angle_err * 10.0 - length_err * 80.0 - aspect_penalty)


def keep_reasonable_refinement(original, refined, side):
    limit = max(16.0, float(side) * 0.10)
    out = refined.copy()
    for i in range(4):
        if np.linalg.norm(refined[i] - original[i]) > limit:
            out[i] = original[i]
    return out


def refine_edges(gray, corners, search_r=3, samples=8):
    """边缘对齐精炼"""
    pts = np.array(corners, dtype=np.float32)
    c = pts.mean(axis=0)
    pts = pts[np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))]
    _norm = np.linalg.norm
    shifts = []
    for i in range(4):
        p1, p2 = pts[i], pts[(i + 1) % 4]
        ev = p2 - p1
        el = _norm(ev)
        if el < 5:
            shifts.append(0)
            continue
        nv = np.array([-ev[1], ev[0]]) / el
        best_s, best_g = 0, -1.0
        gh, gw = gray.shape[:2]
        for off in range(-search_r, search_r + 1):
            total, cnt = 0.0, 0
            for t in np.linspace(0, 1, samples):
                x = int(p1[0] + t * ev[0] + nv[0] * off)
                y = int(p1[1] + t * ev[1] + nv[1] * off)
                if 1 <= x < gw - 2 and 1 <= y < gh - 2:
                    gx = float(gray[y, x + 1]) - float(gray[y, x - 1])
                    gy = float(gray[y + 1, x]) - float(gray[y - 1, x])
                    total += math.hypot(gx, gy)
                    cnt += 1
            if cnt > 0:
                avg = total / cnt
                if avg > best_g:
                    best_g = avg
                    best_s = off
        shifts.append(best_s)
    new_pts = pts.copy()
    for i in range(1, 4):
        ev = pts[i] - pts[i - 1]
        if _norm(ev) < 5:
            continue
        n0 = np.array([-ev[1], ev[0]]) / _norm(ev)
        ev2 = pts[(i + 1) % 4] - pts[i]
        if _norm(ev2) < 5:
            continue
        n1 = np.array([-ev2[1], ev2[0]]) / _norm(ev2)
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


def refine_corners_individually(gray, corners, win_size=7, zero_zone=3):
    """逐角点局部亚像素精炼"""
    h, w = gray.shape[:2]
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.001)
    refined = corners.copy().reshape(-1, 1, 2).astype(np.float32)
    margin = win_size + zero_zone + 2
    for k in range(len(refined)):
        refined[k, 0, 0] = np.clip(refined[k, 0, 0], margin, w - 1 - margin)
        refined[k, 0, 1] = np.clip(refined[k, 0, 1], margin, h - 1 - margin)
    try:
        cv2.cornerSubPix(gray, refined, (win_size, win_size), (zero_zone, zero_zone), criteria)
    except cv2.error:
        pass
    return refined.reshape(-1, 2)


# ============================================================
#  ROI 检测（来自 real_olarec1.0.py）
# ============================================================

def find_inner_roi(gray, margin=4):
    """
    找最大矩形框，外框内缩 margin 作为 ROI。
    返回: (roi_mask, (ix, iy, iw, ih), (ox, oy, ow, oh))
    若未找到则返回 (None, None, None)
    """
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))

    contours, hierarchy = cv2.findContours(binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    if not contours or hierarchy is None:
        return None, None, None

    hierarchy = hierarchy[0]

    # 找近似矩形的轮廓中面积最大的（4 顶点 ≈ 矩形）
    rect_candidates = []
    for i, cnt in enumerate(contours):
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if len(approx) == 4 and cv2.contourArea(cnt) > 100:
            rect_candidates.append((cv2.contourArea(cnt), i, cnt))

    if not rect_candidates:
        return None, None, None

    largest_idx = max(rect_candidates, key=lambda x: x[0])[1]
    outer_cnt = contours[largest_idx]
    ox, oy, ow, oh = cv2.boundingRect(outer_cnt)

    # ROI = 外框内缩 margin
    ix, iy = ox + margin, oy + margin
    iw, ih = max(ow - 2 * margin, 1), max(oh - 2 * margin, 1)

    mask = np.zeros(gray.shape, dtype=np.uint8)
    mask[iy:iy + ih, ix:ix + iw] = 255
    return mask, (ix, iy, iw, ih), (ox, oy, ow, oh)


# ============================================================
#  正方形跟踪器 —— 跨帧匹配 + EMA 时序平滑
# ============================================================

class SquareTracker:
    def __init__(self, ema_alpha=0.25, max_lost_frames=12, min_stable_frames=2, draw_lost_frames=2):
        self.ema_alpha = ema_alpha
        self.max_lost_frames = max_lost_frames
        self.min_stable_frames = min_stable_frames
        self.draw_lost_frames = draw_lost_frames
        self.tracks = []

    def update(self, raw_squares, gray):
        raw_corners_list = []
        raw_meta = []
        for A, B, C, D, side, stype in raw_squares:
            corners = order_quad([A, B, C, D])
            raw_corners_list.append(corners)
            raw_meta.append((side, stype, square_orientation(corners)))

        refined_corners_list = [refine_corners_individually(gray, c) for c in raw_corners_list]
        raw_centers = [c.mean(axis=0) for c in refined_corners_list]
        track_centers = [t['center'] for t in self.tracks]

        matched_raw = set()
        matched_track = set()
        pairs = []

        nr = len(raw_centers)
        nt = len(track_centers)
        if nr and nt:
            matches = []
            for ri in range(nr):
                raw_side, _, raw_angle = raw_meta[ri]
                for ti in range(nt):
                    t = self.tracks[ti]
                    d = math.hypot(raw_centers[ri][0] - track_centers[ti][0],
                                   raw_centers[ri][1] - track_centers[ti][1])
                    side_ref = max(raw_side, t['side'], 1.0)
                    side_delta = abs(raw_side - t['side']) / side_ref
                    angle_delta = angle_delta90(raw_angle, t['orientation'])
                    overlap = quad_iou(refined_corners_list[ri], t['ordered'])
                    cost = d / max(side_ref * 0.35, 25.0) + side_delta * 2.5 + angle_delta / 18.0 + (1.0 - overlap) * 0.8
                    matches.append((cost, d, side_delta, angle_delta, overlap, ri, ti))

            for cost, d, side_delta, angle_delta, overlap, ri, ti in sorted(matches):
                if ri in matched_raw or ti in matched_track:
                    continue
                side = max(raw_meta[ri][0], self.tracks[ti]['side'])
                close_enough = d < max(side * 0.45, 35.0)
                shape_ok = side_delta < 0.35 and angle_delta < 28.0
                if (close_enough and shape_ok) or overlap > 0.28:
                    pairs.append((ri, ti))
                    matched_raw.add(ri)
                    matched_track.add(ti)

        a = self.ema_alpha
        keep = 1.0 - a

        for ri, ti in pairs:
            t = self.tracks[ti]
            new_c = refine_corners_individually(gray, refined_corners_list[ri], win_size=5, zero_zone=2)
            t['corners'] = a * new_c + keep * t['corners']
            t['side'] = a * raw_meta[ri][0] + keep * t['side']
            t['stype'] = raw_meta[ri][1]
            t['age'] += 1
            t['lost'] = 0
            t['center'] = t['corners'].mean(axis=0)
            t['ordered'] = order_quad(t['corners'])
            t['angles'] = corner_angles(t['ordered'])
            t['orientation'] = square_orientation(t['ordered'])

        for ti in range(len(self.tracks)):
            if ti not in matched_track:
                self.tracks[ti]['lost'] += 1

        self.tracks = [t for t in self.tracks if t['lost'] < self.max_lost_frames]

        next_id = max((t['id'] for t in self.tracks), default=-1) + 1
        for ri in range(nr):
            if ri not in matched_raw:
                c = refined_corners_list[ri]
                ordered = order_quad(c)
                self.tracks.append({
                    'id': next_id,
                    'corners': c,
                    'center': c.mean(axis=0),
                    'ordered': ordered,
                    'angles': corner_angles(ordered),
                    'side': raw_meta[ri][0],
                    'stype': raw_meta[ri][1],
                    'orientation': raw_meta[ri][2],
                    'age': 1,
                    'lost': 0,
                })
                next_id += 1

        stable = []
        for t in self.tracks:
            if t['age'] >= self.min_stable_frames and t['lost'] <= self.draw_lost_frames:
                stable.append((t['ordered'], t['angles'], t['side'], t['stype'],
                               t['id'], t['age'], t['center'], t['lost']))
        return stable


# ============================================================
#  核心检测（与 mix_v2 相同）
# ============================================================

def detect_squares(gray):
    """
    对灰度图进行正方形检测。
    返回值: [(A, B, C, D, side, stype), ...]
    """
    h, w = gray.shape[:2]
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(blur, 50, 150)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    # 找外边框：取最大轮廓的包围矩形（不要求是四边形）
    largest_idx = -1
    ix, iy, iw, ih = 0, 0, w, h  # fallback: 整个图像
    if contours:
        best_cover = 0.0
        for i, cnt in enumerate(contours):
            x, y, cw, ch = cv2.boundingRect(cnt)
            cover = (cw * ch) / (w * h)
            area = cv2.contourArea(cnt)
            if cover > 0.6 and area > 10000 and cover > best_cover:
                hull = cv2.convexHull(cnt)
                hull_area = cv2.contourArea(hull)
                solidity = area / hull_area if hull_area > 0 else 0
                if solidity > 0.85:
                    best_cover = cover
                    largest_idx = i
                    ix, iy, iw, ih = x, y, cw, ch

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
    _hypot = math.hypot
    _norm = np.linalg.norm

    # ===== 1. 折线 + 顶点分析 =====
    polylines = []
    for i_cnt, cnt in enumerate(contours):
        # 跳过最大轮廓本身，只处理其内部的轮廓
        if i_cnt == largest_idx:
            continue
        area = cv2.contourArea(cnt)
        if area < 1000:
            continue
        # 只处理最大矩形内部的轮廓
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
            sl = _hypot(pts[j][0] - pts[i][0], pts[j][1] - pts[i][1])
            v_prev = i - 1 if i > 0 else n - 1
            vi = pts[i] - pts[v_prev]
            vo = pts[j] - pts[i]
            li, lo = _hypot(vi[0], vi[1]), _hypot(vo[0], vo[1])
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
        if cx_cnt < rx_cnt:
            continue
        polylines.append({
            'pts': pts, 'n': n, 'vertices': verts, 'edges': edges_lst,
            'vmap': {v['idx']: v for v in verts}
        })

    # ===== 2. 三种检测策略 =====
    candidates = []
    for poly in polylines:
        vmap, n = poly['vmap'], poly['n']
        verts = poly['vertices']
        conv_all = [v['idx'] for v in verts if v['convex'] and v['is_right_angle']]
        used = set()

        # 策略1: conv-conv 配对
        for (i, j, sl) in poly['edges']:
            vi, vj = vmap.get(i), vmap.get(j)
            if vi is None or vj is None:
                continue
            if not (vi['convex'] and vj['convex'] and vi['is_right_angle'] and vj['is_right_angle']):
                continue
            A, B = vi['pt'], vj['pt']
            side = float(_norm(B - A))
            if side < 20:
                continue
            ed = (B - A) / side
            ld = np.array([-ed[1], ed[0]]) * side
            for f in (1, -1):
                d = ld * f
                D, C = A + d, B + d
                cx = int((A[0] + B[0] + D[0] + C[0]) / 4)
                cy = int((A[1] + B[1] + D[1] + C[1]) / 4)
                if not is_dark(gray, cx, cy):
                    continue
                if np.dot(D - A, ld) > 0:
                    # 所有角点必须在最大矩形内部
                    if not all(ix + 2 < p[0] < ix + iw - 2 and iy + 2 < p[1] < iy + ih - 2
                               for p in (A, B, C, D)):
                        continue
                    # 基本形状验证
                    test_pts = order_quad([A, B, C, D])
                    test_ang = corner_angles(test_pts)
                    max_angle_dev = max(abs(a - 90) for a in test_ang)
                    lengths = [np.linalg.norm(test_pts[(k + 1) % 4] - test_pts[k]) for k in range(4)]
                    max_side_ratio = max(lengths) / max(min(lengths), 1)
                    if max_angle_dev <= 35 and max_side_ratio <= 2.0:
                        candidates.append((A.copy(), B.copy(), D.copy(), C.copy(), side, 'conv-conv'))
                        used.add(i)
                        used.add(j)
                        break

        # 策略2: 对角线法
        unused = [idx for idx in conv_all if idx not in used]
        nu = len(unused)
        for a in range(nu):
            for b in range(a + 1, nu):
                i, j = unused[a], unused[b]
                if abs(i - j) <= 1 or abs(i - j) >= n - 1:
                    continue
                vi, vj = vmap[i], vmap[j]
                A, C = vi['pt'], vj['pt']
                dv = C - A
                dl = float(_norm(dv))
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
                for pf in (1, -1):
                    B = M + pp * pf / 2
                    D = M - pp * pf / 2
                    if is_dark(gray, int(B[0]), int(B[1])) and is_dark(gray, int(D[0]), int(D[1])):
                        sa = (_norm(B - A) + _norm(D - A)) / 2
                        if abs(sa - se) < se * 0.15:
                            # 所有角点必须在最大矩形内部
                            if all(ix + 2 < p[0] < ix + iw - 2 and iy + 2 < p[1] < iy + ih - 2
                                   for p in (A, B, C, D)):
                                candidates.append((A.copy(), B.copy(), D.copy(), C.copy(), se, 'diagonal'))
                                used.add(i)
                                used.add(j)
                                break

        # 策略3: 孤立凸角 + 梯度搜索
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
            lmin, lmax = l0 * 0.7, l0 * 1.5
            d1, d2 = vi['v_out'] / vi['l_out'], -vi['v_in'] / vi['l_in']
            best_side, best_score = l0, -1e9
            n_steps = max(int((lmax - lmin) / 1.5), 12)
            for s in np.linspace(lmin, lmax, n_steps):
                B = A + d1 * s
                D = A + d2 * s
                C = B + d2 * s
                # 边界检查
                if not all(ix + 2 < p[0] < ix + iw - 2 and iy + 2 < p[1] < iy + ih - 2
                          for p in (A, B, C, D)):
                    continue
                score = 0
                # 角点暗度检查
                if is_dark(gray, int(B[0]), int(B[1])):
                    score += 50
                if is_dark(gray, int(C[0]), int(C[1])):
                    score += 50
                if is_dark(gray, int(D[0]), int(D[1])):
                    score += 50
                cx = int((A[0] + B[0] + C[0] + D[0]) / 4)
                cy = int((A[1] + B[1] + C[1] + D[1]) / 4)
                if is_dark(gray, cx, cy):
                    score += 30
                # 边缘梯度
                edges_pairs = [(A, B), (B, C), (C, D), (D, A)] 
                for (p1, p2) in edges_pairs:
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
                if not all(ix + 2 < p[0] < ix + iw - 2 and iy + 2 < p[1] < iy + ih - 2
                           for p in (A, B, C, D)):
                    continue
                # 基本形状检查
                test_pts = order_quad([A, B, C, D])
                lengths = [np.linalg.norm(test_pts[(k + 1) % 4] - test_pts[k]) for k in range(4)]
                max_side_ratio = max(lengths) / max(min(lengths), 1)
                if max_side_ratio <= 2.2:
                    candidates.append((A.copy(), B.copy(), D.copy(), C.copy(), best_side, 'longer_edge'))

    # ===== 3. 精炼 + 角点强度验证 =====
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
        # 精炼后重新验证：所有角点必须在最大矩形内部
        if not all(ix + 2 < p[0] < ix + iw - 2 and iy + 2 < p[1] < iy + ih - 2
                   for p in (A, B, C, D)):
            continue
        strong = sum(1 for p in (A, B, C, D)
                     if corner_strength(gray, int(p[0]), int(p[1])) > 5)
        if stype == "conv-conv":
            if strong < 1:
                continue
        elif strong < 2:
            continue
        visible_edges, visible_sum = edge_support(gray, [A, B, C, D])
        visible_count = sum(1 for v in visible_edges if v >= 0.45)
        min_visible_sum = 1.75 if stype != "conv-conv" else 1.55
        if stype == "longer_edge" and side < min(w, h) * 0.16:
            min_visible_sum = 2.20
        if visible_sum < min_visible_sum:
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
            center_dist = _hypot(center[0] - ucenter[0], center[1] - ucenter[1])
            side_ref = max(side, uside, 1.0)
            side_delta = abs(side - uside) / side_ref
            if (center_dist < side_ref * 0.28 and side_delta < 0.35) or quad_iou(pts, upts) > 0.32:
                duplicate = True
                break
        if duplicate:
            continue
        unique.append((A, B, C, D, side, stype))

    # ===== 5. 过滤面积突变的矩形 =====
    if len(unique) > 1:
        sides = sorted([s for _, _, _, _, s, _ in unique])
        median_side = sides[len(sides) // 2]
        unique = [item for item in unique
                  if item[4] <= median_side * 2.5]
    # 绝对大小限制：边长不能超过图像短边的 55%
    max_side = min(w, h) * 0.55
    unique = [item for item in unique if item[4] <= max_side]

    return unique


# ============================================================
#  主循环
# ============================================================

def main():
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print("无法打开摄像头")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    cam_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    cam_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    tracker = SquareTracker(ema_alpha=0.18, max_lost_frames=18, min_stable_frames=2, draw_lost_frames=2)

    fps_counter = []
    GREEN = (0, 255, 0)
    YELLOW = (0, 255, 255)
    ORANGE = (0, 165, 255)

    roi_margin = 4   # ROI 内缩像素（来自 real_olarec1.0.py）
    print(f"Real-time square detection started.  Camera: {cam_w}x{cam_h}")
    print(f"  EMA α={tracker.ema_alpha}, ROI margin={roi_margin}")
    print("Press q to quit.")
    frame_count = 0
    prev_drawn = set()

    while True:
        t0 = time.time()

        ret, frame = cap.read()
        if not ret:
            print(f"\r摄像头读取失败 (帧 {frame_count})，重试中...", end='')
            time.sleep(0.1)
            continue

        frame_count += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # ── ROI 检测 ──
        roi_mask, roi_inner, roi_outer = find_inner_roi(gray, margin=roi_margin)

        if roi_mask is not None:
            ix, iy, iw, ih = roi_inner
            ox, oy, ow, oh = roi_outer

            # 裁剪到 ROI 内区域做检测
            gray_crop = gray[iy:iy + ih, ix:ix + iw]
            squares_crop = tracker.update(detect_squares(gray_crop), gray_crop)

            # 坐标偏移回全图
            squares = []
            for ordered, ang, side, stype, tid, age, (cx, cy), lost in squares_crop:
                ordered_full = ordered + np.array([ix, iy], dtype=np.float32)
                cx_full, cy_full = cx + ix, cy + iy
                squares.append((ordered_full, ang, side, stype, tid, age, (cx_full, cy_full), lost))
        else:
            # 未找到 ROI，回退到全图检测（v4 自带 border detection）
            roi_outer = None
            squares = tracker.update(detect_squares(gray), gray)

        # 绘制
        drawn = 0
        drawn_this_frame = set()
        for ordered, ang, side, stype, tid, age, (cx, cy), lost in squares:
            if tid in prev_drawn:
                if lost == 0 and not all(84 <= a <= 96 for a in ang):
                    continue
            else:
                if lost == 0 and not all(86 <= a <= 94 for a in ang):
                    continue

            drawn += 1
            drawn_this_frame.add(tid)
            pts_i = ordered.astype(np.int32)
            color = GREEN if lost == 0 else (0, 180, 180)
            cv2.polylines(frame, [pts_i], True, color, 2)
            for p in pts_i:
                cv2.circle(frame, tuple(p), 4, color, -1)
            center_i = (int(cx), int(cy))
            cv2.circle(frame, center_i, 5, ORANGE, -1)
            cv2.putText(frame, f"ID{tid}", (center_i[0] + 6, center_i[1] - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, ORANGE, 2)
        prev_drawn = drawn_this_frame

        # 绘制 ROI 外框（棕色）和内框（黄色虚线）
        if roi_outer is not None:
            ox, oy, ow, oh = roi_outer
            cv2.rectangle(frame, (ox, oy), (ox + ow, oy + oh), (255, 200, 100), 2)
            cv2.rectangle(frame, (ix, iy), (ix + iw, iy + ih), (255, 255, 0), 1)

        # FPS
        t1 = time.time()
        fps_counter.append(t1 - t0)
        if len(fps_counter) > 30:
            fps_counter.pop(0)
        fps = 1.0 / (sum(fps_counter) / len(fps_counter)) if fps_counter else 0

        cv2.putText(frame, f"FPS: {fps:.1f}  Drawn: {drawn}/{len(squares)}",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, YELLOW, 2)

        cv2.imshow("Real-time Square Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    cv2.waitKey(1)


if __name__ == "__main__":
    main()
