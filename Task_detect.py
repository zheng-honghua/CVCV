"""
Task_detect —— 基于 task1_realtime v2，增加实际尺寸测量
=========================================================
检测多边形/圆形 + ROI 自动裁剪 + 时序稳定 + 真实尺寸换算。

标定方式：ROI 内框短边 = 13cm（可通过 --ref-cm 调整），以此为基准换算。
假设被检测物体与 ROI 框大致在同一平面。

换算公式：
  scale = ROI_SHORT_SIDE_CM / min(roi_w_px, roi_h_px)   (cm/像素)
  实际长度 = 像素长度 × scale
  实际面积 = 像素面积 × scale²

距离估算（针孔模型）：
  需要已知摄像头焦距（像素），可通过 --focal 传入或 --dist 标定。
  distance_cm = (ROI_SHORT_SIDE_CM × focal_px) / roi_short_px
"""

import cv2
import numpy as np
import math
import time
import argparse

# ═══════════════════════════════════════════════════════════════
# 标定参数
# ═══════════════════════════════════════════════════════════════

ROI_SHORT_SIDE_CM = 13.0   # ROI 内框短边真实长度（厘米）
DEFAULT_FOCAL_PX = 1600    # 默认焦距（像素），适用于典型 60-70° FOV 摄像头


# ═══════════════════════════════════════════════════════════════
# ROI 检测（移植自 real_olarec1.0）
# ═══════════════════════════════════════════════════════════════

def find_inner_roi(gray, margin=4, debug=False):
    """找最大矩形框，外框内缩 margin 作为 ROI。
    优先精确4顶点矩形；找不到则用最大轮廓的 bounding rect。
    debug=True 时额外返回 binary 调试图。
    """
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))

    contours, hierarchy = cv2.findContours(binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    if not contours or hierarchy is None:
        if debug:
            return None, binary
        raise ValueError("no contours")

    img_area = gray.shape[0] * gray.shape[1]

    # 策略1：找 approxPolyDP == 4 顶点的矩形轮廓
    rect_candidates = []
    for i, cnt in enumerate(contours):
        area = cv2.contourArea(cnt)
        if area < 100 or area > img_area * 0.95:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if len(approx) == 4:
            rect_candidates.append((area, i, cnt))

    # 策略2（回退）：找不到4顶点矩形 → 用最大轮廓的 bounding rect
    if not rect_candidates:
        best_area, best_idx = 0, -1
        for i, cnt in enumerate(contours):
            area = cv2.contourArea(cnt)
            if area < 500:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            if w >= gray.shape[1] * 0.98 and h >= gray.shape[0] * 0.98:
                continue
            if area > best_area:
                best_area = area
                best_idx = i
        if best_idx < 0:
            if debug:
                return None, binary
            raise ValueError("no suitable contour")
        ox, oy, ow, oh = cv2.boundingRect(contours[best_idx])
    else:
        largest_idx = max(rect_candidates, key=lambda x: x[0])[1]
        ox, oy, ow, oh = cv2.boundingRect(contours[largest_idx])

    # ROI = 外框内缩 margin
    ix, iy = ox + margin, oy + margin
    iw, ih = max(ow - 2 * margin, 1), max(oh - 2 * margin, 1)

    mask = np.zeros(gray.shape, dtype=np.uint8)
    mask[iy:iy + ih, ix:ix + iw] = 255
    return (mask, (ix, iy, iw, ih), (ox, oy, ow, oh), binary) if debug else \
           (mask, (ix, iy, iw, ih), (ox, oy, ow, oh))


def detect_shapes(gray):
    h, w = gray.shape[:2]
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    edge = cv2.Canny(blur, 50, 150)
    contours, _ = cv2.findContours(edge, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    raw_data = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 500:
            continue

        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        n_vertices = len(approx)
        if n_vertices < 3:
            continue

        if n_vertices > 6:
            circularity = 4 * math.pi * area / (peri * peri)
            if circularity > 0.7:
                (cx_f, cy_f), r = cv2.minEnclosingCircle(cnt)
                circ_area = math.pi * r * r
                if area / circ_area > 0.8:
                    cx, cy = int(cx_f), int(cy_f)
                    dup = False
                    for _, _, (ex, ey), _ in raw_data:
                        if np.hypot(cx - ex, cy - ey) < 15:
                            dup = True
                            break
                    if not dup:
                        raw_data.append((r, area, (cx, cy), 'circle'))
            continue

        corner_float32 = approx.astype(np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.001)
        refined_corners = cv2.cornerSubPix(gray, corner_float32, (8, 8), (-1, -1), criteria)
        pts_float = refined_corners.reshape(n_vertices, 2)

        M = cv2.moments(pts_float)
        if M["m00"] != 0:
            cx = M["m10"] / M["m00"]
            cy = M["m01"] / M["m00"]
            dup = False
            for _, _, (ex, ey), _ in raw_data:
                if np.hypot(cx - ex, cy - ey) < 15:
                    dup = True
                    break
            if dup:
                continue
            raw_data.append((pts_float, M["m00"], (cx, cy), 'poly'))

    raw_data.sort(key=lambda x: x[1], reverse=False)
    return raw_data


# ═══════════════════════════════════════════════════════════════
# 时序稳定（帧间匹配 + EMA 平滑 + 短暂保持）
# ═══════════════════════════════════════════════════════════════

SMOOTH_ALPHA = 0.4
MAX_MISS = 3
MIN_APPEAR = 2


def order_vertices(pts):
    """绕中心逆时针排序顶点"""
    cx, cy = np.mean(pts, axis=0)
    angles = np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx)
    return pts[np.argsort(angles)]


def stabilize_shapes(current_shapes, cache):
    prev = cache.get('prev', [])

    # ── 帧间匹配 ──
    pairs = []
    matched_cur = set()
    matched_prev = set()

    for ci, (cur_data, cur_area, cur_center, cur_type) in enumerate(current_shapes):
        cx_c, cy_c = cur_center
        for pi, (_, p_data, p_center, pid, _) in enumerate(prev):
            if pi in matched_prev:
                continue
            cx_p, cy_p = p_center
            dist = np.hypot(cx_c - cx_p, cy_c - cy_p)
            if cur_type == 'circle' and prev[pi][0] == 'circle':
                threshold = max(cur_data, p_data) * 0.6
            else:
                threshold = max(np.sqrt(max(cur_area, 1)), np.sqrt(max(prev[pi][3], 1))) * 0.5
            threshold = max(threshold, 30)
            if dist < threshold:
                pairs.append((ci, pi, dist))
        else:
            for pi, (p_type, p_data, p_center, pid, _) in enumerate(prev):
                if pi in matched_prev:
                    continue
                if p_type != cur_type:
                    continue
                cx_p, cy_p = p_center
                dist = np.hypot(cx_c - cx_p, cy_c - cy_p)
                if dist < 50:
                    pairs.append((ci, pi, dist))

    pairs.sort(key=lambda x: x[2])

    result = []
    for ci, pi, _ in pairs:
        if ci in matched_cur or pi in matched_prev:
            continue
        matched_cur.add(ci)
        matched_prev.add(pi)

        cur_data, cur_area, cur_center, cur_type = current_shapes[ci]
        p_type, p_data, p_center, pid, p_age = prev[pi]

        if cur_type == 'poly' and p_type == 'poly':
            cur_ordered = order_vertices(cur_data.copy())
            prev_ordered = order_vertices(p_data.copy())
            if len(cur_ordered) == len(prev_ordered):
                smoothed = SMOOTH_ALPHA * cur_ordered + (1 - SMOOTH_ALPHA) * prev_ordered
            else:
                smoothed = cur_data
        elif cur_type == 'circle' and p_type == 'circle':
            smoothed = SMOOTH_ALPHA * cur_data + (1 - SMOOTH_ALPHA) * p_data
        else:
            smoothed = cur_data

        sm_cx = SMOOTH_ALPHA * cur_center[0] + (1 - SMOOTH_ALPHA) * p_center[0]
        sm_cy = SMOOTH_ALPHA * cur_center[1] + (1 - SMOOTH_ALPHA) * p_center[1]
        sm_center = (sm_cx, sm_cy)
        sm_area = SMOOTH_ALPHA * cur_area + (1 - SMOOTH_ALPHA) * p_data if cur_type == 'circle' else cur_area

        cache.setdefault('miss', {})[pid] = 0
        result.append((cur_type, smoothed, sm_area, sm_center, pid))

    # ── 新形状候选制 ──
    candidates = cache.get('candidates', {})
    for ci, (cur_data, cur_area, cur_center, cur_type) in enumerate(current_shapes):
        if ci in matched_cur:
            continue
        ckey = (int(cur_center[0]), int(cur_center[1]), cur_type)

        matched_cand = None
        for cand_key, (cand_shape, cand_id, cand_age) in candidates.items():
            cx, cy, ct = cand_key
            dist = np.hypot(cur_center[0] - cx, cur_center[1] - cy)
            if ct == cur_type and dist < 40:
                matched_cand = (cand_key, cand_id)
                break

        if matched_cand:
            cand_key, cid = matched_cand
            cache.setdefault('miss', {})[cid] = 0
            result.append((cur_type, cur_data, cur_area, cur_center, cid))
            del candidates[cand_key]
        else:
            new_id = cache.get('next_id', 1)
            cache['next_id'] = new_id + 1
            candidates[(int(cur_center[0]), int(cur_center[1]), cur_type)] = (cur_data, new_id, 1)

    for k in list(candidates.keys()):
        data, cid, age = candidates[k]
        if age >= MIN_APPEAR:
            del candidates[k]
        else:
            candidates[k] = (data, cid, age + 1)
    cache['candidates'] = candidates

    # ── 短暂保持 ──
    for pi, (p_type, p_data, p_center, pid, _) in enumerate(prev):
        if pi not in matched_prev:
            missed = cache.get('miss', {}).get(pid, 0) + 1
            cache.setdefault('miss', {})[pid] = missed
            if missed <= MAX_MISS:
                result.append((p_type, p_data, 0, p_center, pid))

    active_ids = {pid for _, _, _, _, pid in result}
    for pid in list(cache.get('miss', {}).keys()):
        if pid not in active_ids:
            del cache['miss'][pid]

    result.sort(key=lambda x: (int(x[3][1]), int(x[3][0])))

    cache['prev'] = [(t, d, s_center, pid, cache.get('miss', {}).get(pid, 0))
                     for t, d, _, s_center, pid in result]
    return result


# ═══════════════════════════════════════════════════════════════
# 实际尺寸换算
# ═══════════════════════════════════════════════════════════════

def compute_scale(roi_w_px, roi_h_px):
    """根据 ROI 短边像素和已知真实长度计算 cm/像素"""
    short_px = min(roi_w_px, roi_h_px)
    if short_px <= 0:
        return 0.0, 0.0
    scale = ROI_SHORT_SIDE_CM / short_px            # 厘米 / 像素
    scale_area = scale * scale                       # 平方厘米 / 平方像素
    return scale, scale_area


def estimate_distance_cm(roi_short_px, focal_px):
    """针孔模型估算摄像头到 ROI 平面的距离 (cm)"""
    if roi_short_px <= 0 or focal_px <= 0:
        return 0.0
    return (ROI_SHORT_SIDE_CM * focal_px) / roi_short_px


def shape_real_size(shape_type, data, area_px, scale, scale_area):
    """
    计算形状的实际尺寸。
    返回 dict: {width_cm, height_cm, area_cm2, radius_cm, ...}
    """
    result = {'area_cm2': area_px * scale_area}

    if shape_type == 'poly':
        # 外接矩形长宽
        sx1, sy1 = data[:, 0].min(), data[:, 1].min()
        sx2, sy2 = data[:, 0].max(), data[:, 1].max()
        result['width_cm'] = (sx2 - sx1) * scale
        result['height_cm'] = (sy2 - sy1) * scale
        # 边长（多边形周长 / 边数）
        n_verts = len(data)
        side_lengths = []
        for i in range(n_verts):
            p1 = data[i]
            p2 = data[(i + 1) % n_verts]
            side_lengths.append(np.linalg.norm(p2 - p1) * scale)
        result['side_lengths_cm'] = side_lengths
        result['avg_side_cm'] = np.mean(side_lengths) if side_lengths else 0
        result['n_vertices'] = n_verts
    elif shape_type == 'circle':
        result['radius_cm'] = data * scale
        result['diameter_cm'] = 2 * data * scale
        # 用半径算圆面积（比像素面积更准）
        result['area_cm2'] = math.pi * (data * scale) ** 2

    return result


def shape_name(n_vertices):
    """顶点数 → 形状名"""
    names = {3: 'tri', 4: 'quad', 5: 'pentagon', 6: 'hexagon'}
    return names.get(n_vertices, f'{n_vertices}-gon')


def main():
    global ROI_SHORT_SIDE_CM

    parser = argparse.ArgumentParser(description="Task_detect — shape detection + real measurement")
    parser.add_argument("--camera", type=int, default=0, help="camera index")
    parser.add_argument("--width", type=int, default=1920, help="capture width")
    parser.add_argument("--height", type=int, default=1080, help="capture height")
    parser.add_argument("--focal", type=float, default=None,
                        help="focal length in pixels (auto-computed from --dist if not given)")
    parser.add_argument("--dist", type=float, default=None,
                        help="measured camera-to-ROI distance in cm (auto-computes focal)")
    parser.add_argument("--ref-cm", type=float, default=ROI_SHORT_SIDE_CM,
                        help=f"ROI short side real length in cm (default {ROI_SHORT_SIDE_CM})")
    args = parser.parse_args()

    ROI_SHORT_SIDE_CM = args.ref_cm
    user_dist = args.dist
    user_focal = args.focal
    focal_px = user_focal if user_focal else DEFAULT_FOCAL_PX

    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print("Cannot open camera")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cam_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    cam_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fps_counter = []
    GREEN = (0, 255, 0)
    RED = (0, 0, 255)
    YELLOW = (0, 255, 255)
    CYAN = (255, 255, 0)
    WHITE = (255, 255, 255)
    BROWN = (100, 200, 255)
    ROI_DASH = (0, 255, 255)

    # ── 启动时标定焦距（如果提供了 --dist）──
    if user_dist and user_dist > 0:
        print(f"Calibrating focal from --dist {user_dist} cm...")
        for _ in range(10):
            cap.read()
        ret, frame = cap.read()
        if ret:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            try:
                _, roi_rect, _ = find_inner_roi(gray)
                iw, ih = roi_rect[2], roi_rect[3]
                roi_short_px = min(iw, ih)
                focal_px = (roi_short_px * user_dist) / ROI_SHORT_SIDE_CM
                print(f"  ROI short: {roi_short_px} px, dist: {user_dist} cm")
                print(f"  => focal_px = {roi_short_px} * {user_dist} / {ROI_SHORT_SIDE_CM} = {focal_px:.0f} px")
            except ValueError:
                print(f"  No ROI found, using default focal_px = {DEFAULT_FOCAL_PX}")
    elif user_focal:
        print(f"Using --focal {user_focal} px")
    else:
        print(f"Using default focal = {DEFAULT_FOCAL_PX} px  (use --dist N to calibrate)")

    print(f"Task_detect started — press 'q' to quit")
    print(f"  ROI ref: {ROI_SHORT_SIDE_CM} cm, focal: {focal_px:.0f} px")
    print()
    frame_count = 0
    stabilize_cache = {}

    while True:
        t0 = time.time()

        ret, frame = cap.read()
        if not ret:
            print(f"\rCamera read failed (frame {frame_count}), retrying...", end='')
            time.sleep(0.1)
            continue

        frame_count += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # ── ROI 检测 ──
        roi_mask = None
        roi_rect = None
        outer_bbox = None
        gray_for_detect = gray
        crop_offset = (0, 0)
        scale = 0.0
        scale_area = 0.0
        distance_cm = 0.0
        roi_short_px = 0

        try:
            roi_mask, roi_rect, outer_bbox = find_inner_roi(gray)
            ix, iy, iw, ih = roi_rect
            gray_for_detect = gray[iy:iy + ih, ix:ix + iw]
            crop_offset = (ix, iy)

            # ── 计算像素 → 实际尺寸换算比例 ──
            roi_short_px = min(iw, ih)
            scale, scale_area = compute_scale(iw, ih)
            distance_cm = estimate_distance_cm(roi_short_px, focal_px)
        except ValueError:
            pass

        raw_shapes = detect_shapes(gray_for_detect)
        shapes = stabilize_shapes(raw_shapes, stabilize_cache)

        # ── 绘制 ROI 框 ──
        if outer_bbox is not None:
            ox, oy, ow, oh = outer_bbox
            cv2.rectangle(frame, (ox, oy), (ox + ow, oy + oh), BROWN, 2)
        if roi_rect is not None:
            rx, ry, rw, rh = roi_rect
            cv2.rectangle(frame, (rx, ry), (rx + rw, ry + rh), ROI_DASH, 1)

        drawn = 0
        ox, oy = crop_offset
        measurement_lines = []  # 收集测量信息，显示在右侧面板

        for shape_type, data, area_px, center, sid in shapes:
            cx = int(center[0] + ox)
            cy = int(center[1] + oy)
            drawn += 1

            # ── 实际尺寸换算 ──
            if scale > 0:
                real = shape_real_size(shape_type, data, area_px, scale, scale_area)

                if shape_type == 'poly':
                    n_v = real['n_vertices']
                    sname = shape_name(n_v)
                    # 等边检测：边长标准差 / 平均边长
                    sides = real['side_lengths_cm']
                    side_std = np.std(sides) if len(sides) > 1 else 0
                    is_regular = side_std < real['avg_side_cm'] * 0.1 if real['avg_side_cm'] > 0 else False
                    reg_mark = ' (reg)' if is_regular else ''

                    pts_offset = data + np.array([ox, oy], dtype=np.float32)
                    pts_int = np.int32(np.round(pts_offset))
                    cv2.drawContours(frame, [pts_int], 0, GREEN, 2)

                    text = f"#{drawn} {sname}{reg_mark} {real['width_cm']:.1f}x{real['height_cm']:.1f}cm {real['area_cm2']:.1f}cm2"
                    measurement_lines.append(text)

                elif shape_type == 'circle':
                    pts_offset = data + np.array([ox, oy], dtype=np.float32)
                    r_px = int(data)
                    cv2.circle(frame, (cx, cy), r_px, GREEN, 2)
                    cv2.circle(frame, (cx, cy), 3, RED, -1)

                    text = f"#{drawn} O r={real['radius_cm']:.1f}cm d={real['diameter_cm']:.1f}cm A={real['area_cm2']:.1f}cm2"
                    measurement_lines.append(text)
            else:
                # 无标定信息时回退到像素显示
                if shape_type == 'poly':
                    pts_offset = data + np.array([ox, oy], dtype=np.float32)
                    pts_int = np.int32(np.round(pts_offset))
                    cv2.drawContours(frame, [pts_int], 0, GREEN, 2)
                    text = f"#{drawn} area={area_px:.0f}px"
                elif shape_type == 'circle':
                    r_px = int(data)
                    cv2.circle(frame, (cx, cy), r_px, GREEN, 2)
                    cv2.circle(frame, (cx, cy), 3, RED, -1)
                    text = f"#{drawn} r={r_px}px"

            cv2.putText(frame, text, (cx - 60, cy),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, YELLOW, 1)

        # ── 右侧信息面板 ──
        panel_x = cam_w - 320
        panel_y = 10
        line_h = 20

        # 半透明背景
        overlay = frame.copy()
        cv2.rectangle(overlay, (panel_x - 10, 0), (cam_w, cam_h), (0, 0, 0), -1)
        frame = cv2.addWeighted(frame, 0.7, overlay, 0.3, 0)

        info = [
            f"Scale: {scale:.4f} cm/px",
            f"ROI short: {roi_short_px} px = {ROI_SHORT_SIDE_CM} cm",
        ]
        if distance_cm > 0:
            info.append(f"Est.Distance: {distance_cm:.1f} cm")
        else:
            info.append("Distance: N/A (no ROI)")

        info.append(f"Focal: {focal_px:.0f} px")
        info.append("---")
        for line in measurement_lines:
            info.append(line)

        for i, line in enumerate(info):
            y = panel_y + i * line_h
            if y > cam_h - 10:
                break
            cv2.putText(frame, line, (panel_x, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, WHITE, 1)

        # ── FPS ──
        t1 = time.time()
        fps_counter.append(t1 - t0)
        if len(fps_counter) > 30:
            fps_counter.pop(0)
        fps = 1.0 / (sum(fps_counter) / len(fps_counter)) if fps_counter else 0

        roi_status = "ROI" if roi_mask is not None else "FULL"
        cv2.putText(frame, f"FPS:{fps:.1f} [{roi_status}]",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, YELLOW, 2)

        cv2.imshow("Task_detect — Real-time Measurement", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    cv2.waitKey(1)


if __name__ == "__main__":
    main()
