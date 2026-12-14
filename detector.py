import os
import statistics
import cv2
import numpy as np
import onnxruntime as ort

ROI_X1, ROI_Y1, ROI_X2, ROI_Y2 = 0.04, 0.08, 0.96, 0.96


def get_skin_mask(bgr_img):
    ycrcb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2YCrCb)
    return cv2.inRange(ycrcb, (0, 138, 77), (255, 173, 125))


def count_cluster_peaks(crop_bgr, box_area=0.0, median_single_area=1.0):
    if crop_bgr.size == 0 or crop_bgr.shape[0] < 10 or crop_bgr.shape[1] < 10:
        return 1
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    if float(np.std(gray)) < 10.0:
        return 1
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    border = np.concatenate([blur[0, :], blur[-1, :], blur[:, 0], blur[:, -1]])
    bg_val = float(np.median(border))
    diff = np.abs(blur.astype(np.float32) - bg_val)
    fg = (diff > 22.0).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k, iterations=1)
    if np.count_nonzero(fg) < 16:
        return 1

    dist = cv2.distanceTransform(fg, cv2.DIST_L2, 5)
    dist_s = cv2.GaussianBlur(dist, (3, 3), 0)
    max_d = float(dist_s.max())
    if max_d < 1.8:
        return 1

    local_max = cv2.dilate(dist_s, np.ones((7, 7), np.uint8))
    peaks = ((dist_s == local_max) & (dist_s >= max(1.8, 0.40 * max_d))).astype(np.uint8)
    num_labels, _ = cv2.connectedComponents(peaks)
    raw_peaks = max(1, num_labels - 1)
    if median_single_area > 0 and box_area > 0:
        max_plausible = max(2, int(round(box_area / median_single_area)) + 1)
        return min(raw_peaks, max_plausible)
    return raw_peaks


def _dedup_boxes(items):
    if len(items) <= 1:
        return items
    items = sorted(items, key=lambda x: x[4], reverse=True)
    kept = []
    for cand in items:
        cx1, cy1, cx2, cy2, cconf, carea = cand
        ccx, ccy = (cx1 + cx2) * 0.5, (cy1 + cy2) * 0.5
        dup = False
        for kx1, ky1, kx2, ky2, _, karea in kept:
            ix1, iy1 = max(cx1, kx1), max(cy1, ky1)
            ix2, iy2 = min(cx2, kx2), min(cy2, ky2)
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            min_a = max(1, min(carea, karea))
            if inter / min_a > 0.30:
                dup = True
                break
            kcx, kcy = (kx1 + kx2) * 0.5, (ky1 + ky2) * 0.5
            dist = ((ccx - kcx) ** 2 + (ccy - kcy) ** 2) ** 0.5
            if dist < 0.35 * max(kx2 - kx1, ky2 - ky1):
                dup = True
                break
        if not dup:
            kept.append(cand)
    return kept


class ScrewTracker:
    def __init__(self, confirm_hits=3, max_missed=12):
        self.confirm_hits = confirm_hits
        self.max_missed = max_missed
        self.tracks = []
        self.next_id = 1
        self.confirmed_total = 0

    def reset(self):
        self.tracks.clear()
        self.next_id = 1
        self.confirmed_total = 0

    def update(self, detections):
        for tr in self.tracks:
            tr["matched"] = False

        pairs = []
        for d_idx, det in enumerate(detections):
            bx1, by1, bx2, by2, conf, sub_cnt = det[:6]
            dcx, dcy = (bx1 + bx2) * 0.5, (by1 + by2) * 0.5
            max_dist = max(48.0, 1.5 * max(bx2 - bx1, by2 - by1))
            for t_idx, tr in enumerate(self.tracks):
                dist = ((dcx - tr["cx"]) ** 2 + (dcy - tr["cy"]) ** 2) ** 0.5
                if dist <= max_dist:
                    pairs.append((dist, d_idx, t_idx))
        pairs.sort(key=lambda x: x[0])

        used_d, used_t = set(), set()
        for _, d_idx, t_idx in pairs:
            if d_idx in used_d or t_idx in used_t:
                continue
            used_d.add(d_idx)
            used_t.add(t_idx)
            det = detections[d_idx]
            bx1, by1, bx2, by2, conf, sub_cnt = det[:6]
            poly = det[6] if len(det) > 6 else None
            tr = self.tracks[t_idx]
            tr["cx"] = (bx1 + bx2) * 0.5
            tr["cy"] = (by1 + by2) * 0.5
            tr["box"] = (bx1, by1, bx2, by2)
            tr["poly"] = poly
            tr["conf"] = conf
            tr["hits"] += 1
            tr["missed"] = 0
            tr["matched"] = True
            if not tr["confirmed"]:
                tr["sub_cnt"] = sub_cnt
                if tr["hits"] >= self.confirm_hits or (tr["hits"] >= 2 and conf >= 0.48):
                    tr["confirmed"] = True
                    tr["id"] = self.next_id
                    self.next_id += 1

        for t_idx, tr in enumerate(self.tracks):
            if t_idx not in used_t:
                tr["missed"] += 1

        matched_centers = [(tr["cx"], tr["cy"]) for idx, tr in enumerate(self.tracks) if idx in used_t]
        kept_tracks = []
        for idx, tr in enumerate(self.tracks):
            if tr["missed"] > self.max_missed:
                continue
            if idx not in used_t and tr["missed"] >= 2:
                if any(((tr["cx"] - mx) ** 2 + (tr["cy"] - my) ** 2) ** 0.5 < 95.0 for mx, my in matched_centers):
                    continue
            kept_tracks.append(tr)
        self.tracks = kept_tracks
        self.confirmed_total = sum(tr["sub_cnt"] for tr in self.tracks if tr["confirmed"])

        for d_idx, det in enumerate(detections):
            if d_idx in used_d:
                continue
            bx1, by1, bx2, by2, conf, sub_cnt = det[:6]
            poly = det[6] if len(det) > 6 else None
            self.tracks.append({
                "id": None,
                "cx": (bx1 + bx2) * 0.5,
                "cy": (by1 + by2) * 0.5,
                "box": (bx1, by1, bx2, by2),
                "poly": poly,
                "conf": conf,
                "sub_cnt": sub_cnt,
                "hits": 1,
                "missed": 0,
                "confirmed": False,
                "matched": True,
            })

        out = []
        for tr in self.tracks:
            if tr["matched"]:
                bx1, by1, bx2, by2 = tr["box"]
                out.append((bx1, by1, bx2, by2, tr["conf"], tr["sub_cnt"], tr["id"], tr["confirmed"], tr.get("poly")))
        return out


class ScrewONNXDetector:
    def __init__(self, model_path="best_v5.onnx", imgsz=640):
        self.imgsz = imgsz
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        # Warmup
        self.session.run(None, {self.input_name: np.zeros((1, 3, imgsz, imgsz), dtype=np.float32)})

    def _predict_boxes(self, roi, conf_thresh=0.25, iou_thresh=0.35):
        h, w = roi.shape[:2]
        r = min(self.imgsz / h, self.imgsz / w)
        nw, nh = int(round(w * r)), int(round(h * r))
        resized = cv2.resize(roi, (nw, nh), interpolation=cv2.INTER_LINEAR)

        dw = (self.imgsz - nw) / 2.0
        dh = (self.imgsz - nh) / 2.0
        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))

        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        blob = np.transpose(rgb, (2, 0, 1)).astype(np.float32) / 255.0
        blob = np.expand_dims(blob, axis=0)

        outputs = self.session.run(None, {self.input_name: blob})
        preds = outputs[0][0].T  # (8400, 5 or 37)
        protos = outputs[1][0] if len(outputs) > 1 else None  # (32, 160, 160)

        scores = preds[:, 4]
        mask = scores >= conf_thresh
        preds = preds[mask]
        scores = scores[mask]
        if len(preds) == 0:
            return []

        cx, cy, bw, bh = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
        x1 = cx - bw * 0.5
        y1 = cy - bh * 0.5
        nms_boxes = np.stack([x1, y1, bw, bh], axis=1).tolist()
        indices = cv2.dnn.NMSBoxes(nms_boxes, scores.tolist(), conf_thresh, iou_thresh)
        if len(indices) == 0:
            return []

        out = []
        for idx in np.array(indices).flatten():
            px1_640, py1_640 = x1[idx], y1[idx]
            px2_640, py2_640 = x1[idx] + bw[idx], y1[idx] + bh[idx]
            bx1 = (px1_640 - dw) / r
            by1 = (py1_640 - dh) / r
            bx2 = (px2_640 - dw) / r
            by2 = (py2_640 - dh) / r

            mask_bin = None
            poly = None
            if protos is not None and preds.shape[1] > 5:
                coeffs = preds[idx, 5:]
                raw_m = np.tensordot(coeffs, protos, axes=([0], [0]))
                prob_m = 1.0 / (1.0 + np.exp(-np.clip(raw_m, -15.0, 15.0)))
                mh, mw = prob_m.shape
                sx = mw / self.imgsz
                sy = mh / self.imgsz
                mx1 = max(0, int(np.floor(px1_640 * sx)))
                my1 = max(0, int(np.floor(py1_640 * sy)))
                mx2 = min(mw, int(np.ceil(px2_640 * sx)))
                my2 = min(mh, int(np.ceil(py2_640 * sy)))
                if mx2 > mx1 and my2 > my1:
                    crop_m = prob_m[my1:my2, mx1:mx2]
                    rx1, ry1 = max(0, int(bx1)), max(0, int(by1))
                    rx2, ry2 = min(w, int(bx2)), min(h, int(by2))
                    if rx2 > rx1 and ry2 > ry1:
                        up_m = cv2.resize(crop_m, (rx2 - rx1, ry2 - ry1), interpolation=cv2.INTER_LINEAR)
                        mask_bin = (up_m > 0.50).astype(np.uint8) * 255
                        pts = np.column_stack(np.where(mask_bin > 0))[:, ::-1]
                        if len(pts) >= 12:
                            rect = cv2.minAreaRect(pts.astype(np.float32))
                            box_pts = cv2.boxPoints(rect)
                            poly = [[int(rx1 + p[0]), int(ry1 + p[1])] for p in box_pts]

            out.append((bx1, by1, bx2, by2, float(scores[idx]), mask_bin, poly))
        return out

    def process_roi(self, roi, conf_thresh=0.25):
        skin_mask = get_skin_mask(roi)
        hand_present = bool((np.count_nonzero(skin_mask) / skin_mask.size) > 0.015)

        raw = self._predict_boxes(roi, conf_thresh=conf_thresh, iou_thresh=0.35)
        valid = []
        rh, rw = roi.shape[:2]
        roi_area = float(rh * rw)
        for bx1, by1, bx2, by2, conf, mask_bin, poly in raw:
            x1, y1 = max(0, int(bx1)), max(0, int(by1))
            x2, y2 = min(rw, int(bx2)), min(rh, int(by2))
            bw, bh = x2 - x1, y2 - y1
            if bw < 8 or bh < 8:
                continue
            box_area = bw * bh
            if box_area > roi_area * 0.10:
                continue
            box_skin = skin_mask[y1:y2, x1:x2]
            if box_skin.size > 0 and (np.count_nonzero(box_skin) / box_skin.size) > 0.20:
                continue
            crop_gray = cv2.cvtColor(roi[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
            if crop_gray.size > 0 and float(np.std(crop_gray)) < 14.0:
                continue
            seg_area = int(np.count_nonzero(mask_bin)) if mask_bin is not None else box_area
            valid.append((x1, y1, x2, y2, conf, max(seg_area, 1), mask_bin, poly))

        dedup_in = [(x1, y1, x2, y2, conf, area) for (x1, y1, x2, y2, conf, area, _, _) in valid]
        kept_coords = set((k[0], k[1], k[2], k[3]) for k in _dedup_boxes(dedup_in))
        valid = [v for v in valid if (v[0], v[1], v[2], v[3]) in kept_coords]
        if not valid:
            return 0, hand_present, []

        areas = [item[5] for item in valid]
        median_single_area = float(np.percentile(areas, 40)) if len(areas) >= 3 else float(statistics.median(areas))
        median_single_area = max(median_single_area, 80.0)

        total_count = 0
        drawn_items = []
        for x1, y1, x2, y2, conf, area, mask_bin, poly in valid:
            if area > 1.95 * median_single_area:
                if mask_bin is not None and np.count_nonzero(mask_bin) > 20:
                    dist = cv2.distanceTransform(mask_bin, cv2.DIST_L2, 5)
                    dist_s = cv2.GaussianBlur(dist, (3, 3), 0)
                    max_d = float(dist_s.max())
                    if max_d >= 1.8:
                        local_max = cv2.dilate(dist_s, np.ones((7, 7), np.uint8))
                        peaks = ((dist_s == local_max) & (dist_s >= max(1.8, 0.40 * max_d))).astype(np.uint8)
                        n_lbl, _ = cv2.connectedComponents(peaks)
                        max_p = max(2, int(round(area / median_single_area)) + 1)
                        sub_cnt = min(max(1, n_lbl - 1), max_p)
                    else:
                        sub_cnt = 1
                else:
                    sub_cnt = count_cluster_peaks(roi[y1:y2, x1:x2], area, median_single_area)
            else:
                sub_cnt = 1
            total_count += sub_cnt
            drawn_items.append((x1, y1, x2, y2, conf, sub_cnt, poly))

        return total_count, hand_present, drawn_items
