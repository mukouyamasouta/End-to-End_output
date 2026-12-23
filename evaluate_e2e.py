#!/usr/bin/env python3
"""End-to-End（物体検出 → 切り出し → セグメンテーション）の出力を評価する。

評価項目（定義は docs/要件定義書.md）:
  (i)   エッチング領域検出の妥当性: 誤検出の数・未検出の数
  (ii)  セグメンテーション不良により形状評価エラーとなった二値マスクの数
  (iii) 形状評価精度: 深さ・アスペクト比・幅 w1〜w9 の、正解に対する相対誤差平均（%）

入力フォルダは読むだけで、書き込みは --out-dir にだけ行う。
--out-dir が入力フォルダの中を指していたら止まる。

使い方（1試行）:
  python3 evaluate_e2e.py \
      --run B1=<InferenceSeg..._outputs のパス> \
      --gt-csv <Detection/Original/test.csv のパス> \
      --label-dir <Image_Dataset/Original/Labels のパス> \
      --out-dir ./eval_results

3試行（論文と同じく平均と標本標準偏差を出す）:
  --run B1=<パス1> --run B2=<パス2> --run B3=<パス3>
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import re
import statistics
import sys
from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image

N_WIDTH = 9  # w1〜w9


# ---------------------------------------------------------------- 読み込み
def read_binary(path: str, threshold: int) -> np.ndarray:
    """画像を読み、threshold より大きい画素を 1（基板）、それ以外を 0（背景）にする。"""
    with open(path, "rb") as f:  # 読むだけ
        img = Image.open(f)
        img.load()
    a = np.array(img.convert("L"))
    return (a > threshold).astype(np.uint8)


def load_gt_csv(path: str) -> list[dict]:
    """正解 CSV（id, imgpath, labels, boxes, segpath）を読む。"""
    rows = []
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            rows.append({
                "id": str(r["id"]).strip(),
                "boxes": json.loads(r["boxes"]),
                "segpath": r.get("segpath", ""),
            })
    return rows


def find_det_json(outputs_dir: str) -> str:
    c = sorted(glob.glob(os.path.join(outputs_dir, "Detection_outputs", "test_predictions_epoch*.json")))
    if len(c) != 1:
        sys.exit(f"検出結果の JSON が1つに決まらない: {c}")
    return c[0]


def find_crop_dir(outputs_dir: str) -> str:
    c = sorted(glob.glob(os.path.join(outputs_dir, "Detection_outputs", "cropped_epoch*")))
    if len(c) != 1:
        sys.exit(f"cropped_epoch* が1つに決まらない: {c}")
    return c[0]


# ---------------------------------------------------------------- 寸法の定義
def zero_run_101(row: np.ndarray) -> tuple[int, int] | None:
    """行が 1…1 0…0 1…1（基板—背景—基板）の3区間だけなら、0 区間の [開始, 終了) を返す。"""
    d = np.flatnonzero(np.diff(row.astype(np.int8)))  # 値が変わる位置
    if len(d) != 2 or row[0] != 1 or row[-1] != 1:
        return None
    return int(d[0]) + 1, int(d[1]) + 1


def measure(mask: np.ndarray) -> dict | None:
    """深さ・幅 w1〜w9・アスペクト比を px で返す。測れなければ None。

    y_top    : 上から走査して初めて 1-0-1 になる行
    y_bottom : y_top 以降で初めて全画素が 1 になる行
    深さ d   : y_bottom - y_top
    幅 wk    : y_top〜y_bottom を 10 等分した 11 点のうち両端を除く 9 点
               y = y_top + k*d/10（k=1..9、四捨五入）での 0 区間の長さ
    アスペクト比 = d / w1
    """
    h = mask.shape[0]
    y_top = next((y for y in range(h) if zero_run_101(mask[y]) is not None), None)
    if y_top is None:
        return None
    y_bot = next((y for y in range(y_top, h) if mask[y].all()), None)
    if y_bot is None:
        return None
    d = y_bot - y_top
    widths = []
    for k in range(1, N_WIDTH + 1):
        y = int(math.floor(y_top + k * d / 10 + 0.5))
        r = zero_run_101(mask[y])
        widths.append(None if r is None else r[1] - r[0])
    ar = d / widths[0] if widths[0] else None
    return {"y_top": y_top, "y_bottom": y_bot, "depth": d, "widths": widths, "aspect": ar}


# ---------------------------------------------------------------- (ii) 形状評価エラー
def shape_errors(mask: np.ndarray, connectivity: int) -> list[str]:
    """論文の条件 (a)(b) を満たさない理由を返す（空なら形状評価可能）。"""
    e = []
    if mask[0].any():
        e.append("a:最上端行に基板")
    if not mask[-1].all():
        e.append("a:最下端行に背景")
    n0 = cv2.connectedComponents((1 - mask).astype(np.uint8), connectivity=connectivity)[0] - 1
    n1 = cv2.connectedComponents(mask, connectivity=connectivity)[0] - 1
    if n0 != 1:
        e.append(f"b:背景の連結成分{n0}")
    if n1 != 1:
        e.append(f"b:基板の連結成分{n1}")
    return e


# ---------------------------------------------------------------- (i) 検出の妥当性
def etching_points(label: np.ndarray, box: list[int]) -> list[tuple[float, float]] | None:
    """正解ラベルから、正解枠の中のトレンチの代表点 11 個を画像座標で返す。

    代表点 = 開口部 y_top、幅を測る 9 点（w1〜w9 の行）、底部 y_bottom-1 の各行での
    0 区間（背景）の中心。寸法測定に使う位置そのものなので、これがすべて予測枠に
    入っていれば「エッチング領域を過不足なく検出した」とみなす。
    """
    x0, y0, x1, y1 = [int(v) for v in box]
    sub = label[y0:y1, x0:x1]
    m = measure(sub)
    if m is None:
        return None
    d = m["depth"]
    ys = [m["y_top"]] + [int(math.floor(m["y_top"] + k * d / 10 + 0.5)) for k in range(1, N_WIDTH + 1)]
    ys.append(m["y_bottom"] - 1)
    pts = []
    for y in ys:
        r = zero_run_101(sub[y])
        if r is None:  # 1-0-1 でない行は、直前の点の x を使う
            if not pts:
                return None
            pts.append((pts[-1][0], float(y0 + y)))
        else:
            pts.append((x0 + (r[0] + r[1] - 1) / 2.0, float(y0 + y)))
    return pts


def coverage(pred: list[float], pts: list[tuple[float, float]]) -> float:
    """代表点のうち、予測枠 [xmin, ymin, xmax, ymax] の中にある点の割合。"""
    inside = sum(pred[0] <= x <= pred[2] and pred[1] <= y <= pred[3] for x, y in pts)
    return inside / len(pts)


def match_boxes(preds: list[list[float]], rects: list, min_cov: float):
    """代表点を含む割合の大きい組から 1 対 1 で対応づける。戻り値: {予測番号: 正解番号}"""
    pairs = sorted(((coverage(p, r), i, j) for i, p in enumerate(preds)
                    for j, r in enumerate(rects) if r is not None), reverse=True)
    used_p, used_g, m = set(), set(), {}
    for c, i, j in pairs:
        if c < min_cov - 1e-9 or i in used_p or j in used_g:
            continue
        m[i] = j; used_p.add(i); used_g.add(j)
    return m


# ---------------------------------------------------------------- 1試行の評価
@dataclass
class TrialResult:
    name: str
    n_gt: int = 0
    n_pred: int = 0
    false_det: int = 0
    missed: int = 0
    shape_err: int = 0
    gt_shape_err: int = 0
    n_eval: int = 0
    rel_depth: list = field(default_factory=list)
    rel_aspect: list = field(default_factory=list)
    rel_w: list = field(default_factory=lambda: [[] for _ in range(N_WIDTH)])
    det_rows: list = field(default_factory=list)
    mask_rows: list = field(default_factory=list)


def rel(p, g):
    if p is None or g is None or g == 0:
        return None
    return abs(p - g) / g * 100.0


def evaluate_trial(name, outputs_dir, gt_rows, label_dir, a) -> TrialResult:
    det = json.load(open(find_det_json(outputs_dir), encoding="utf-8"))
    preds_all = next(v for v in det.values() if isinstance(v, list))
    crop_dir = find_crop_dir(outputs_dir)
    meas_dir = os.path.join(outputs_dir, "Measurement_and_Assessment_outputs")
    if len(preds_all) != len(gt_rows):
        sys.exit(f"[{name}] 検出結果 {len(preds_all)} 枚と正解 CSV {len(gt_rows)} 行の数が合わない")

    R = TrialResult(name)
    crop_idx = 0  # 切り出しの通し番号（E2E コードは画像順・x 昇順に保存）
    for k, (pr, gt) in enumerate(zip(preds_all, gt_rows)):
        boxes = pr["boxes"]
        label = read_binary(os.path.join(label_dir, os.path.basename(gt["segpath"])), a.threshold)
        rects = [etching_points(label, b) for b in gt["boxes"]]
        m = match_boxes(boxes, rects, a.min_coverage)
        R.n_gt += len(gt["boxes"]); R.n_pred += len(boxes)
        R.false_det += len(boxes) - len(m)
        R.missed += len(gt["boxes"]) - len(m)
        for i, b in enumerate(boxes):
            j = m.get(i)
            R.det_rows.append({
                "trial": name, "image_id": gt["id"], "crop": crop_idx + i,
                "pred_box": [round(v, 1) for v in b],
                "matched_gt": "" if j is None else j,
                "coverage": "" if j is None else round(coverage(b, rects[j]), 4),
                "result": "妥当" if j is not None else "誤検出",
            })
        for j in set(range(len(gt["boxes"]))) - set(m.values()):
            R.det_rows.append({"trial": name, "image_id": gt["id"], "crop": "",
                               "pred_box": "", "matched_gt": j, "coverage": "", "result": "未検出"})

        # (ii)(iii) は検出が妥当だったマスクだけ
        for i in range(len(boxes)):
            n = crop_idx + i
            if i not in m:
                continue
            region = f"{gt['id']}_{m[i]}"
            p = read_binary(os.path.join(meas_dir, f"image{n}", f"pred_{n}.tif"), a.threshold)
            g = read_binary(os.path.join(crop_dir, f"image{n}", f"pred_{n}_seg.tif"), a.threshold)
            if p.shape != g.shape:
                sys.exit(f"[{name}] image{n}: 予測 {p.shape} と正解 {g.shape} の大きさが違う")
            ep, eg = shape_errors(p, a.connectivity), shape_errors(g, a.connectivity)
            row = {"trial": name, "region": region, "crop": n,
                   "pred_error": ";".join(ep), "gt_error": ";".join(eg)}
            if ep:
                R.shape_err += 1
            if eg:
                R.gt_shape_err += 1
            if not ep and not eg:
                mp, mg = measure(p), measure(g)
                if mp is None or mg is None:
                    row["pred_error"] = "測定不可"
                else:
                    R.n_eval += 1
                    rd, ra = rel(mp["depth"], mg["depth"]), rel(mp["aspect"], mg["aspect"])
                    rw = [rel(x, y) for x, y in zip(mp["widths"], mg["widths"])]
                    if rd is not None: R.rel_depth.append(rd)
                    if ra is not None: R.rel_aspect.append(ra)
                    for q in range(N_WIDTH):
                        if rw[q] is not None: R.rel_w[q].append(rw[q])
                    row.update({"depth_pred": mp["depth"], "depth_gt": mg["depth"], "rel_depth": rd,
                                "aspect_pred": mp["aspect"], "aspect_gt": mg["aspect"], "rel_aspect": ra})
                    for q in range(N_WIDTH):
                        row[f"w{q+1}_pred"] = mp["widths"][q]
                        row[f"w{q+1}_gt"] = mg["widths"][q]
                        row[f"rel_w{q+1}"] = rw[q]
            R.mask_rows.append(row)
        crop_idx += len(boxes)
    return R


# ---------------------------------------------------------------- 表
def mean(v):
    return statistics.mean(v) if v else None


def fmt(x, nd=1):
    return "—" if x is None else f"{x:.{nd}f}"


def agg(vals):
    """試行ごとの値 → (平均, 標本標準偏差)。1試行なら SD は None。"""
    v = [x for x in vals if x is not None]
    if not v:
        return None, None
    return statistics.mean(v), (statistics.stdev(v) if len(v) >= 2 else None)


def build_table(results: list[TrialResult]) -> list[list[str]]:
    names = [r.name for r in results]
    items = [
        ("(i) 誤検出の数", [r.false_det for r in results], 0, True),
        ("(i) 未検出の数", [r.missed for r in results], 0, True),
        ("(ii) 形状評価エラーとなった二値マスクの数", [r.shape_err for r in results], 0, True),
        ("(iii) 深さの相対誤差平均 (%)", [mean(r.rel_depth) for r in results], 1, False),
        ("(iii) アスペクト比の相対誤差平均 (%)", [mean(r.rel_aspect) for r in results], 1, False),
    ] + [(f"(iii) 幅 w{q+1} の相対誤差平均 (%)", [mean(r.rel_w[q]) for r in results], 1, False)
         for q in range(N_WIDTH)]
    head = ["評価項目"] + names + ["平均", "標本標準偏差"]
    rows = [head]
    for label, vals, nd, is_count in items:
        m, s = agg(vals)
        per = [fmt(v, nd) if not is_count else str(v) for v in vals]
        rows.append([label] + per + [fmt(m, 1), fmt(s, 1)])
    rows.append(["(参考) 正解枠の数 / 予測枠の数"] + [f"{r.n_gt} / {r.n_pred}" for r in results] + ["", ""])
    rows.append(["(参考) (iii) の対象マスク数"] + [str(r.n_eval) for r in results] + ["", ""])
    rows.append(["(参考) 正解マスク側の形状評価エラー"] + [str(r.gt_shape_err) for r in results] + ["", ""])
    return rows


def to_markdown(rows):
    out = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * len(rows[0])]
    out += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(out)


def write_csv(path, rows, header=None):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        if header is None:
            csv.writer(f).writerows(rows)
        else:
            w = csv.DictWriter(f, fieldnames=header, extrasaction="ignore")
            w.writeheader(); w.writerows(rows)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True, metavar="名前=パス",
                    help="試行名と E2E の出力フォルダ（InferenceSeg..._outputs）。複数指定可")
    ap.add_argument("--gt-csv", required=True, help="物体検出の正解 CSV（test.csv）")
    ap.add_argument("--label-dir", required=True, help="元画像サイズの正解ラベル（Label_*.tif）のフォルダ")
    ap.add_argument("--out-dir", default="./eval_results", help="結果の書き出し先（入力フォルダの外）")
    ap.add_argument("--threshold", type=int, default=127, help="2値化のしきい値（> で基板=1）")
    ap.add_argument("--connectivity", type=int, choices=(4, 8), default=8, help="連結成分の近傍")
    ap.add_argument("--min-coverage", type=float, default=1.0,
                    help="検出が妥当とみなす、トレンチの代表点11個のうち予測枠に入る割合の下限")
    a = ap.parse_args()

    runs = []
    for s in a.run:
        if "=" not in s:
            sys.exit(f"--run は 名前=パス の形で指定する: {s}")
        n, p = s.split("=", 1)
        runs.append((n, os.path.abspath(p)))

    out = os.path.abspath(a.out_dir)
    for _, p in runs + [("", os.path.abspath(a.label_dir)), ("", os.path.dirname(os.path.abspath(a.gt_csv)))]:
        if out == p or out.startswith(p + os.sep):
            sys.exit(f"--out-dir が入力フォルダの中を指している（書き込み禁止）: {out}")
    os.makedirs(out, exist_ok=True)

    gt_rows = load_gt_csv(a.gt_csv)
    results = [evaluate_trial(n, p, gt_rows, a.label_dir, a) for n, p in runs]

    table = build_table(results)
    md = to_markdown(table)
    print(md)
    write_csv(os.path.join(out, "summary_table.csv"), table)
    with open(os.path.join(out, "summary_table.md"), "w", encoding="utf-8") as f:
        f.write(md + "\n\n設定: " + json.dumps({k: getattr(a, k) for k in
                ("threshold", "connectivity", "min_coverage")}, ensure_ascii=False) + "\n")
    det_rows = [r for R in results for r in R.det_rows]
    write_csv(os.path.join(out, "detection_per_box.csv"), det_rows,
              ["trial", "image_id", "crop", "pred_box", "matched_gt", "coverage", "result"])
    mask_rows = [r for R in results for r in R.mask_rows]
    head = ["trial", "region", "crop", "pred_error", "gt_error", "depth_pred", "depth_gt", "rel_depth",
            "aspect_pred", "aspect_gt", "rel_aspect"]
    head += [f"{k}{q}" for q in range(1, N_WIDTH + 1) for k in ("w", "rel_w")]
    for r in mask_rows:
        for q in range(1, N_WIDTH + 1):
            if f"w{q}_pred" in r:
                r[f"w{q}"] = f"{r[f'w{q}_pred']}/{r[f'w{q}_gt']}"
    write_csv(os.path.join(out, "mask_per_region.csv"), mask_rows, head)
    print(f"\n書き出し先: {out}")


if __name__ == "__main__":
    main()
