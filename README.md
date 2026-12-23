# End-to-End_output

物体検出（Faster R-CNN）→ 切り出し → セグメンテーション（U-Net）の End-to-End パイプラインの出力を評価し、表にするプログラム。

評価項目（定義と測り方は [docs/要件定義書.md](docs/要件定義書.md)）:

1. **(i) エッチング領域検出の妥当性**：誤検出の数、未検出の数
2. **(ii) セグメンテーション不良により形状評価エラーとなった二値マスクの数**
3. **(iii) 形状評価精度**：深さ、アスペクト比、幅 w1〜w9 の、正解に対する相対誤差平均（%）

入力フォルダは読むだけで、書き込みは `--out-dir` にだけ行う。

## 必要なもの

```bash
pip install -r requirements.txt
```

## 使い方

1試行：

```bash
python3 evaluate_e2e.py \
  --run B1="<End-to-End の出力フォルダ（InferenceSeg..._outputs）>" \
  --gt-csv "<Dataset>/…/Detection/Original/test.csv" \
  --label-dir "<Dataset>/…/Original/Labels" \
  --out-dir ./eval_results
```

3試行（平均と標本標準偏差を出す）：

```bash
python3 evaluate_e2e.py \
  --run B1="<出力フォルダ1>" --run B2="<出力フォルダ2>" --run B3="<出力フォルダ3>" \
  --gt-csv "…/test.csv" --label-dir "…/Labels" --out-dir ./eval_results
```

## 設定（論文に記載が無く、引数で変えられるもの）

| 引数 | 既定 | 意味 |
|---|---|---|
| `--threshold` | 127 | 2値化のしきい値（これより大きい画素を基板 = 1） |
| `--connectivity` | 8 | 形状評価エラー (b) の連結成分の近傍（4 または 8） |
| `--min-coverage` | 1.0 | 検出が妥当とみなす、トレンチの代表点11個のうち予測枠に入る割合 |

## 出力

| ファイル | 中身 |
|---|---|
| `summary_table.md` / `.csv` | 評価項目の表（試行ごと・平均・標本標準偏差） |
| `detection_per_box.csv` | 予測枠ごとの判定（妥当 / 誤検出）と未検出の一覧 |
| `mask_per_region.csv` | 領域ごとの形状評価エラーの理由と寸法・相対誤差 |

`eval_results/` は `.gitignore` で除外している（評価結果やデータはリポジトリに入れない）。
