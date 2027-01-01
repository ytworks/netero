# 単一軌道の A–D 比較

現行の実行コード、ログ、実系と許諾済み重みが揃うまでは代表系を使う。
このリポジトリで再現できる A は OpenMM-ML の ASE モデル、FAIR-Chem の
`single_point` と LangevinMiddle の組み合わせ。実際の運用と異なる場合は対照測定として扱う。
モデルごと、構造ごと、精度ごとに出力先を分ける。

## CPU で入力を固定する

[公式 CPU 比較環境](model.md) で構造ごとのモデルを作る。
`build/dimer/` にはチェックポイントを含むので公開しない。

```sh
python -m tools.dependencies reference
for spec in "uma-s-1p2p1 s" "uma-m-1p1 m"; do
  set -- $spec
  bash tests/uma/dimer.sh "$1" "build/dimer/$2"
  python -m benchmarks.prepare "build/dimer/$2"
done
```

水単量体 `monomer.json`、二量体 `dimer.json`、八量体 `octamer.json` は全系。
`mixed.json` は水 3 分子のうち 2 分子を UMA、中央の 1 分子を MM で扱う。
同じ元ファイルから組成ごとに変換する。GPU 検収の公式 E/F 照合には別途
同一重みの二量体を使い、各測定では対象構造の初期座標でも A と照合する。

実系では [比較設定の例](../benchmarks/water.json) を作業領域にコピーして編集する。
マニフェストはファイルの絶対パスを保持するので、測定側の最終配置で固定する。

```sh
python -m benchmarks.manifest build/run/settings.json build/run/manifest.json
```

| 設定 | 意味 |
| --- | --- |
| `checkpoint`、`converted` | 信頼できる元の .pt と同じ重みから変換した .numa。隣接 JSON のモデル名・原子順・タスク・電荷・多重度・出所と SHA-256 を使う |
| `atom_refs`、`form_refs` | 変換時に用いた参照表と同じファイル。使用しなかった場合は省略 |
| `structure`、`positions` | トポロジーを含む PDB と、必要ならより高精度な N×3 の初期座標 .npy。単位は Å |
| `ml_atoms`、`mm_xml` | 空配列は全系。部分系は順序付き 0 始まりの原子番号リストと分割前の OpenMM System XML。周期セルは XML の値を両経路に適用 |
| `mlLongRange`、`removeConstraints`、`links_nm` | 機械的埋め込みの設定。内部拘束は既定で除去。リンク距離は ML 原子番号、MM 原子番号、長さ nm の三つ組を並べる |
| `precision`、`inference` | OpenMM の single または mixed と、UMA の FP32 single_point。全系では OpenMM の double も指定可。CUDA 数値検収の対象精度は single と mixed |
| `mm_backend`、`integrator_backend` | A の MM と LangevinMiddle の出所。openmm または cupotential、既定は標準の積分器 |
| `fs`、`friction_ps`、`temperature_K`、`constraint_tolerance`、`seed` | 時間刻み、摩擦係数 (1/ps)、温度、拘束許容差、初速と積分の乱数 seed。全ステップで力を更新する |
| `report_every`、`warmup`、`steps`、`repeats` | 出力間隔 (0 で無効)、予熱、本計測のステップ数、反復数。短縮時は `short_reason` を記録 |
| `target`、`source_log`、`actual_baseline` | 実運用と照合した場合だけ production、現行ログのパス、true を指定。実重みと実構造も必須 |
| `d_equivalent` | 積分設定の同等性を確認した場合のみ true。既定では D を参考値とする |
| `legacy_result` | 旧 OpenMM のログがある場合は openmm、checkpoint_sha256、ms_step を含む JSON を指定。representative を使い、8.6.1 で元の推論を動かす対照と旧結果を分ける |

変換物の形状やタスクが異なる場合、現行の推論や積分器がこの手順で再現できない場合、
代表系の結果には本番比の判定を付けない。元の呼び出しを意図的に遅くする設定変更を行わない。

## オーナー承認後に限る手動実行

[実行許可と検収](gpu-tests.md) を先に完了する。承認対象のチェックアウト直下に
`build/offline/provenance.json` と同じビルドのインストール先を用意する。
承認時のハードウェア、ドライバー、チェックポイント、実行ライブラリ、試験基準、
コミットの一致を確認する。失敗時には修正と再レビューを行う。

| ケース | 推論 | MM | 積分器 |
| --- | --- | --- | --- |
| A | 既存の ASE と FAIR-Chem | 現行 | 現行 |
| B | 独自 | A と同一 | A と同一 |
| C | 独自 | ytworks | A と同一 |
| D | 独自 | ytworks | ytworks |
| S | A と同一 | 標準 | A と同一 |

全系は A、B のみ。S は A が既に改造版 MM の場合に追加する。
標準 MM と比較する場合も C、D では実際の置換と計測区間内の評価を要求する。
単一 GPU で 1 プロセスずつ実行し、A の最初のスナップショットを保存する。
各試行の E、F を同じスナップショットで検収してから 100 ステップ以上を予熱し、
16 ステップで Graph の安定を確認する。初期化時間と予熱時間は別集計。
各 1,000 ステップ以上を原則 5 回、初回以降の順序を固定 seed で入れ替える。
計測区間の直前と最後に同じ OpenMM Context の座標を読み、完了を保証する。
専用 GPU の使用メモリは NVML の 20 ms 間隔のサンプリング最大値。
短いピークは見逃し得る。計測中に Graph の捕捉が増えた場合は停止する。

```sh
make bench-gpu MODEL=uma-s-1p2p1 MANIFEST=build/dimer/s/mixed.json \
  BACKEND=custom RESULTS=build/timing/s/mixed/custom
make report RESULTS=build/timing/s/mixed/custom
```

M では `MODEL=uma-m-1p1` と `build/dimer/m/` を指定する。各構造について
`custom`、`cublaslt`、`cutlass` を個別に測る。全て FP32 で、候補の自動選択は行わない。
`NETERO_SEARCH=pairs` または `cells` で探索を指定できる。未指定では 64 原子からセルリスト。
`NETERO_RECOMPUTE=1` で辺ブロックを逆伝播時に再計算する。Graph 無効化は
`python -m benchmarks.runner --no-graph --qualification ... --manifest ... --out ...` で指定する。
再実行は毎回新規の出力先を使う。

結果は `manifest.json`、`environment.json`、`snapshot.npz`、各試行の JSON、
`samples.jsonl`、`summary.csv`、`summary.json`、`report.md` に残る。
所要時間の中央値の比を A/B、B/C、C/D、A/C、A/D として直接求める。
ns/day は 86.4 × fs ÷ (ms/step)。実系と等価な条件の単一軌道だけで判定し、
100 倍に必要な残りの µs/step と目標所要時間に対する比を示す。

## オーナー承認後の別計測

Nsight Systems と Nsight Compute は本計測の出力を共有しない。

```sh
make profile-gpu MODEL=uma-s-1p2p1 MANIFEST=build/dimer/s/mixed.json \
  PROFILE=nsys RESULTS=build/nsys/s/mixed/custom
make profile-gpu MODEL=uma-s-1p2p1 MANIFEST=build/dimer/s/mixed.json \
  PROFILE=ncu RESULTS=build/ncu/s/mixed/custom
python -m benchmarks.profile build/timing/s/mixed/custom build/nsys/s/mixed/custom
```

最後のコマンドは [Nsight Systems の SQLite 出力](https://docs.nvidia.com/nsight-systems/AnalysisGuide/index.html)
を CPU で読み、最速の等価構成の steady 区間を分類する。重なる異種処理は overlap に一度だけ数える。
gap は GPU イベントが記録されなかった時間で、CPU 側の待機や発行間隔はタイムラインで確かめる。
カーネル名による分類は概算であり、不明分も保持する。工程別の短縮目標は合計不足時間を
所要時間の比で配分した見積もり。Nsight Compute は同区間の最初の 50 起動を調べる。
