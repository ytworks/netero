# 単一軌道の A–D 比較

現行の実行コード、ログ、実系と許諾済み重みが揃うまでは代表系を使う。
このリポジトリで再現できる A は OpenMM-ML の ASE モデル、FAIR-Chem の
`single_point` と LangevinMiddle の組み合わせ。実際の運用と異なる場合は対照測定として扱う。
モデルごと、構造ごと、精度ごとに出力先を分ける。
正式な数値検収は FP32 で行う。100 倍は単一軌道での速度目標で、
数値検収の合否と分けて報告する。明示的に指定した TF32 は参考測定に限る。

小さなリガンド水溶液とタンパク質複合体は、どちらも同じ 27 原子を ML で扱う。
[明示溶媒の例](solvated.md)での CPU 比較は `make bench-examples-cpu` から実行できる。
同じ入力を承認後の A–D 比較にも使える。

## CPU で入力を固定する

[公式 CPU 比較環境](model.md) でモデルごとに汎用の `model.numa` を一度だけ作る。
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
4 系とも同じ NETUMA02 ファイルを使う。組成と計算条件の確定は Context ごとに行う。
旧モデルと旧 XML は使用できない。元のチェックポイントから再変換して System を作り直す。
GPU 検収の公式 E/F 照合には別途
同一重みの二量体を使い、各測定では対象構造の初期座標でも A と照合する。

実系では [比較設定の例](../benchmarks/water.json) を作業領域にコピーして編集する。
マニフェストはファイルの絶対パスを保持するので、測定側の最終配置で固定する。

```sh
python -m benchmarks.manifest build/run/settings.json build/run/manifest.json
```

| 設定 | 意味 |
| --- | --- |
| `checkpoint`、`converted` | 信頼できる元の .pt と同じ重みから変換した .numa。バイナリ先頭のモデル名・公式ソース・元ファイルの SHA-256 を隣接 JSON と照合し、両ファイルのハッシュを記録する |
| `task`、`charge`、`spin` | モデルが対応するタスク、ML 領域の総電荷とスピン多重度。水の例は omol、0、1 |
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

現行の推論や積分器をこの手順で再現できない場合は代表系として扱う。
代表系の結果には本番比の判定を付けない。元の呼び出しを意図的に遅くする設定変更を行わない。

## 代表系の GPU 比較環境

Linux x86_64、Python 3.12 用の[比較用ロック](../tools/requirements-benchmark.txt)を
[CPU 用ロック](../tools/uma/requirements-cpu.txt)と組み合わせる。PyPI の既定版で
生じた CUDA 13 の依存競合を避けるため、A の公式推論には PyTorch 2.13.0 の
cu129 ビルドを選んだ。CUDA 12 のライブラリはこの推論用に併設する。
OpenMM 8.6.1、独自 UMA、ytworks 版は CUDA 13.4.3 のまま共通とし、
すべての計測にこの同一環境を使う。既存の運用環境との同一性は未確認。

GPU を渡さない環境で、[検収](gpu-tests.md)と同じ 2 つの wheel を用意する。
下記はリポジトリ直下から新しいシェルで実行する。

```sh
python3.12 -m venv build/benchmark-env
. build/benchmark-env/bin/activate
sed '/^torch==/d' tools/uma/requirements-cpu.txt > build/benchmark-common.txt
python -m pip install -r build/benchmark-common.txt -r tools/requirements-benchmark.txt \
  build/offline/openmm_uma-*.whl build/cupo/*-1omm86-*.whl
python -m pip check
python -m pip freeze > build/benchmark.freeze
python -c 'from benchmarks.validation import native_hashes; print(native_hashes()["wheel_sha256"])'
```

修正版 `8d82f38` の検収用・比較用環境で、依存チェックと `native_hashes()` の
136 項目の一致を確認した。実行時には [公式ソース](model.md)のパスを
`PYTHONPATH` に設定し、`OPENMM_PLUGIN_DIR` の空ディレクトリ設定を解除する。
CUDA 13.4.3 の `lib64` または `lib` を共有ライブラリ検索の先頭に置く。
GPU での併用は未検証。承認後はライブラリの読み込み先を確認し、
数値検収の合格記録と一致する版・入力・機体だけで測定する。

## 同じ座標で ML と MM を検収する

判定値は [acceptance.json](../acceptance.json) に固定してある。
[比較処理](../benchmarks/accuracy.py) は初期座標を設定して仮想サイトを計算した後、
予熱前の同じ座標でスナップショットを取得する。速度測定中にグループ別の評価は行わない。

部分系では元の MM のすべての force group と別指定の逆空間 group を調べ、
1〜31 の空き番号を一つだけ ASE の PythonForce または UmaForce に割り当てる。
OpenMM-ML 1.9 が加える PME 差し引き用の CustomCVForce は既定の group 0 に残す。
この補正は残余 MM に一度だけ含む。改造版への置換後にも ML の粒子順と group の
独立性を確認する。空きがない場合と、別の Force が同じ group を使った場合は停止する。
積分では全 group を有効にする。

| 対象 | 対照 | 判定 |
| --- | --- | --- |
| ML 単独 | A の ML 単独 | エネルギー絶対差 10⁻⁴ eV 以下、原子当たり 3 × 10⁻⁵ eV 以下、力の成分 RMSE 3 × 10⁻⁵ eV/Å 以下、最大差 2 × 10⁻⁴ eV/Å 以下 |
| B の全系（ML＋MM） | MM が同じ A の全系 | ML 単独と同じ 4 つの絶対誤差基準 |
| 残余 MM と ML–MM 相互作用 | 標準 MM の同じ寄与 | 相対エネルギー差 10⁻⁴ 以下、相対力 RMSE 10⁻³ 以下 |
| 部分系を含む全系（B、C、D を含む全構成） | 標準 MM と公式 ML の和 | 同じ相対基準 |
| 加算性 | 各構成の全系と ML 単独＋残余 MM | 同じ相対基準 |

ML エネルギーの分母にはリンク水素も含める。力の比較は選択された実原子と、
リンク仮想サイトの力を受け取る親原子に限定する。ML 領域外の溶媒で RMSE を
薄めず、親に分配した力と仮想サイトの行を二重に数えない。それ以外の実原子に
ML 力がある場合は停止する。全系 UMA の場合は ML の基準だけを用いる。

B では全系の原子当たりの差と力の誤差を全実原子で計算する。標準 MM の対照を
S にした場合も B の全系の絶対差は A に対して判定する。C、D でも A との差は
記録し、全系の合否には標準 MM に対する相対基準を使う。

残余と全系の相対基準は [ytworks 版の比較試験](../tests/cupo/test_gpu.py) にそろえた。
エネルギーは kJ/mol で `|ΔE| / max(1, |E_ref|)`、力は kJ/(mol·nm) で
実原子の全成分から `RMS(ΔF) / max(1, RMS(F_ref))` を計算する。
分母の下限 1 によって対照がゼロに近い系でも絶対誤差で判定できる。
全系のエネルギーや力の大きさで ML 単独の誤差を許容することはない。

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
単一 GPU で 1 プロセスずつ実行し、A の初回を `snapshot.npz` に保存する。
標準 MM の対照は通常 A を使う。A が改造版なら初回に限り S を先に取得し、
`stock.npz` を標準 MM の対照とする。両ファイルには OpenMM 単位での各寄与、
ML の group、粒子順と力を受け取る実原子の配列を含める。
各試行の E、F を照合してから 100 ステップ以上を予熱し、
16 ステップで Graph の安定を確認する。初期化時間と予熱時間は別集計。
各 1,000 ステップ以上を原則 5 回、初回以降の順序を固定 seed で入れ替える。
計測区間の直前と最後に同じ OpenMM Context の座標を読み、完了を保証する。
専用 GPU の使用メモリは NVML の 20 ms 間隔のサンプリング最大値。
短いピークは見逃し得る。計測中に Graph の捕捉が増えた場合は停止する。

```sh
make bench-gpu MODEL=uma-s-1p2p1 MANIFEST=build/dimer/s/mixed.json \
  BACKEND=cublaslt RESULTS=build/timing/s/mixed/fp32-cublaslt
make report RESULTS=build/timing/s/mixed/fp32-cublaslt
```

M では `MODEL=uma-m-1p1` と `build/dimer/m/` を指定する。各構造について
`custom`、`cublaslt`、`cutlass` を FP32 で個別に測る。既定は cuBLASLt で、
候補の自動選択は行わない。辺のチャンクサイズは `--chunk-size` で
512、1024、2048、4096 から選ぶ。既定は 4096。
`edge_checkpointing=recompute_per_chunk` は複数チャンク時や `NETERO_RECOMPUTE=1` 時に逆伝播で辺の中間値をチャンクごとに再計算する方針を表す。`NETERO_RECOMPUTE=0`（既定）かつ全辺が単一チャンクに収まる場合（上限 1,536 MiB、不足時は自動フォールバック）は、順伝播の辺・ノード中間値と一括バッチ化した `radialMLP` 出力を保持して逆伝播の再計算を省略する。また `cublaslt` の FP32 経路では、大規模な行列積に対して INT8 Tensor Core 上の厳密 3M×3N Ozaki 分解（`NETERO_OZAKI=0` で無効化可）をウォームアップ時に自動計測・選択し、SIMT FP32 と同等の数値検収精度を保ったまま高速化する。
`NETERO_RECOMPUTE=0`（既定）では、同じ座標評価内で Wigner 回転とその微分、
辺の順序と両方向の索引を共有する。実辺数が 1 チャンクに収まれば通常の作業領域だけで共有できる。
CUDA の追加確保量は有効辺数が決まる前に[近傍の予約容量から決める](layout.md)。
複数チャンクでは `--geometry-cache-mib`（Make では `GEOMETRY_CACHE_MIB`）で
指定した追加容量内に保存し、収まらない部分を再計算する。上限は Force ごと、
Context ごとに既定 256 MiB。0 を指定すると追加保存を行わない。
`NETERO_RECOMPUTE=1` では設定容量にかかわらず回転と索引を毎層再計算する。
`geometry_policy` はそれぞれ `bounded_frame_cache` と `recompute_per_layer`。
同じ集計では独自推論の全試行でこの方針と `geometry_cache_mib` を揃える。

`NETERO_SEARCH=pairs` または `cells` で探索を指定できる。Graph 無効化は
`python -m benchmarks.runner --no-graph --qualification ... --manifest ... --out ...` で指定する。
再実行は毎回新規の出力先を使う。

TF32 は別の出力先で次のように測定する。A と S は FP32 のまま、
独自推論にだけ明示的な cuBLASLt の TF32 を使う。ML と全系の数値差を記録し、
残余 MM の精度と出力の有限性を確認する。FP32 の検収合格や本番比 100 倍の判定には含めない。

```sh
python -m benchmarks.runner --manifest build/dimer/s/mixed.json \
  --qualification build/validation/uma-s-1p2p1/qualified.json \
  --math-mode tf32 --backend cublaslt --chunk-size 4096 \
  --out build/timing/s/mixed/tf32-cublaslt
```

結果は `manifest.json`、`environment.json`、`snapshot.npz`、各試行の JSON、
`samples.jsonl`、`summary.csv`、`summary.json`、`report.md` に残る。
各試行の `steady_counters` には定常区間のグラフ捕捉・再生、ホスト同期、
改造版 MM 評価の増加分を保存する。計測終了直後、次のエネルギー取得前に
以下の値を記録する。集計表には各構成の試行間の最大値を示し、A と S は対象外とする。

- `fallback_plans` は専用積に切り替えた計画の累計、`separate_bias_plans` は
  cuBLASLt の通常の行列積後にバイアスを別途加える計画の累計。
  初期化と再計画を含み、同じ行列寸法でも順逆やバイアスのアドレスが異なれば別の計画になる。
  集計の `max_fallbacks` と `max_separate_bias_plans` はカーネル起動回数を表さない。
  バイアス分離を強制する試験用の `NETERO_SEPARATE_BIAS=1` は計測時に拒否する。
- `geometry_cache_bytes` は追加確保したバイト数。`geometry_cached_chunks`、
  `geometry_builds`、`geometry_reuses` は計測区間の最終評価における
  保存チャンク数、構築回数、再利用回数。

数値検収と速度目標の到達はそれぞれ
`accuracy_passed` と `achieved_100x` で確認する。
所要時間の中央値の比を A/B、B/C、C/D、A/C、A/D として直接求める。
ns/day は 86.4 × fs ÷ (ms/step)。実系と等価な条件の単一軌道だけで判定し、
100 倍に必要な残りの µs/step と目標所要時間に対する比を示す。

## オーナー承認後の別計測

Nsight Systems と Nsight Compute は本計測の出力を共有しない。

```sh
make profile-gpu MODEL=uma-s-1p2p1 MANIFEST=build/dimer/s/mixed.json \
  PROFILE=nsys RESULTS=build/nsys/s/mixed/fp32-cublaslt
make profile-gpu MODEL=uma-s-1p2p1 MANIFEST=build/dimer/s/mixed.json \
  PROFILE=ncu RESULTS=build/ncu/s/mixed/fp32-cublaslt
python -m benchmarks.profile build/timing/s/mixed/fp32-cublaslt build/nsys/s/mixed/fp32-cublaslt
```

最後のコマンドは [Nsight Systems の SQLite 出力](https://docs.nvidia.com/nsight-systems/AnalysisGuide/index.html)
を CPU で読み、最速の等価構成の steady 区間を分類する。重なる異種処理は overlap に一度だけ数える。
gap は GPU イベントが記録されなかった時間で、CPU 側の待機や発行間隔はタイムラインで確かめる。
本計測と異なる辺の再計算方式やキャッシュ設定のプロファイルは集計しない。

カーネル名による分類は概算であり、不明分も保持する。`bulk` と `perRow` は
テンプレート引数から距離基底、回転、集約、微分などを判別する。
`backward` は微分専用の処理と `tiled<true>` の時間に限る。順逆で名前が共通の
行列積、正規化、ゲート、集約はそれぞれの工程に含まれる。CUB の scan は近傍探索、
radix sort は辺の整列に算入するため、MM 側も同じ処理を使う場合はタイムラインで確認する。
`control` は条件分岐やチャンク範囲を設定するカーネル、`adapter` は OpenMM と
独自推論の間で座標を取り出し、力を加算するカーネルを指す。
工程別の短縮目標は合計不足時間を
所要時間の比で配分した見積もり。Nsight Compute は同区間の最初の 50 起動を調べる。
