# PR #2 オーナー再レビュー

**LJPME 修正版の再レビュー待ち**　[Draft PR #2](https://github.com/ytworks/netero/pull/2)

## 初回の実機検証と LJPME の修正

実機の承認対象は `dec5e3ff6f68fde801ce16551bac998e4034cfed`。
2027-01-01 に RTX PRO 6000 Blackwell Server Edition 1 枚で試験した。
**両モデルの公式二量体照合は合格。全体の GPU 検収は未完了。** 同一の通常幅の
固定乱数重み（シード 41）を使い、公式 FAIR-Chem の CPU 出力と GPU の FP32 経路を比較した。
原子数は 6。実重みと明示溶媒の速度は未検証。

| モデル | エネルギー絶対差 eV | 力の成分 RMSE eV/Å | 最大成分差 eV/Å | 方向微分差の最大値 eV/Å |
| --- | ---: | ---: | ---: | ---: |
| UMA-S | 7.00 × 10⁻⁸ | 5.07 × 10⁻⁸ | 1.29 × 10⁻⁷ | 1.30 × 10⁻⁵ |
| UMA-M | 1.37 × 10⁻⁷ | 8.32 × 10⁻⁷ | 2.29 × 10⁻⁶ | 1.08 × 10⁻³ |

- S の `make test-gpu` は公式事前照合の後、42 件合格、43 件目の
  `test_nonbonded[LJPME]` で停止した。残りの併用試験 2 件は別実行で合格。
  4 幅のチャンク境界、複数チャンク、CCMA 境界、NVE・NVT・NPT を含む。
  力のみの区間で Graph 再生は 16 回増え、明示同期と再記録の増加はゼロ。
  併用試験の Graph 有効時は UMA 114 回、非結合 64 回、全ステップ 0 回の再生を確認した。
- M は公式照合に加え、512 辺の境界、複数チャンク、併用時の Graph 有効・無効の
  4 件に合格した。Graph 有効時の再生回数は S と同じだった。LJPME の失敗は
  UMA に依存しない MM の試験で発生したため、M の全件実行は修正後に行う。
- Compute Sanitizer 4 種、A–D 比較、Nsight は未実行。どちらにも `qualified.json` はない。
  [機械可読の記録](benchmarks/results/sm120-dec5e3f.json)にはビルド・入力の SHA-256、
  試験別の判定、追加診断と生ログのハッシュを記載した。機体識別子は公開用にハッシュ化した。

### 自動格子の差と判定

同じ 125 原子、カットオフ 0.95 nm、Ewald 許容誤差 5 × 10⁻⁴ で、
標準 OpenMM の静電格子は 35³、分散格子は 18³。ytworks 版は 35³ を共用した。
結合パラメータ 0.2 で標準のエネルギーは −20.419265、ytworks 版は −20.406429 kJ/mol。
差 0.012836 は許容値 0.002042 kJ/mol を超えた。0.8 の追加診断でも同じ傾向だった。
切り分け用に標準側の分散格子だけを 64³ にした場合、0.2 で相対差が
6.29 × 10⁻⁴ から 2.43 × 10⁻⁶ になった。この追加診断は合否に使っていない。

### 修正と再検証

[実装修正](https://github.com/ytworks/netero/compare/dec5e3ff6f68fde801ce16551bac998e4034cfed...8d82f3899ef6c46fc2015392a45a7aa9de9a2ee1)
では [LJPME の電荷項だけを ytworks 版に移す](docs/cupotential.md#変換と再現性)。
標準側は元の分散格子を維持する。元の自動格子のまま比較し、許容差を変更しない。
[回帰試験](tests/openmm/test_ljpme.py)で分割前後の E・F、例外、オフセット、
力のグループを検査した。失敗時と同じ 125 原子の標準 OpenMM Reference で両項に分けた
場合、2 条件とも分割前との差は 5 × 10⁻¹⁴ kJ/mol、1.6 × 10⁻¹⁵ kJ/(mol·nm) 以内だった。
この検算に ytworks 版の CUDA は含まない。

```sh
git diff --binary --no-ext-diff dec5e3f..8d82f38 | shasum -a 256
# 2f886ef5d4061186051acc487516d6962870c4ca0f33ead467c29ea89c70301c
```

修正後の `make build-cpu`、`make test-cpu` は 203 件合格、スキップなし。
標準ライブラリ 80 件、変換 23 件、計算コア 16 件、S・M 各 42 件。
`8d82f38` の Linux SM120 オフラインビルド、ytworks 版のソース照合、
接続規則 13 件も合格した。修正後の CUDA wheel の SHA-256 は
`cb3f66926fab560d0f8cbe5ea3be64b2c9c20b6a64ed893dc68b5dad5be5a9e3`。
Linux にこの wheel を導入し、Reference で LJPME 回帰 3 件に再度合格した。
[検収用](docs/gpu-tests.md)と[比較用](docs/benchmark.md#代表系の-gpu-比較環境)の両環境で
`pip check` が通り、ネイティブ配布物など 136 項目のハッシュが一致した。
代表系の公式比較用に PyTorch 2.13.0+cu129 を選んだ。OpenMM と両プラグインは
CUDA 13.4.3 を使用する。この組み合わせでの公式 GPU 推論は未確認。
修正版の実機検証には最終 HEAD の明示承認が必要。最初に公式 E・F と
LJPME 回帰を確認し、両モデルで全検収をやり直す。

## 初回実機検証までの変更履歴

[第 2 回レビュー](https://github.com/ytworks/netero/pull/2#issuecomment-8274613082) の
必須修正 3 件と性能改善 2 件を反映した。正式経路は UMA の FP32。
合否は[精度基準](acceptance.json)で判定し、単一軌道での 100 倍は目標とする。
明示 TF32 は参考測定に限る。オーナーがこのチャットで対象版の通過と実行を
指示するまで、GPU の割り当て、予約、検出、初期化、実行は行わない。

- PR 全体のベースは `5eb438d487520e3c512a4d22ebf222b280507ba8`。
  [第 2 回レビューへの対応差分](https://github.com/ytworks/netero/compare/077c46ad91f3eefbe006ac80339afbbe121a39a4...aa6ee9e72de46a1de35c78df1032cb7243ecfe56) は
  `077c46a` から実装・試験の `aa6ee9e` まで。
  承認対象はそれらを含む PR の最終 HEAD。
- `NETUMA02` と XML v2 を維持した。追加容量の属性がない v2 では 256 MiB を使う。
  初回ドラフトの `NETUMA01` と旧 XML は[元の重みから再作成](docs/model.md)する。

```sh
git diff --binary --no-ext-diff 077c46a..aa6ee9e | shasum -a 256
# b22e3fa68577e96d0ead7889d7a0d8e393bebf9d3679e1227f4075d705c594c4
```

## 明示溶媒のレビュー対応

[最新の指摘](https://github.com/ytworks/netero/pull/2#issuecomment-8276132370) に対する
[実装差分](https://github.com/ytworks/netero/compare/e49e7aed8d3958f0a5f3962e535990dae2cf66ac...5b846f98d43d5d537665562506af324714f6da56) は
`e49e7ae` から `5b846f9` まで。以降の資料と実行記録を含む最終 HEAD を承認対象とする。

```sh
git diff --binary --no-ext-diff e49e7ae..5b846f9 | shasum -a 256
# 45890c81671553f974c1ac6a95a6c9da9c35adbafbcd6ce05a6c6f1c6a6a3470
```

| 指摘 | 変更と確認 |
| --- | --- |
| CPU 速度差 | [従来の測定値](docs/solvated.md#cpu-実測結果)を残し、検算用の行列積、逆伝播時の再計算、UMA-M のピーク RSS と SM120 の位置付けを追記。各演算の速度への寄与は未計測。 |
| 実重みと刻み | [準備コマンド](docs/solvated.md#実重みと参照表で条件を固定する)に重みと参照表のパス、刻みを追加。[試験](tests/openmm/test_solvated.py)で既定の条件、任意パス、同名衝突、ハッシュ不一致と表の取り違えを確認。用途情報のない旧ファイルは従来のファイル名とハッシュ照合を維持。 |
| 実行例 | [共通オプション](examples/_cli.py)を使い、両例で座標、仮想サイト、速度の順に初期化。[接続試験](tests/openmm/test_example_flags.py)で 1.0 fs、0 MiB、FP32 を実際の積分器と Force で確認。[引数の試験](tests/test_example_flags.py)で不正値と未承認 CUDA を計算ライブラリの読み込み前に拒否。 |
| 初回実機検証 | [検証処理](benchmarks/validation.py)で公式照合の次にネストした条件ノードを優先。CPU で [実行順](tests/test_validation_order.py)と pytest の収集順を照合。全 45 件と既存の判定を維持。 |

実重みのパスと参照表の試験には検証用のヘッダーとメタデータを使用した。
1.0 fs の短い MD には縮小構成を使用した。許諾済みの重みでの一致と刻みの安定性は未検証。

[修正後の CPU 再計測](https://github.com/ytworks/netero/actions/runs/53109512816) では
通常幅の固定乱数重みで S・M と水溶液・複合体の全 4 条件が合格した。ML エネルギーの
絶対差は最大 2.972 × 10⁻⁶ eV、力の成分 RMSE は最大 7.073 × 10⁻⁶ eV/Å。
同一ジョブ内の初期状態が一致する組で比べると、独自 CPU 検算版は公式版の
6.64〜18.79 倍の時間を要した。[再計測表](docs/solvated.md#レビュー修正後の-cpu-再計測)と
[CSV](benchmarks/results/solvated-review.csv) に詳細を記載した。

実装 `5b846f9` の [公式 CPU 照合](https://github.com/ytworks/netero/actions/runs/53109518570)、
[Reference](https://github.com/ytworks/netero/actions/runs/53109518594)、
[標準試験](https://github.com/ytworks/netero/actions/runs/53109518582)、
[SM120](https://github.com/ytworks/netero/actions/runs/53109518578) と
[ytworks 版](https://github.com/ytworks/netero/actions/runs/53109518665) のオフラインビルドは合格した。

## 追加の明示溶媒例

[追加の実装差分](https://github.com/ytworks/netero/compare/5637d481f45667073f2d86426152d4eb3fe165f6...7bbdcf38e18e2ada8e4a1621b8b57b067605db14)
は `5637d48` から `7bbdcf3` まで。初回の計測記録は `e49e7ae` に保存した。

```sh
git diff --binary --no-ext-diff 5637d48..7bbdcf3 | shasum -a 256
# d5f3607f6c24c7f24abe462514dbfda9bd81f92e6277a1b90c34afbee389ccf6
```

- [入力と文献](docs/solvated.md)を参照。8W9 の水溶液は 723 原子、5YJ8 の複合体は
  60 残基を含む 8,959 原子。どちらもリガンドの 27 原子だけを UMA に渡す。
- [再生成](tools/rebuild_solvated.py)で配布した 6 ファイルの一致を確認した。
  [接続試験](tests/openmm/test_solvated.py)は両モデルで周期セル、拘束、351 対の除外、
  加算性、XML 復元、ハッシュ変更の拒否と [Reference MD](examples/solvated.py) を確認した。
- [比較の実装](benchmarks/solvated_cpu.py)は 1 論理 CPU で A と B を順次実行。
  CPU の A は公式 FAIR-Chem と ASE。計測用の A だけは XML 用の重みの複製を避けるため
  コールバックの直列化を無効にした。モデル、精度、力の評価頻度は維持した。
- [CPU 計測 4 件](https://github.com/ytworks/netero/actions/runs/53104807838)は通常幅の
  固定乱数重みで全件精度合格。ML の力の成分 RMSE は最大 7.073 × 10⁻⁶ eV/Å。
  独自 CPU 検算版の時間は公式版の 5.96〜16.70 倍。初回の一部中断を受け、
  初期化を修正して全条件を取り直した。[数値と限界](docs/solvated.md#cpu-実測結果)、
  [生データ](benchmarks/results/solvated-cpu.csv)、[比較結果](benchmarks/results/solvated-cpu.json)を参照。
- [検証後の A–D 手順](docs/solvated.md#承認後の-gpu-比較への接続)は未実行。
  2 系 × 2 モデルで末尾の A–D 一組の見積もりの 4 倍を目安とする。

## 第 2 回レビューの修正と検証

| 指摘 | 実装 | 確認方法 |
| --- | --- | --- |
| 1-1 バイアス融合非対応 | [cuBLASLt](src/cuda/dense.cuh) の候補がない場合や試行が非対応の場合、同じ精度で通常積と別加算を試す。両方失敗した場合は FP32 なら専用積、TF32 なら形状付きエラー。その他のエラーは伝播 | [CPU で選択順を検査](tests/native/dense_plan.cpp)。実機では `test_separate_bias` で分離を強制し Graph 有無を比較 |
| 1-2 代替計画の過少報告 | [計測](benchmarks/runner.py)で初期化を含む累計の代替計画数とバイアス分離計画数を取得し、[集計](benchmarks/report.py)で各構成の試行間最大値を出力。定常時の再生・同期回数は区間差 | [試験](tests/test_protocol.py)で定常区間の増分がゼロでも累計を保持し、欠損を拒否 |
| 1-3 異常時の復旧 | [近傍探索](src/cuda/chunks.cuh)から trap を除去。最初のエラーを Context ごとに保存して辺数をゼロにし、[力の加算](src/openmm/Adapter.cu)を抑止。通知後は再構築 | [状態遷移](tests/test_status.py)と[極端な入力](tests/native/test_native.py)を CPU で確認。実機では `test_invalid_coordinates_recover` と単原子の `test_isolated_lookup_recovery` |
| 2-1 実辺数に基づく再利用 | [共通の保存先選択](src/core/chunk.h)を CPU、CUDA 通常実行、Graph で使用。Wigner 回転とその導関数、両方向の CSR を同じ評価の中だけ保持。未保存のチャンクだけ再構築 | [CPU 試験](tests/native/test_native.py)で 65 原子・単一チャンクと 5 チャンクの全保存、部分保存、強制再計算を比較。[OpenMM](tests/openmm/test_plugin.py)で Context 分離と XML 復元。実機は `test_chunk_boundary` と `test_multichunk_geometry` |
| 2-2 空の集約行 | [Segments と PairForce](src/core/ops.h) は寄与のない行の読み書きを省略。逆伝播で送信元だけに辺を持つ原子は処理 | [直接試験](tests/native/segments.cpp)で負のゼロを使い不要な書き込みを検出し、両方向の寄与も確認 |

### 異常通知と保存領域

- [CUDA 実行部](src/cuda/engine.cu)の通常実行とエネルギー要求では、その評価で異常を通知する。
  力だけの Graph では待機を増やさず、次に完了を確認できた評価、エネルギー要求、
  または明示的な Context 診断で例外を返す。通知まで異常が続く間は UMA の力を加えない。
  異常発生から通知までに進んだステップは無効なので、正常な座標やチェックポイントへ戻す。
- [追加容量](docs/layout.md)は Force と Context の組ごとに既定 256 MiB。
  `geometry_cache_mib=0` でも実辺が 1 チャンクなら作業領域を共有できる。
  `NETERO_RECOMPUTE=1` は全チャンクで再計算する。必須領域の拡張がメモリ不足で
  失敗すると、追加領域と参照する Graph を破棄して一度だけ再試行する。
  [CPU で割り当て失敗を模擬](tests/test_workspace.py)した。実機のメモリ不足時の復旧は未検証。
- UMA-M の N=1,000、E=100,000、幅 4,096 では、追加予約約 252.38 MiB のうち
  約 173.06 MiB を使用する見積もり。力評価ごとの構築は 550 回から 25 回になり、
  残り 525 回は再利用する計画。実行時間は未計測。

## 比較するもの

リポジトリには実運用コード、現行の比較ログ、実系と許諾済み重みがなかった。
[配布モデル](https://huggingface.co/facebook/UMA#model-checkpoints)から
S は `uma-s-1p2p1`、M は `uma-m-1p1` を選んだ。
[構成の根拠と各層の対応](docs/model.md)を参照。学習済み
チェックポイントの構成が異なれば検査で停止する。旧世代の S、他の派生版、
直接力ヘッドには自動変換しない。実系の A を確定するまでは
OpenMM-ML の ASE と公式 single_point を代表対照に限定する。

| 固定対象 | 版と検証箇所 |
| --- | --- |
| OpenMM | [公式安定版 8.6.1](https://github.com/openmm/openmm/releases/tag/8.6.1) を開始時に確認。CPU、CUDA ヘッダー、ABI、Python で固定 |
| OpenMM-ML | [1.9](https://github.com/openmm/openmm-ml/tree/fe1a0e6deb2f8e5f696fd4e933b240b102a7598a) の mechanical embedding と ASE。外部登録名は netero-uma |
| FAIR-Chem | [c08e913](https://github.com/facebookresearch/fairchem/tree/c08e91316ec1cf4ded774442c5518e7fa7635506/packages/fairchem-core)。231 ファイルの合成 SHA-256、PyTorch 2.13.0+cpu と [参照環境](tools/uma/requirements-cpu.txt) |
| CUDA | [Toolkit 13.4.3](tools/toolkit.py)、[CUTLASS da5e086](https://github.com/NVIDIA/cutlass/tree/da5e086dab31d63815acafdac9a9c5893b1c69e2)。SM120 のみ。正式経路は cuBLASLt PEDANTIC、CUTLASS SIMT または専用 FP32。暗黙の半精度と fast-math を無効化 |
| ytworks | 調査時 [main の e834025](https://github.com/ytworks/cuPotential/tree/e8340254313118a7b38d2ff3f33b7a36b12ed10e) は指定 SHA と同一。[同梱差分](patches/cupotential-sm120.patch) で自動列挙を除去し、ビルド条件と実行カウンターを追加。正規 libcupo 0.3.5、Python 3.12、タグ 1omm86 |

## 検収仕様と実装の対応

| 仕様 | 実装と元モデルの対応 | 確認方法と状態 |
| --- | --- | --- |
| A・B | [変換](tools/uma/convert.py) と [テンソル定義](tools/uma/lower.py) が EMA、基底、テンソル全件、正規化と原子参照値を照合。組成・電荷・スピン・タスクに依存する MoLE を Context ごとに統合 | [変換試験](tests/uma/test_convert.py) と [公式 CPU 比較](tests/uma/official.sh) 合格。実ファイル未確認 |
| B | [近傍](src/core/engine.cpp)、[Wigner 回転と導関数](src/core/geometry.h)、[距離基底、SO(2)、ゲート、集約、残差、正規化、エネルギーと逆伝播](src/core/ops.h)。各層の実験室座標系で照合 | [ネイティブ試験](tests/native/test_native.py) 合格。並進、回転、置換、有限差分、連続フレーム、三斜晶、複数像、カットオフ、縮退した近傍殻、再計算を含む |
| B | [CUDA](src/cuda/engine.cu) と [探索](src/cuda/neighbors.cuh) は 0.6 Å の余白、全対とセル、宛先順に辺を圧縮。容量上限が増えるセル変更は評価前に拡張。回転と読出し、逆回転と集約を融合。[行列積](src/cuda/dense.cuh) と内部 Graph の有無、チャンク幅、回転の再計算を選択 | SM120 コンパイルとリンク合格。承認版で S の Graph 再生、数値、明示同期を確認。Sanitizer と速度は未検証 |
| A・C | [Force と XML](src/openmm/UmaForce.cpp)、[Reference](src/openmm/ReferenceKernel.cpp)、[CUDA](src/openmm/CudaKernel.cpp)、[配列変換](src/openmm/Adapter.cu)、[Python API](python/openmm_uma/api.py)。OpenMM の現在のストリームを使用。混合精度補正、再配置、パディングと 32.32 固定小数点加算に対応 | [接続試験](tests/openmm/test_plugin.py) で CPU の力、符号、単位、group、複数 Context、XML、再開、仮想サイト、例外、オフセット、PME 補正、拘束とセル復旧に合格。実機の範囲は冒頭の記録を参照 |
| C | [ytworks の変換・出所照合](python/openmm_uma/cupotential.py)。ML/MM 分割後に一度だけ置換。Ewald を指定。対象がなければ停止。積分器は別選択 | [CPU 判定](tests/cupo/test_cpu.py)、[ソースビルド](tools/cupo/build.py) 合格。承認版の [実機試験](tests/cupo/test_gpu.py)で CCMA 境界、PME、併用 Graph が合格。LJPME は要再検証 |
| D・E | [承認前の拒否](tools/approval.py)、[入力固定](benchmarks/manifest.py)、[資格確認](benchmarks/validation.py)、[逐次計測](benchmarks/runner.py)、[集計](benchmarks/report.py)、[Nsight 解析](benchmarks/profile.py) | [異常系と判定](tests/test_protocol.py)、[模擬トレース](tests/test_profile.py)、試験収集は合格。実測なし |

計算コアの単位は Å、eV、eV/Å。OpenMM の座標に 10 を掛けて入力し、
エネルギーに 96.48533288249877、力にその 10 倍を掛ける。力は −∂E/∂r。
FP32 の積和順は MoLE 統合、回転、辺の集約と行列積で変わり得る。
原子順・組成・タスク・電荷・多重度を変更する場合は同じモデルで Context を作り直す。

## 実機承認前の実行記録

2027-01-01、GPU を割り当てない環境で実施。ビルド・テストの入口は
[README](README.md)、詳細は [公式照合](docs/model.md) と [改造版](docs/cupotential.md)。

| コマンドまたは記録 | 結果 |
| --- | --- |
| `python -m tools.dependencies cpu`、`make build-cpu` | macOS arm64、Python 3.12.12、CMake 3.31.10、SWIG 4.5.1。C++ と wheel をビルドし、専用環境に導入。wheel SHA-256 は `6d2f09de43b08e410a54eb8a734330605c2b9cea609225de88419e997f850487` |
| `make test-cpu` | 標準ライブラリ 78 件、変換 23 件、計算コア 16 件、S・M 各 39 件の接続で計 195 件合格。スキップ 0。縮小構成で全系・部分系を各 3 ステップ |
| `clang++ -O1 -fsanitize=address,undefined,float-cast-overflow -fno-sanitize-recover=all` で構築した単体実行ファイル | 計算コアの 16 件が合格。集約行、行列積の経路選択の単体プログラムも同じ検査設定で別途実行して合格 |
| `make test-full-cpu` | NumPy 固定乱数、通常幅。3 ステップ後の全系・部分系のエネルギーは S で 80.486694・64.017959、M で 193.848432・177.266600 kJ/mol。動作確認用 |
| `make gpu-plan` と pytest の収集 | [45 件の一意な ID と判定](docs/gpu-plan.json) を照合。[Linux Reference](https://github.com/ytworks/netero/actions/runs/53100294019) でも収集。承認前の GPU 実行 0 件 |
| `make test-reference MODEL=...` 相当の [Linux 公式比較](https://github.com/ytworks/netero/actions/runs/53100293974) | 両モデル、各 2 規模の 4 ジョブ。通常幅の単量体、二量体、八量体、部分系の比較入力も生成 |
| `make build-offline` 相当の [SM120 ビルド](https://github.com/ytworks/netero/actions/runs/53100293966) | コンパイル・リンク・readelf・cuobjdump 成功。libOpenMMUmaCUDA.so の SHA-256 は `0c74b925d8f9e0435573538a87db1e377acec07da134eefc328130254f614c6e` |
| `make build-cupo CUPO_SOURCE=build/cupo-source` 相当の [改造版ビルド](https://github.com/ytworks/netero/actions/runs/53100293905) | ソース、差分、ビルド、wheel 導入の確認に合格。wheel SHA-256 は `78edf5df23db0d51f944a7c338c4b742103dbcefbdb455d1e25680e231270cec` |

表末尾の Linux ログとビルドハッシュは実装 `aa6ee9e` の記録。
最終 HEAD の再検査は [PR の Checks](https://github.com/ytworks/netero/pull/2/checks) に残る。
実行時はそのビルド自身の `provenance.json` と照合する。

[SM120 の全 49 カーネル](docs/sm120-resources.tsv) で ptxas のスピル読み書きは 0 B。
以下の共有メモリは cuobjdump の報告値。回転には別に 144 B のスタックがある。
CUDA 13.4 の `double4` 非推奨警告がある。占有率や時間は測っていない。

| 処理 | レジスタ数 | 共有メモリ B |
| --- | ---: | ---: |
| Normalize / Balance | 38 / 39 | 各 1,040 |
| GatherRadial / Gate / Segments | 40 / 40 / 48 | 各 1,024 |
| GatherGrad / ScatterGrad / FeatureGrad | 63 / 48 / 40 | 各 1,040 |
| 回転 / 近傍順位選択 | 80 / 40 | 1,024 / 7,344 |
| 専用積の順 / 逆 | 56 / 48 | 各 9,536 |

### 公式 CPU との数値差

[原記録](tests/uma/cpu-results.json) は [aa6ee9e の計測](https://github.com/ytworks/netero/actions/runs/53100293974)。
公式クラスを同一構造・固定乱数重みで実行し、未統合の出力と C++ の出力を独立に照合。
通常幅の水、三斜晶、水二量体の FP32 で各列の最大値を示す。縮小版の FP64 も含め
18 比較および公式の乱数 seed を変えた再現性 2 件が合格した。

| モデル | ΔE 絶対値 (eV) | 原子当たり (eV) | 力 RMSE (eV/Å) | 力最大成分差 (eV/Å) | 層最大差 |
| --- | ---: | ---: | ---: | ---: | ---: |
| S | 2.600e-7 | 8.666e-8 | 2.484e-7 | 4.470e-7 | 5.245e-6 |
| M | 6.762e-7 | 1.127e-7 | 3.266e-6 | 6.676e-6 | 1.526e-5 |
| [合格上限](acceptance.json) | 1e-4 | 3e-5 | 3e-5 | 2e-4 | 絶対 1e-4、相対 1e-3 |

方向微分は 0.01、0.004、0.002 Å の 3 幅で上限 0.003 eV/Å。
拘束相対誤差 1e-5、NVE ドリフト 1e-3 eV/原子/ps。根拠は
[数値基準](docs/model.md#数値基準)。実機結果に応じた緩和は行わない。

## 制限と保留

- **ビルド失敗**　上記の CPU、SM120、ytworks 版の検証対象で失敗なし。
  承認版の GPU 数値検証は LJPME の差で停止。速度判定は未実行。

- **未実装の範囲**　利用元固有の起動コードの再現は、現行実行ログとコードが未入手のため保留。
  現在の比較器は ASE と LangevinMiddle に対応する。これ以外の現行経路は別途照合が必要。
- **未検証**　許諾済み重みの構成・定数、実系での一致、公式 GPU 比較 A の実行環境、
  修正版 CUDA、ピーク VRAM、長時間の物理量、速度。GPU 試験の収集は実行結果に含めない。
- **計算量とメモリ**　[静的見積もり](docs/layout.md) では、N=500、E=50,000、
  チャンク上限 4,096 の UMA-M の作業配列は約 475 MiB。回転と索引の追加領域は別枠。再計算により
  行列積は有効辺だけでも 1 回の力評価あたり約 21.84 TFLOP になる。
  L2 常駐とピーク VRAM は未検証。通常セルの候補と辺には別に 44N² B を確保する。
  大系や小さな周期セルではこの領域が大きくなる。32 ビット上限超過と必須領域の確保失敗は明示エラー。
- **同期と再計算**　Graph なしの対照経路は評価ごとに辺数を読み出す。
  Graph 有効時もエネルギー要求時、明示的な診断、初期化と再確保には待ち合わせがあり得る。
  `getHostSyncCount` は評価中の明示的なストリーム同期のみを数える。
  明示的な診断の待機は定常計測区間の外に置く。
- **適用範囲**　周期 MM と明示的な非周期 UMA の組合せは原子ごとの折り返しを避けるため拒否。
  元素のないサイトは質量ゼロの MM 仮想サイトのみ許可。置換できない項と条件は
  [対応表](docs/cupotential.md#変換と再現性)のとおり。XML 復元時は同じパスとハッシュのモデルが必要。

## 明示承認後の手動手順と所要時間

この時点で停止する。PR、CI、経過時間、自己レビューから承認を推定しない。
オーナーがこのチャットで対象版の通過と GPU 実行を明示した後だけ、RTX PRO 6000
Blackwell 1 枚で [実行環境と承認確認](docs/gpu-tests.md) を準備する。
[比較用の入力](docs/benchmark.md)を固定し、まず公式参照と問題のあった LJPME を確認する。
合格後に全件検収に進む。

```sh
NETERO_GPU_FIXTURE="$PWD/build/dimer/s/model.numa" \
 NETERO_GPU_REFERENCE="$PWD/build/dimer/s/dimer.npz" python -m pytest -xv \
 tests/gpu/test_native_gpu.py::test_official_ef 'tests/cupo/test_gpu.py::test_nonbonded[LJPME]'
NETERO_GPU_FIXTURE="$PWD/build/dimer/s/model.numa" \
 NETERO_GPU_REFERENCE="$PWD/build/dimer/s/dimer.npz" make test-gpu MODEL=uma-s-1p2p1
NETERO_GPU_FIXTURE="$PWD/build/dimer/m/model.numa" \
 NETERO_GPU_REFERENCE="$PWD/build/dimer/m/dimer.npz" make test-gpu MODEL=uma-m-1p1
```

両モデルの検収合格後に [溶媒中の低分子とタンパク質複合体の比較手順](docs/solvated.md)
で各モデルの `ligand.json` と `complex.json` を計測する。
初回は S の 43 件で 580 秒、M の追加 4 件で 663 秒を要した。これには CPU 照合も含む。
全件検収と Compute Sanitizer 4 種用に両モデルで暫定 2〜12 時間を見込む。
Sanitizer は未計測で、特に racecheck で延び得る。A–D 一組は予熱込みで
4 × 5 × 1,116 ステップ。平均 10 ms/step と仮定すると約 223 秒、
100 ms/step なら約 37 分に各回の起動、コンパイル、検算時間が加わる。
[別実行のプロファイル](docs/benchmark.md#オーナー承認後の別計測) は構成ごとに暫定 15〜90 分。
計測値を得てから見積もりを更新する。実系の同一条件での判定まで 100 倍の達成は宣言しない。
