# PR #2 オーナー再レビュー

**オーナーレビュー待ち／GPU未使用**　[Draft PR #2](https://github.com/ytworks/netero/pull/2)

[初回レビュー](https://github.com/ytworks/netero/pull/2#issuecomment-8273786527) と
[改善案](https://github.com/ytworks/netero/pull/2#issuecomment-8273976546) を反映した。
[最後の指示](https://github.com/ytworks/netero/pull/2#issuecomment-8273998597) に従い、
途中の実機測定も行っていない。精度を合否条件とし、100 倍は単一軌道での目標とする。
正式な UMA 推論は FP32。明示的な TF32 は別測定に限る。

- PR 全体のベースは `5eb438d487520e3c512a4d22ebf222b280507ba8`。
  再レビューの比較元は `32e4199`、実装とテストの対象は
  [e7a61a8](https://github.com/ytworks/netero/commit/e7a61a8e4d853d5cc7b599a15024cf4fc897dddc)。
  後続コミットは検証記録と資料。承認対象はそれらを含む PR の最終 HEAD。
- 旧ドラフトのモデルと XML は非互換。元チェックポイントから `NETUMA02` を
  一度生成し、System XML を作り直す。[変換手順と全層の対応](docs/model.md)を参照。

```sh
git diff --binary --no-ext-diff 32e4199..e7a61a8 | shasum -a 256
# 005c2b7d8e2e5d094a386a2cac9c643cd4f2b29c4f76f9c46ba18d69b3fad5bc
```

## レビューで確認してほしい変更

| 指摘 | 対応と確認箇所 |
| --- | --- |
| ML と MM の誤差が混ざっていた | [スナップショット判定](benchmarks/accuracy.py) で ML、残余 MM、合計、加算性を個別評価。B の全系も A に対する絶対基準で確認。C・D の MM と合計は標準 MM に対しエネルギー相対 1e-4、力の相対 RMSE 1e-3。分母下限は各 1 kJ/mol、1 kJ/(mol·nm) |
| 承認確認が配布 API に混入 | [手動実行の確認](tools/approval.py) を検証、計測、実行例の入口に分離。インストール済み wheel に開発用の確認コードが混入すると検査で停止 |
| 系ごとに変換が必要 | [未統合の重み](tools/uma/lower.py) はモデルごとに 1 ファイル。[C++](src/core/model.cpp) で初期化時に統合。学習用の設定と独立した補助ヘッドは監査後に限定して受理。未知の計算は拒否 |
| 中間配列と逆伝播の競合 | [専用の実行順](src/core/network.h) に置換。回転と距離重み、正規化と条件加算、逆回転と集約を融合。実部と虚部を直接使用。SO(3) は次数別重みのグループ積。辺ごとに 3 成分へ還元後、両向きの CSR で原子へ加算。OpenMM 本体の固定小数点バッファへの加算は原子的に行う |
| 行列積と精度 | [既定の cuBLASLt](src/cuda/dense.cuh) は記録前に候補を選び、32 MiB を共有。バイアスをエピローグに含める。CUTLASS は形状と領域を検査し、端数や非対応の FP32 形状は専用積に切り替える。代替形状数を記録。明示 TF32 に対応する候補がなければ停止 |
| 近傍と同期 | [探索](src/cuda/neighbors.cuh) は通常セルで 27 ビン、複数像は別経路。高配位では順位を並列選択し、閾値を 2 パスで共有。[Graph](src/cuda/graph.cuh) 内で IF 再構築、CUB 並列スキャン、WHILE チャンク処理。力だけの通常再生時はホストへ辺数を返さない設計 |
| 再確保失敗と孤立原子 | [CUDA 実行部](src/cuda/engine.cu) は新規バッファ一式の確保後に入れ替え、旧 Graph を破棄。単原子参照への切り替え時に辺数をリセット |
| 改造版のビルド条件 | [ytworks 用差分](patches/cupotential-sm120.patch) から演算フラグ変更を除去。`--use_fast_math` と `--ftz=false` を ytworks 側だけで維持 |

## 比較するもの

リポジトリには実運用コード、現行の比較ログ、実系と許諾済み重みがなかった。
[配布モデル](https://huggingface.co/facebook/UMA#model-checkpoints)から
S は `uma-s-1p2p1`、M は `uma-m-1p1` を選んだ。
[構成の根拠と各層の対応](docs/model.md)を確認してほしい。学習済み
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
| B | [CUDA](src/cuda/engine.cu) と [探索](src/cuda/neighbors.cuh) は 0.6 Å の余白、全対とセル、宛先順に辺を圧縮。容量上限が増えるセル変更は評価前に拡張。回転と読出し、逆回転と集約を融合。[行列積](src/cuda/dense.cuh) と内部 Graph の有無、チャンク幅、回転の再計算を選択 | SM120 コンパイルとリンク合格。実行、数値、Graph 再生、メモリ、同期と性能は未検証 |
| A・C | [Force と XML](src/openmm/UmaForce.cpp)、[Reference](src/openmm/ReferenceKernel.cpp)、[CUDA](src/openmm/CudaKernel.cpp)、[配列変換](src/openmm/Adapter.cu)、[Python API](python/openmm_uma/api.py)。OpenMM の現在のストリームを使用。混合精度補正、再配置、パディングと 32.32 固定小数点加算に対応 | [接続試験](tests/openmm/test_plugin.py) で CPU の力、符号、単位、group、複数 Context、XML、再開、仮想サイト、例外、オフセット、PME 補正、拘束とセル復旧に合格。CUDA は未検証 |
| C | [ytworks の変換・出所照合](python/openmm_uma/cupotential.py)。ML/MM 分割後に一度だけ置換。Ewald を指定。対象がなければ停止。積分器は別選択 | [CPU 判定](tests/cupo/test_cpu.py)、[ソースビルド](tools/cupo/build.py) 合格。CCMA、全ステップと非結合の Graph は [実機試験](tests/cupo/test_gpu.py) 待ち |
| D・E | [承認前の拒否](tools/approval.py)、[入力固定](benchmarks/manifest.py)、[資格確認](benchmarks/validation.py)、[逐次計測](benchmarks/runner.py)、[集計](benchmarks/report.py)、[Nsight 解析](benchmarks/profile.py) | [異常系と判定](tests/test_protocol.py)、[模擬トレース](tests/test_profile.py)、試験収集は合格。実測なし |

計算コアの単位は Å、eV、eV/Å。OpenMM の座標に 10 を掛けて入力し、
エネルギーに 96.48533288249877、力にその 10 倍を掛ける。力は −∂E/∂r。
FP32 の積和順は MoLE 統合、回転、辺の集約と行列積で変わり得る。
原子順・組成・タスク・電荷・多重度を変更する場合は同じモデルで Context を作り直す。

## 実行記録

2027-01-01、GPU を割り当てない環境で実施。ビルド・テストの入口は
[README](README.md)、詳細は [公式照合](docs/model.md) と [改造版](docs/cupotential.md)。

| コマンドまたは記録 | 結果 |
| --- | --- |
| `python -m tools.dependencies cpu`、`make build-cpu` | macOS arm64、Python 3.12.12、CMake 3.31.10、SWIG 4.5.1。C++ と wheel をビルドし、専用環境に導入。wheel SHA-256 は `737a030122c37577c28c72e25ddb3b6f4382bdeb8ae5d887dca49c8138875daf` |
| `make test-cpu` | 標準ライブラリ 52 件、変換 22 件、計算コア 12 件、S・M 各 19 件の接続で計 124 件合格。スキップ 0。縮小構成で全系・部分系を各 3 ステップ |
| `clang++ -O1 -fsanitize=address,undefined -fno-sanitize-recover=all` で構築した単体実行ファイル | 計算コア 12 件を再実行し全件合格。CPU でのメモリアクセスと未定義動作を検査 |
| `make test-full-cpu` | NumPy 固定乱数、通常幅。3 ステップ後の全系・部分系のエネルギーは S で 80.486694・64.017959、M で 193.848432・177.266600 kJ/mol。動作確認用 |
| `make gpu-plan` と pytest の収集 | [39 件の一意な ID と判定](docs/gpu-plan.json) を照合。[Linux Reference](https://github.com/ytworks/netero/actions/runs/53096345721) でも収集。GPU 実行 0 件 |
| `make test-reference MODEL=...` 相当の [Linux 公式比較](https://github.com/ytworks/netero/actions/runs/53096345738) | 両モデル、各 2 規模の 4 ジョブ。通常幅の単量体、二量体、八量体、部分系の比較入力も生成 |
| `make build-offline` 相当の [SM120 ビルド](https://github.com/ytworks/netero/actions/runs/53096345724) | コンパイル・リンク・readelf・cuobjdump 成功。libOpenMMUmaCUDA.so の SHA-256 は `17c17bc8de8045bcb82ca54fb0efe8bad85516c59d6328cf2f3cdfa211891d5a` |
| `make build-cupo CUPO_SOURCE=build/cupo-source` 相当の [改造版ビルド](https://github.com/ytworks/netero/actions/runs/53096345647) | ソース、差分、ビルド、wheel 導入の確認に合格。wheel SHA-256 は `94f0fc81041feeff43d2cd1a14ec991a0ccf657d4dbe92a2aa85d2c53dfbf282` |

上の Linux ログとハッシュは `4bc5c3c` の記録。その後、単一チャンク内の
回転と並べ替えの再利用、B の全系検収、プロファイル分類と静的見積もりを更新した。
最終 HEAD の再検査は [PR の Checks](https://github.com/ytworks/netero/pull/2/checks) に残る。
実行時はそのビルド自身の `provenance.json` と照合する。

[SM120 の全 47 カーネル](docs/sm120-resources.tsv) で ptxas のスピル読み書きは 0 B。
以下の共有メモリは cuobjdump の報告値。回転には別に 144 B のスタックがある。
CUDA 13.4 の `double4` 非推奨警告がある。占有率や時間は測っていない。

| 処理 | レジスタ数 | 共有メモリ B |
| --- | ---: | ---: |
| Normalize / Balance | 38 / 39 | 各 1,040 |
| GatherRadial / Gate / Segments | 40 / 40 / 46 | 各 1,024 |
| GatherGrad / ScatterGrad / FeatureGrad | 63 / 40 / 40 | 各 1,040 |
| 回転 / 近傍順位選択 | 80 / 40 | 1,024 / 7,344 |
| 専用積の順 / 逆 | 56 / 48 | 各 9,536 |

### 公式 CPU との数値差

[原記録](tests/uma/cpu-results.json) は [4bc5c3c の計測](https://github.com/ytworks/netero/actions/runs/53096345738)。
公式クラスを同一構造・固定乱数重みで実行し、未統合の出力と C++ の出力を独立に照合。
通常幅の水、三斜晶、水二量体の FP32 で各列の最大値を示す。縮小版の FP64 も含め
18 比較および公式の乱数 seed を変えた再現性 2 件が合格した。

| モデル | ΔE 絶対値 (eV) | 原子当たり (eV) | 力 RMSE (eV/Å) | 力最大成分差 (eV/Å) | 層最大差 |
| --- | ---: | ---: | ---: | ---: | ---: |
| S | 3.899e-07 | 7.499e-08 | 2.382e-07 | 4.247e-07 | 5.484e-06 |
| M | 6.762e-07 | 1.127e-07 | 3.383e-06 | 7.331e-06 | 1.526e-05 |
| [合格上限](acceptance.json) | 1e-4 | 3e-5 | 3e-5 | 2e-4 | 絶対 1e-4、相対 1e-3 |

方向微分は 0.01、0.004、0.002 Å の 3 幅で上限 0.003 eV/Å。
拘束相対誤差 1e-5、NVE ドリフト 1e-3 eV/原子/ps。根拠は
[数値基準](docs/model.md#数値基準)。実機結果に応じた緩和は行わない。

## 制限と保留

- **未実装の範囲**　利用元固有の起動コードの再現は、現行実行ログとコードが未入手のため保留。
  現在の比較器は ASE と LangevinMiddle に対応する。これ以外の現行経路は別途照合が必要。
- **未検証**　許諾済み重みの構成・定数、実系での一致、実機用 Python 依存の組合せ、
  CUDA 全経路、VRAM、拘束と長時間の物理量、速度。GPU 試験の収集は実行結果に含めない。
- **計算量とメモリ**　[静的見積もり](docs/layout.md) では、N=500、E=50,000、
  チャンク上限 4,096 の UMA-M の作業配列は約 475 MiB。再計算により
  行列積は有効辺だけでも 1 回の力評価あたり約 21.84 TFLOP になる。
  L2 常駐とピーク VRAM は未検証。通常セルの候補と辺には別に 44N² B を確保する。
  大系や小さな周期セルではこの領域が大きくなる。32 ビット上限超過と OOM は明示エラー。
- **同期と再計算**　Graph なしの対照経路は評価ごとに辺数を読み出す。
  Graph 有効時もエネルギー要求時、明示的な診断、初期化と再確保には待ち合わせがあり得る。
  `getHostSyncCount` は評価中の明示的なストリーム同期のみを数える。
  1 チャンクに収まる場合は同じ評価内で回転と索引を共有し、
  `NETERO_RECOMPUTE=1` で毎層再計算する。座標の異なる評価間では共有しない。
- **適用範囲**　周期 MM と明示的な非周期 UMA の組合せは原子ごとの折り返しを避けるため拒否。
  元素のないサイトは質量ゼロの MM 仮想サイトのみ許可。置換できない項と条件は
  [対応表](docs/cupotential.md#変換と再現性)のとおり。XML 復元時は同じパスとハッシュのモデルが必要。

## 明示承認後の手動手順と所要時間

この時点で停止する。PR、CI、経過時間、自己レビューから承認を推定しない。
オーナーがこのチャットで対象版の通過と GPU 実行を明示した後だけ、RTX PRO 6000
Blackwell 1 枚で [実行環境と承認確認](docs/gpu-tests.md) を準備する。
[比較用の入力](docs/benchmark.md)を固定してから次を実行する。

```sh
NETERO_GPU_FIXTURE="$PWD/build/dimer/s/model.numa" \
 NETERO_GPU_REFERENCE="$PWD/build/dimer/s/dimer.npz" make test-gpu MODEL=uma-s-1p2p1
NETERO_GPU_FIXTURE="$PWD/build/dimer/m/model.numa" \
 NETERO_GPU_REFERENCE="$PWD/build/dimer/m/dimer.npz" make test-gpu MODEL=uma-m-1p1
make bench-gpu MODEL=uma-s-1p2p1 MANIFEST=build/dimer/s/mixed.json RESULTS=build/timing/s/mixed/fp32-cublaslt
make bench-gpu MODEL=uma-m-1p1 MANIFEST=build/dimer/m/mixed.json RESULTS=build/timing/m/mixed/fp32-cublaslt
```

試験と Compute Sanitizer 4 種には両モデルで暫定 2〜12 時間を見込む。
実測前の作業枠で、特に racecheck で延び得る。A–D 一組は予熱込みで
4 × 5 × 1,116 ステップ。平均 10 ms/step と仮定すると約 223 秒、
100 ms/step なら約 37 分に各回の起動、コンパイル、検算時間が加わる。
[別実行のプロファイル](docs/benchmark.md#オーナー承認後の別計測) は構成ごとに暫定 15〜90 分。
計測値を得てから見積もりを更新する。実系の同一条件での判定まで 100 倍の達成は宣言しない。
