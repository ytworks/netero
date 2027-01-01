# netero 初回オーナーレビュー

**オーナーレビュー待ち／GPU未使用**　[Draft PR #2](https://github.com/ytworks/netero/pull/2)

UMA-S と UMA-M の固定組成向け C++ 推論コア、SM120 用の順逆伝播、
OpenMM Force、Python API、任意の ytworks 連携、配布と比較手順を追加した。
今回の合格範囲は CPU とオフラインビルド。実重みでの同等性、CUDA の正しさ、
単一軌道の 100 倍はすべて未判定。承認に用いるのは資料も含めた PR の最終 HEAD。

- ベースは `5eb438d487520e3c512a4d22ebf222b280507ba8`。
  実装・試験の対象コミットは [80863a8](https://github.com/ytworks/netero/commit/80863a8babf1364692602e0f5969b1b308728fbd)。
  以降はレビュー資料と進捗記録。差分の確認には次を使う。

```sh
git diff --binary --no-ext-diff 5eb438d..80863a8 | shasum -a 256
# 8b1510932a15f949d106cd05877dae2cefca0c871c962857f154e4c2a4b55b01
```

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
| CUDA | [Toolkit 13.4.3](tools/toolkit.py)、[CUTLASS da5e086](https://github.com/NVIDIA/cutlass/tree/da5e086dab31d63815acafdac9a9c5893b1c69e2)。SM120 のみ、FP32 SIMT、cuBLASLt PEDANTIC と専用行列積。TF32、混合精度推論、fast-math 無効 |
| ytworks | 調査時 [main の e834025](https://github.com/ytworks/cuPotential/tree/e8340254313118a7b38d2ff3f33b7a36b12ed10e) は指定 SHA と同一。[同梱差分](patches/cupotential-sm120.patch) で自動列挙を除去し、ビルド条件と実行カウンターを追加。正規 libcupo 0.3.5、Python 3.12、タグ 1omm86 |

## 検収仕様と実装の対応

| 仕様 | 実装と元モデルの対応 | 確認方法と状態 |
| --- | --- | --- |
| A・B | [変換](tools/uma/convert.py) と [演算列](tools/uma/lower.py) が EMA、基底、テンソル全件、正規化と原子参照値を照合。組成・電荷・スピン・タスクに依存する MoLE を変換時に統合 | [変換試験](tests/uma/test_convert.py) と [公式 CPU 比較](tests/uma/official.sh) 合格。実ファイル未確認 |
| B | [近傍](src/core/engine.cpp)、[Wigner 回転と導関数](src/core/geometry.h)、[距離基底、SO(2)、ゲート、集約、残差、正規化、エネルギーと逆伝播](src/core/ops.h)。各層の実験室座標系で照合 | [ネイティブ試験](tests/native/test_native.py) 合格。並進、回転、置換、有限差分、連続フレーム、三斜晶、複数像、カットオフ、縮退した近傍殻、再計算を含む |
| B | [CUDA](src/cuda/engine.cu) と [探索](src/cuda/neighbors.cuh) は 0.6 Å の余白、全対とセル、宛先順に辺を圧縮。容量超過時は拡張と再評価。回転と読出し、逆回転と集約を融合。[行列積](src/cuda/dense.cuh) と内部 Graph の有無、保存と再計算を選択 | SM120 コンパイルとリンク合格。実行、数値、Graph 再生、メモリ、同期と性能は未検証 |
| A・C | [Force と XML](src/openmm/UmaForce.cpp)、[Reference](src/openmm/ReferenceKernel.cpp)、[CUDA](src/openmm/CudaKernel.cpp)、[配列変換](src/openmm/Adapter.cu)、[Python API](python/openmm_uma/api.py)。OpenMM の現在のストリームを使用。混合精度補正、再配置、パディングと 32.32 固定小数点加算に対応 | [接続試験](tests/openmm/test_plugin.py) で CPU の力、符号、単位、group、複数 Context、XML、再開、仮想サイト、例外、オフセット、PME 補正、拘束とセル復旧に合格。CUDA は未検証 |
| C | [ytworks の変換・出所照合](python/openmm_uma/cupotential.py)。ML/MM 分割後に一度だけ置換。Ewald を指定。対象がなければ停止。積分器は別選択 | [CPU 判定](tests/cupo/test_cpu.py)、[ソースビルド](tools/cupo/build.py) 合格。CCMA、全ステップと非結合の Graph は [実機試験](tests/cupo/test_gpu.py) 待ち |
| D・E | [承認前の拒否](python/openmm_uma/approval.py)、[入力固定](benchmarks/manifest.py)、[資格確認](benchmarks/validation.py)、[逐次計測](benchmarks/runner.py)、[集計](benchmarks/report.py)、[Nsight 解析](benchmarks/profile.py) | [異常系と判定](tests/test_protocol.py)、[模擬トレース](tests/test_profile.py)、試験収集は合格。実測なし |

計算コアの単位は Å、eV、eV/Å。OpenMM の座標に 10 を掛けて入力し、
エネルギーに 96.48533288249877、力にその 10 倍を掛ける。力は −∂E/∂r。
FP32 の積和順は MoLE 統合、回転、辺の集約と行列積で変わり得る。
原子順・組成・タスク・電荷・多重度の変更は古い変換物で受け付けない。

## 実行記録

2027-01-01、GPU を割り当てない環境で実施。ビルド・テストの入口は
[README](README.md)、詳細は [公式照合](docs/model.md) と [改造版](docs/cupotential.md)。

| コマンドまたは記録 | 結果 |
| --- | --- |
| `python -m tools.dependencies cpu`、`make build-cpu` | macOS arm64、Python 3.12.12、CMake 3.31.10、SWIG 4.5.1。C++ と wheel をビルドし、専用環境に導入。wheel SHA-256 は `160da4273b74fd46c8876db920c9ee22087f280674b52f4fe5ebed99ddec9e34` |
| `make test-cpu` | 28 件の標準ライブラリ試験、16 件の変換、8 件の計算コア、S・M 各 16 件の接続で計 84 件合格。スキップ 0。縮小構成で全系・部分系を各 3 ステップ |
| `make test-full-cpu` | NumPy 固定乱数、通常幅、再計算あり。3 ステップ後の全系・部分系のエネルギーは S で 80.486672・64.017934、M で 193.848456・177.266572 kJ/mol。動作確認用 |
| `make gpu-plan` | 31 件の [一意な ID と期待判定](docs/gpu-plan.json) を収集。[Linux Reference と収集結果の一致](https://github.com/ytworks/netero/actions/runs/53090580529) も確認。実行 0 件 |
| `make test-reference MODEL=...` 相当の [Linux 公式比較](https://github.com/ytworks/netero/actions/runs/53090580538) | 両モデル、各 2 規模の 4 ジョブ合格。通常幅の単量体、二量体、八量体、部分系の比較入力も生成 |
| `make build-offline` 相当の [SM120 ビルド](https://github.com/ytworks/netero/actions/runs/53090580546) | 33347b1 でコンパイル・リンク・readelf・cuobjdump 成功。libOpenMMUmaCUDA.so の SHA-256 は `e9e8da6d9834837ab775ed8cc66254e89026dbb8f43f82eee1071752079b9028` |
| `make build-cupo CUPO_SOURCE=build/cupo-source` 相当の [改造版ビルド](https://github.com/ytworks/netero/actions/runs/53090580564) | 33347b1 で検査と wheel 導入に合格。wheel SHA-256 は `e1e4d2e389fde04a819bab7561e2b43a8754d8093c0399e1b3c9919a37b05fb7`。再ビルド時はその回の provenance.json を使用 |

上の CI リンクは各実行時の記録。最終 HEAD の再検査は
[PR の Checks](https://github.com/ytworks/netero/pull/2/checks) で確認できる。
途中で発生した ASE 初期化と CUDA 静的ライブラリのリンク失敗は修正し、
再実行に合格した。継続中のビルド失敗はない。

### 公式 CPU との数値差

[原記録](tests/uma/cpu-results.json) は [b8c67a8 の計測](https://github.com/ytworks/netero/actions/runs/53089825836)。
公式クラスを同一構造・固定乱数重みで実行し、未統合の出力と C++ の出力を独立に照合。
通常幅の水、三斜晶、水二量体の FP32 で各列の最大値を示す。縮小版の FP64 も含め
12 比較および公式の乱数 seed を変えた再現性 2 件が合格した。

| モデル | ΔE 絶対値 (eV) | 原子当たり (eV) | 力 RMSE (eV/Å) | 力最大成分差 (eV/Å) | 層最大差 |
| --- | ---: | ---: | ---: | ---: | ---: |
| S | 5.20e-7 | 8.67e-8 | 3.04e-7 | 7.15e-7 | 6.20e-6 |
| M | 8.32e-7 | 1.39e-7 | 2.99e-6 | 6.91e-6 | 1.65e-5 |
| [合格上限](acceptance.json) | 1e-4 | 3e-5 | 3e-5 | 2e-4 | 絶対 1e-4、相対 1e-3 |

方向微分は 0.01、0.004、0.002 Å の 3 幅で上限 0.003 eV/Å。
拘束相対誤差 1e-5、NVE ドリフト 1e-3 eV/原子/ps。根拠は
[数値基準](docs/model.md#数値基準)。実機結果に応じた緩和は行わない。

## 制限と保留

- **未実装の範囲**　利用元固有の起動コードの再現は、現行実行ログとコードが未入手のため保留。
  現在の比較器は ASE と LangevinMiddle に対応する。これ以外の現行経路は別途照合が必要。
- **未検証**　許諾済み重みの構成・定数、実系での一致、実機用 Python 依存の組合せ、
  CUDA 全経路、VRAM、拘束と長時間の物理量、速度。GPU 試験の収集は実行結果に含めない。
- **性能上の注意**　通常の CUDA 評価も、容量超過と不正入力を判定するため近傍の管理情報を
  一度ホストに返し同期する。座標・力はデバイス上に残る。エネルギー要求時には結果の読出しがある。
  大系では辺の作業領域と回転微分のメモリ量、近傍上限付近の処理、カーネル起動数が要測定。
- **適用範囲**　周期 MM と明示的な非周期 UMA の組合せは原子ごとの折り返しを避けるため拒否。
  元素のないサイトは質量ゼロの MM 仮想サイトのみ許可。置換できない項と条件は
  [対応表](docs/cupotential.md#変換と再現性)のとおり。XML 復元時は同じパスとハッシュのモデルが必要。

## 明示承認後の手動手順と所要時間

この時点で停止する。PR、CI、経過時間、自己レビューから承認を推定しない。
オーナーがこのチャットで対象版の通過と GPU 実行を明示した後だけ、RTX PRO 6000
Blackwell 1 枚で [実行環境と承認確認](docs/gpu-tests.md) を準備する。
[比較用の入力](docs/benchmark.md)を固定してから次を実行する。

```sh
NETERO_GPU_FIXTURE="$PWD/build/dimer/s/dimer.numa" \
 NETERO_GPU_REFERENCE="$PWD/build/dimer/s/dimer.npz" make test-gpu MODEL=uma-s-1p2p1
NETERO_GPU_FIXTURE="$PWD/build/dimer/m/dimer.numa" \
 NETERO_GPU_REFERENCE="$PWD/build/dimer/m/dimer.npz" make test-gpu MODEL=uma-m-1p1
make bench-gpu MODEL=uma-s-1p2p1 MANIFEST=build/dimer/s/mixed.json RESULTS=build/timing/s/mixed/custom
make bench-gpu MODEL=uma-m-1p1 MANIFEST=build/dimer/m/mixed.json RESULTS=build/timing/m/mixed/custom
```

試験と Compute Sanitizer 4 種には両モデルで暫定 2〜12 時間を見込む。
実測前の作業枠で、特に racecheck で延び得る。A–D 一組は予熱込みで
4 × 5 × 1,116 ステップ。平均 10 ms/step と仮定すると約 223 秒、
100 ms/step なら約 37 分に各回の起動、コンパイル、検算時間が加わる。
[別実行のプロファイル](docs/benchmark.md#オーナー承認後の別計測) は構成ごとに暫定 15〜90 分。
計測値を得てから見積もりを更新する。実系の同一条件での判定まで 100 倍の達成は宣言しない。
