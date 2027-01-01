# ytworks cuPotential と UMA の併用

通常の OpenMM と Reference では cuPotential は任意依存です。標準の
`createMixedSystem(..., mm_backend="openmm")` はこのプラグインを読み込みません。
`mm_backend="cupotential"` は OpenMM-ML が分割と除外を終えた System に適用し、
Context を作る前に変換します。全系 UMA には置換対象がありません。

## レビュー前のビルド

対象は GPU 割当もドライバーもない Linux x86_64、Python 3.12 の新規環境です。
[ytworks 版のソース](https://github.com/ytworks/cuPotential/tree/e8340254313118a7b38d2ff3f33b7a36b12ed10e/plugins/openmm)
を指定コミットから一時ディレクトリに展開し、[差分](../patches/cupotential-sm120.patch)
を照合して適用します。作業中のチェックアウトは変更しません。
既定ランチャー `run_docker` と `run_test` は GPU を渡すため使用しません。

```sh
git clone https://github.com/ytworks/cuPotential.git build/cupo-source
python tools/cupo/build.py --source build/cupo-source --check-source
python -m unittest discover -s tests/cupo -v
python -m pip install cmake==3.31.10 swig==4.5.1 setuptools==80.9.0 wheel==0.45.1 packaging==25.0
python -m pip install --no-deps openmm==8.6.1 openmm-cuda-13==8.6.1
python tools/toolkit.py build/cuda
export CUDA_HOME="$PWD/build/cuda"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib:${LD_LIBRARY_PATH:-}"
python tools/cupo/build.py --source build/cupo-source --output build/cupo
python -m pip install --no-index --no-deps build/cupo/*-1omm86-*.whl
```

既存の CUDA Toolkit 13.4.3 がある場合はそのルートを `CUDA_HOME` に指定できます。
OpenMM を conda で準備した場合は同じ環境で `--openmm-prefix "$CONDA_PREFIX"`
を指定します。C++17、Git、GNU tar、binutils が必要です。上の手順はコンパイルと
静的検査用です。実行時には別途、同一の OpenMM 本体、CUDA プラットフォーム、
対応する CUDA ランタイム、cuFFT、NVRTC、nvJitLink、Python 実行依存が必要です。

- 正規の `libcupo` はフォーク付属の `fetch_cupo` で
  [v0.3.5 のリリース](https://github.com/NVIDIA/cuPotential/releases/tag/v0.3.5)
  から取得します。初回取得にはネットワークが必要です。事前取得した
  `SHA256SUMS` と同じリリースの `cupo-0.3.5+*.tar.gz` を置いたディレクトリを
  `--runtime-release` に渡すとローカルだけでビルドできます。プラグインは
  常に ytworks のソースから作ります。
- 差分は Python での OpenMM 自動ロードを除去し、ABI はリンク先の OpenMM コアで
  検査します。CMake 3.31.10 の CUDA コンパイラ ABI テストにはデバイス列挙があるため
  `CMAKE_CUDA_COMPILER_FORCED=ON` と `CMAKE_CUDA_ARCHITECTURES=120` を指定します。
  非結合カーネルの評価、Graph 捕捉、既存 Graph 再生のカウンタを Context ごとに公開します。
- 改造版の CUDA コンパイルは ytworks の `--use_fast_math --ftz=false` をこの順序で
  維持し、各翻訳単位のコマンドを検査します。この設定は MM 側だけに適用します。
  独自 UMA の正式経路は FP32 で、fast-math、TF32、半精度の自動選択を使いません。
- `build/cupo/provenance.json` に SHA、差分ハッシュ、wheel と各ライブラリの
  SHA-256、ELF の依存先、SM120 と CUDA 演算フラグの検査結果を保存します。作成した wheel、ランタイム、
  重みはリポジトリに追加しません。オフラインの合格範囲はコンパイル、リンク、
  静的検査、パッケージ内容までです。

## 変換と再現性

| 元の条件 | 処理 |
| --- | --- |
| PME、誤差 5e-4、対応する自動メッシュ | Ewald 分割を明示。分散補正は OpenMM と同じグローバル既定値を使用 |
| LJPME、誤差 5e-4、対応する静電メッシュ | 電荷と例外の電荷積を ytworks 版の PME に渡す。Lennard-Jones の斥力・分散を元の格子設定で OpenMM に残す。電荷項とそのオフセットがすべてゼロなら置換しない |
| 直接空間が無効、逆空間が別 group、非周期の例外を含む場合 | 標準 Force を維持。二重加算と逆空間の最小像規則の差を回避 |
| CustomNonbondedForce | CutoffPeriodic で対応する式を変換。相互作用グループ、表、計算値、エネルギーパラメータ微分は標準側で維持 |
| その他の Force | Force オブジェクトを維持。改造版は併用時に対応する結合、角、周期ねじれの CUDA カーネルもまとめて実行できるため、`CUPO_PLUGIN_BONDED` の設定を記録 |

`system.cupotential_report` に変更した Force の旧・新インデックスと維持理由を記録します。
LJPME の行は `new_index` が ytworks 版、`lj_index` が標準 OpenMM の担当分です。
両方で元のグループ、除外、例外の周期条件を保ちます。電荷側では ε とその変化量を、
LJ 側では電荷・例外の電荷積とその変化量をゼロにします。パラメータ変更は
元のグローバルパラメータ名を通じて両方に適用します。

この分割は [承認版の実機検査](../OWNER_REVIEW.md#初回の実機検証と-ljpme-の修正) に基づきます。
ytworks 版は [両方の格子を共用](https://github.com/ytworks/cuPotential/blob/e8340254313118a7b38d2ff3f33b7a36b12ed10e/plugins/openmm/cpp/platforms/cuda/src/nonbonded/CudaNonbondedKernels.cu#L969-L986)します。
標準 OpenMM の分散格子を維持するため、LJPME では短距離の近傍走査が増える場合があります。
標準の NonbondedForce が残るため、MM 単独でも ytworks 版の全ステップ Graph の対象外です。
付属の明示溶媒 2 系はどちらも PME で、この分割の対象外です。

対象がゼロ件なら明示エラーです。標準と改造版の LangevinMiddle は
`create_integrator(..., backend="openmm")` または `backend="cupotential"` で
選びます。どちらも System 側の CMMotionRemover を維持し、改造版の内蔵重心除去を
無効化します。改造版は single / mixed 精度用です。初期セルを直方体にしてから
傾ける変更は改造版が拒否します。三斜晶系は最初からそのセルで初期化してください。

## 承認後の検収

オーナーが対象版を明示承認した後の手動検証だけで [GPU 試験](../tests/cupo/test_gpu.py)
を実行します。対象は RTX PRO 6000 Blackwell 1 枚です。入力
`NETERO_GPU_FIXTURE` は変換済み NETUMA02 のパスです。[使用例](../examples/simulation.py)
と同じ `omol`、原子番号 `8,1,1,8,1,1`、電荷 0、スピン多重度 1 を System に指定します。
計測外で `openmm_uma.cupotential.runtime_report(context)` を呼び、実モジュール、
ロードされた共有ライブラリ、Force・積分器の型、Graph 回数を記録します。
実際に非結合力を評価していない Context は失敗します。

- [改造版 CCMA 試験](https://github.com/ytworks/cuPotential/blob/e8340254313118a7b38d2ff3f33b7a36b12ed10e/plugins/openmm/tests/test_ccma.py)
  の判定を採用します。拘束は各結合で相対 1e-5、復旧試験で 1e-6。
  single 精度では各端点の丸め半単位を加算します。適格な単独 MM は
  CCMA 1,024 件まで全ステップ再生と復旧後一致、1,025 件では全ステップ捕捉ゼロと
  数値一致を要求します。SETTLE / SHAKE、AllBonds、HAngles、両バロスタットも検査します。
- [改造版の精度試験](https://github.com/ytworks/cuPotential/blob/e8340254313118a7b38d2ff3f33b7a36b12ed10e/plugins/openmm/tests/test_plugin_vs_stock.py)
  に合わせ、MM 置換の相対エネルギー差を 1e-4、力の相対成分 RMSE を 1e-3 以下とします。
  ゼロ近傍での分母の下限はそれぞれ 1 kJ/mol と 1 kJ/(mol·nm) です。
  [共通基準](../acceptance.json)に従い、併用時はグループ 5 の UMA を Reference、
  残りの MM と合計を標準 CUDA と同じ座標で比較します。初期と 112 ステップ後に
  分解和と全体の一致も確認します。
- UMA 併用時は全ステップ Graph の許可リスト外です。Graph 有効時は UMA 内部と
  改造版非結合の両方に再生実績を要求します。捕捉直後の初回起動は既存 Graph の
  再生回数に含めません。無効時も同じ座標で標準 MM と照合します。
