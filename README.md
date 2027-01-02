# netero

UMA-S と UMA-M のエネルギーと力を OpenMM のネイティブ Force として計算する。
対象は `uma-s-1p2p1` と `uma-m-1p1`。チェックポイントごとに一度だけ変換し、
原子数や組成が違う系でも同じファイルを使う。Context の初期化時に組成、
タスク、電荷とスピン多重度に応じて MoLE を統合する。通常の
`Simulation.step()` で全系・部分系の軌道を進められる。

**旧ドラフトからの移行**　元のチェックポイントを [NETUMA02 に変換](docs/model.md)
し、System XML も再作成する。NETUMA01 と旧 XML は読み込めない。
正式な数値検収は FP32 で行う。明示的な TF32 は参考測定に限り、
単一軌道の 100 倍は性能目標とする。

**LJPME 修正版の再レビュー待ち。** 承認版 `dec5e3f` で固定乱数重みを使い、両モデルの GPU 出力を
公式の CPU 参照値と照合した。LJPME の自動格子で差が生じ、検収は未完了。
[オーナーレビュー資料](OWNER_REVIEW.md)に結果と修正内容を記載した。
修正版の実機検証は対象コミットの承認後に行う。実重み、実系、速度は未確認。

## 最初の CPU 実行

GPU のないマシンで Python 3.12、C++17 コンパイラ、Make を使う。
Linux は OpenSSL 開発ヘッダーも必要。作業用の仮想環境を新規に作り、
リポジトリ直下で次を実行する。ビルド先は `build/` で、既存環境には導入しない。

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-cpu.txt
python -m tools.dependencies cpu
make build-cpu
make test-cpu
make test-full-cpu
make gpu-plan
```

`make build-cpu` は単体検算用 C++ 実行ファイルと CPU wheel をビルドし、
その仮想環境に wheel をインストールする。`make test-cpu` は両モデルの縮小構成と
Reference MD を実行する。`make test-full-cpu` は通常の幅と層数で固定乱数重みを使い、
辺の中間値を再計算する。S と M のモデルファイルだけで合計約 6.3 GiB を使う。
どちらも開発試験用で、重みの再配布は含まない。
`make gpu-plan` は試験名と判定条件を JSON で出力する。

| 作業 | 手順 |
| --- | --- |
| 水溶液中の 8W9 と 5YJ8 複合体で試す | [小さな 2 系の実行と CPU 速度比較](docs/solvated.md) |
| 水二量体と溶媒で動かす、既存コードに組み込む | [例と Python API](examples/README.md) |
| 許諾済み重みの変換、公式 CPU 予測と各層の検算 | [モデル・数値基準](docs/model.md) |
| 辺のチャンク幅、計算量、作業メモリを比較する | [静的見積もりと算出根拠](docs/layout.md) |
| SM120 と ytworks 版のビルド | [下記のオフライン手順](#sm120-オフラインビルド) と [cuPotential](docs/cupotential.md) |
| 検収の対象と承認条件を読む | [GPU 試験](docs/gpu-tests.md) と [全 ID](docs/gpu-plan.json) |
| 入力を固定し速度と数値差を集計する | [比較手順](docs/benchmark.md) |

## SM120 オフラインビルド

GPU もドライバーもない Linux x86_64 で別の Python 3.12 仮想環境を使う。
ネットワークが必要な依存取得と、デバイスに触れないビルドを分ける。
通常の CPU 環境には CUDA のプラットフォームを入れない。

```sh
python3.12 -m venv build/offline-env
. build/offline-env/bin/activate
python -m pip install cmake==3.31.10 swig==4.5.1 ninja==1.13.2 scikit-build-core==1.2.1
python -m pip install --no-deps openmm==8.6.1 openmm-cuda-13==8.6.1
export CUDA_HOME="$PWD/build/cuda"
export CUTLASS_ROOT="$PWD/build/cutlass"
python tools/toolkit.py "$CUDA_HOME"
mkdir -p "$CUTLASS_ROOT"
curl -fsSL --retry 3 https://codeload.github.com/NVIDIA/cutlass/tar.gz/da5e086dab31d63815acafdac9a9c5893b1c69e2 \
  -o build/cutlass.tar.gz
tar -xzf build/cutlass.tar.gz -C "$CUTLASS_ROOT" --strip-components=1 --wildcards '*/include'
make build-offline
```

`tools/toolkit.py` は CUDA 13.4.3 の配布目録と各アーカイブの SHA-256 を照合する。
既に同じ Toolkit がある場合はそのルートを指定して取得を省く。CMake の CUDA
言語判定を使わず、nvcc に `compute_120` と `sm_120` を指定する。
`build/offline/` に CUDA を含む wheel、ソースとファイルのハッシュ、依存情報、
ptxas と cuobjdump を突き合わせた `resources.json` を残す。
ビルド専用の部分的 Toolkit は実行環境と区別する。
改造版を併用する場合は同じ OpenMM ABI で [ソースから作る](docs/cupotential.md)。

開発ルールは [CLAUDE.md](CLAUDE.md) と [AGENTS.md](AGENTS.md)、
計画と進捗は [PROGRESS.md](PROGRESS.md) を参照。
