# 明示溶媒中の 8W9 と TDRD3 複合体

同じ低分子 8W9 を水中とタンパク質に結合した状態で動かし、ML 原子数を固定して
周囲の MM 系の規模が 1 ステップの所要時間に与える影響を調べる。

| 例 | ML 領域 | MM 環境 | 周期セル |
| --- | --- | --- | --- |
| 8W9 水溶液 | 水素を含む 8W9 全 27 原子 | TIP3P 水 | 立方体 |
| 5YJ8 複合体の水溶液 | 同じ 8W9 全 27 原子 | TDRD3 の Tudor ドメイン、TIP3P 水と中和イオン | 菱形十二面体 |

[PDB 5YJ8](https://www.rcsb.org/structure/5YJ8) は単量体で、登録された 60 残基すべてに
座標がある。タンパク質を切り詰めずに小さな系を作れるため選んだ。
[化学成分辞書の 8W9](https://www.rcsb.org/ligand/8W9) に合わせ、両例で中性の
C₁₀H₁₃N₃O を使う。UMA の設定は `task="omol"`、`charge=0`、`spin=1`。
中性型は速度比較用の仮定で、生理的 pH や結合部位でのプロトン化状態は未確認。

## 最短の実行手順

[CPU 版の導入](../README.md#最初の-cpu-実行)を `make build-cpu` まで済ませ、
リポジトリ直下で次を実行する。用意した入力は約 445 KiB。通常の実行では
ネットワーク、AmberTools、OpenFF を使わない。

```sh
make example-cpu CASE=ligand
make example-cpu CASE=complex
```

どちらも OpenMM の Reference で 3 ステップ進める。引数なしの重みは動作確認用の
縮小構成。UMA-M の縮小構成には `MODEL=uma-m-1p1` を指定する。
[変換済みの重み](model.md)があれば、同じコードで読み込める。

```sh
make example-cpu CASE=complex CHECKPOINT=/path/to/model.numa STEPS=3
```

刻みとキャッシュを指定する場合は、例えば `make example-cpu CASE=ligand FS=0.1 GEOMETRY_CACHE_MIB=0`
とする。直接起動するときは `--fs`、`--geometry-cache-mib`、`--math-mode` を使う。
サンプルの `--checkpoint` は変換済みの `.numa` を指す。Reference は FP32 専用。
両サンプルに共通の指定方法は [Python API と実行例](../examples/README.md)を参照。

| 入力 | タンパク質原子 | リガンド原子 | 水分子 | Na⁺ | 合計原子 | 最短格子ベクトル | 溶質の周期像間隔の下限 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ligand` | 0 | 27 | 232 | 0 | 723 | 2.00 nm | 1.072 nm |
| `complex` | 972 | 27 | 2,652 | 4 | 8,959 | 5.18 nm | 1.041 nm |

下限は最小化後の初期構造で、最短格子ベクトルの長さから水素を含む溶質の最大原子間距離を
引いた値を切り捨てた。軌道全体の下限は保証しない。両系は同じ結晶中のリガンドから
出発し、それぞれの環境で MM 最小化したため、初期配座にはわずかな差がある。

## リガンドだけを ML 領域にする理由

非共有結合性リガンドの分子内相互作用を UMA で扱い、タンパク質や水との
静電相互作用と Lennard-Jones 相互作用は MM で計算する。これを機械的埋め込みと呼ぶ。
[Lahey と Rowley](https://doi.org/10.1039/C9SC06017K) はこの分割で溶液中と結合時の
リガンドの配座を調べた。[OpenMM 8 の速度比較](https://pmc.ncbi.nlm.nih.gov/articles/PMC10846090/)
も 53 原子のリガンド内部を ANI-2x に置き換え、環境との相互作用は Amber14 に固定した。
[Karwounopoulos ら](https://doi.org/10.1021/acs.jctc.4c01427) も 4 標的、108 件の相対結合自由エネルギー計算で
[OpenMM-ML の同じ分割](https://arxiv.org/html/2410.16818v1#S2.SS3)を用いた。

[リゾチームとカテコールの比較研究](https://doi.org/10.1021/acs.jctc.6c00808) では、
周囲 3 Å 以内の残基の側鎖まで ML 領域を広げる方法や静電埋め込みも検討している。
今回は両例で同じ分子を比較でき、共有結合を切る必要がない分割を採用した。
この計測で評価するのは MD の速度であり、結合親和性や結合姿勢の精度は評価しない。

## 周期境界と二重計上の防止

[OpenMM-ML 1.9 の機械的埋め込み](https://github.com/openmm/openmm-ml/blob/1.9/openmmml/embeddings/mechanicalembedding.py)
で `mlLongRange=False` を指定する。リガンド内部の MM 結合項を除き、内部の全原子対を
電荷積と LJ の深さがゼロの周期的な例外に置き換える。リガンド各原子の部分電荷は保持し、
環境との静電相互作用と異なる周期像のリガンド間の長距離静電相互作用には MM の PME を使う。
ML 原子だけの PME を差し引く追加の力は作らない。

## 固定した物理条件

- タンパク質は Amber ff14SB、水とイオンは Amber14 TIP3P、8W9 は OpenFF Sage
  2.2.1 と AM1-BCC。MM の PME はカットオフ 0.9 nm、許容誤差 0.0005、
  格子自動設定。例外にも周期境界を適用する。
- MM では水を剛体とし、水素を含む結合を拘束する。分割時にリガンド内の拘束を除く。
  ML 領域は周期境界を使う。最短格子ベクトルからリガンドの直径を引いた距離が
  UMA のカットオフ 0.6 nm を上回るため、初期構造では他の像は ML の近傍に入らない。
- OpenMM の LangevinMiddle、300 K、摩擦係数 1/ps、刻み 0.1 fs、拘束許容値
  10⁻⁵、乱数シード 41。固定セルで全力を毎ステップ評価し、測定区間内の出力はない。
  短い刻みは固定乱数のモデルで行う動作確認用。平衡化や物性の推定には使わない。

## CPU で公式版と比較する

[CPU 専用ワークフロー](../.github/workflows/solvated.yml)と同じ Linux x86-64、
Python 3.12 の専用環境を使う。通常の CPU サンプルに加え、公式モデルの CPU 専用
PyTorch と FAIR-Chem が必要。ワークフローのインストール手順で用意する。
両モデルを順次実行する場合、元と変換後の重みの両方を保存する領域を確保する。

```sh
make bench-examples-cpu
# 1 組だけ別に計測する場合
make bench-examples-cpu MODELS=uma-s-1p2p1 CASES=complex BUILD=build/one-pair
```

1. [入力展開](../tools/solvated.py)で配布ファイルの SHA-256 を確認し、
   `build/solvated/{ligand,complex}/` に PDB、全精度の Å 座標、分割前の MM XML と
   メタデータを作る。PDB の CRYST1 は角度が丸められるため XML のセルを使用する。
2. [準備処理](../tools/benchmark_solvated.sh)が通常幅の固定乱数重みを作り、
   [変換後の対応と 2 系の原子順、電荷、LJ パラメータを検証](../benchmarks/prepare_solvated.py)する。
   `build/solvated-models/<model>/` に重みと入力マニフェストを保存する。
3. [計測処理](../benchmarks/solvated_cpu.py)が 1 論理 CPU に固定した別プロセスで
   A、B の順に 1 本ずつ MD を進める。A は FAIR-Chem の `single_point` を
   OpenMM-ML の ASE 経由で呼び、B はネイティブの UmaForce を使う。
   両方とも FP32 の UMA、OpenMM 8.6.1 Reference、標準 MM と積分器。
   A の初期速度を B にコピーし、初期座標・速度・セルを照合する。固定座標で
   ML、残りの MM、合計と加算性を[既存の閾値](../acceptance.json)で検査する。
4. 初期化、初期状態の検査と 2 ステップの予熱を除外し、連続 3 ステップずつ
   3 区間の壁時計時間を測る。各区間の ms/step の中央値から A/B と
   ns/day を求める。CPU の短時間比較のため、GPU 検収用の長さとは分けている。

`build/solvated-results/<model>/<case>/` に区間ごとの `samples.csv`、集計した
`result.csv` と `result.json`、実行環境 `environment.json`、初期状態と力の
`snapshot-A.npz` と `snapshot-B.npz` が残る。再計測時は別の `BUILD` を指定する。
MD の時間にモデル変換や読み込み時間は含めない。初期化時のメモリ消費を抑えるため、
計測用の ASE 計算器に限り、PythonForce が XML 向けにモデルを複製する処理を無効にした。
これにより A の PythonForce 自体は XML に保存できない。推論と微分には公式の処理を使う。
分割前 MM とネイティブの混合系の XML 保存には影響しない。

## CPU 実測結果

2027-01-01、[実装 7bbdcf3 の 4 ジョブ](https://github.com/ytworks/netero/actions/runs/53104807838)
で計測した。A は公式 FAIR-Chem と ASE、B は独自の CPU 検算版。両方で同じシード 41 の
通常幅の固定乱数重みを使用した。表の時間は 3 区間の中央値 ± 母標準偏差。
辺数は B の最終力評価の有向辺数。A/B は所要時間の中央値の比で、1 を超えれば B が速い。

| モデルと系 | 辺数 | A ms/step | B ms/step | A/B | A ns/day | B ns/day |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [S・水溶液](https://github.com/ytworks/netero/actions/runs/53104807838/job/164445508025) | 538 | 431.2 ± 4.5 | 4,173.6 ± 82.7 | 0.103 | 0.02004 | 0.00207 |
| [S・複合体](https://github.com/ytworks/netero/actions/runs/53104807838/job/164445508347) | 546 | 641.2 ± 13.7 | 3,823.2 ± 44.0 | 0.168 | 0.01347 | 0.00226 |
| [M・水溶液](https://github.com/ytworks/netero/actions/runs/53104807838/job/164445508376) | 538 | 3,127.2 ± 55.8 | 36,120.9 ± 384.2 | 0.087 | 0.00276 | 0.00024 |
| [M・複合体](https://github.com/ytworks/netero/actions/runs/53104807838/job/164445508324) | 546 | 3,974.9 ± 20.3 | 66,394.4 ± 2.2 | 0.060 | 0.00217 | 0.00013 |

**CPU では全条件で A が速かった。** B の所要時間は A の 5.96〜16.70 倍だった。
検算用の B は [3 重ループの行列積](../src/core/engine.cpp#L132)を
[`-fno-fast-math`](../CMakeLists.txt#L11) でコンパイルし、
[逆伝播時に辺の中間値を再計算](../src/core/network.h#L115)してメモリを節約する。
A の PyTorch は 1 スレッドでも最適化済みの行列演算を利用できるが、今回の測定では
ライブラリや命令セットごとの速度差は切り分けていない。
UMA-M のピーク RSS は A の約 11,189 MiB に対し B は 544〜584 MiB（約 1/19）で、
高速化の主な対象は cuBLASLt と CUDA Graph を使う SM120 向けの CUDA 経路である。

各行の A・B は同じ論理 CPU で実行した。行ごとに異なるランナーで、上から
Xeon 6973P-C、EPYC 9V45、EPYC 9V45、EPYC 9V74 を使用した。
例えば S の B で複合体の方が短時間だったことから、系を大きくすると速くなるとは結論できない。
GPU の速度や本番の実重みによる速度は未確認。

4 条件すべてが初期スナップショットの精度基準を満たした。ML 寄与の誤差の最大値を示す。

| 指標 | 4 条件中の最大値 | 上限 |
| --- | ---: | ---: |
| エネルギー絶対差 | 2.972 × 10⁻⁶ eV | 1 × 10⁻⁴ eV |
| 原子当たり絶対差 | 1.101 × 10⁻⁷ eV | 3 × 10⁻⁵ eV |
| 力の成分 RMSE | 7.073 × 10⁻⁶ eV/Å | 3 × 10⁻⁵ eV/Å |
| 力の最大成分差 | 2.312 × 10⁻⁵ eV/Å | 2 × 10⁻⁴ eV/Å |

[区間ごとの生データと集計 CSV](../benchmarks/results/solvated-cpu.csv) と
[初期状態のハッシュ、実行環境、数値差を含む JSON](../benchmarks/results/solvated-cpu.json)
に保存した。各モデルの元と変換後の重みは、それぞれ 2 系で SHA-256 が一致した。
各系の PDB、全精度座標、MM XML、メタデータのハッシュも両モデルとローカルで一致した。

[初回の計測](https://github.com/ytworks/netero/actions/runs/53104209539)では
M の水溶液ジョブが中断した。原因を確定できなかったため、初期化時の重みの複製を避けて
4 条件とも取り直した。表には再計測分だけを用いた。

### レビュー修正後の CPU 再計測

[実装 5b846f9 の 4 ジョブ](https://github.com/ytworks/netero/actions/runs/53109512816)
で上と同じ入力、固定乱数重み、FP32、0.1 fs、予熱 2 歩、3 歩 × 3 区間を使った。
元重み、変換済み重み、系の入力、条件マニフェストの SHA-256 は前回と一致した。

| モデルと系 | 辺数 | A ms/step | B ms/step | A/B | A ns/day | B ns/day |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [S・水溶液](https://github.com/ytworks/netero/actions/runs/53109512816/job/164460085145) | 538 | 497.2 ± 0.9 | 8,785.7 ± 1.5 | 0.057 | 0.01738 | 0.00098 |
| [S・複合体](https://github.com/ytworks/netero/actions/runs/53109512816/job/164460085328) | 546 | 714.9 ± 0.6 | 4,750.2 ± 7.6 | 0.151 | 0.01209 | 0.00182 |
| [M・水溶液](https://github.com/ytworks/netero/actions/runs/53109512816/job/164460085425) | 538 | 4,050.3 ± 6.6 | 76,104.7 ± 10.8 | 0.053 | 0.00213 | 0.00011 |
| [M・複合体](https://github.com/ytworks/netero/actions/runs/53109512816/job/164460085386) | 546 | 3,425.7 ± 71.4 | 37,274.7 ± 486.4 | 0.092 | 0.00252 | 0.00023 |

4 条件とも精度基準を満たした。ML 誤差の 4 指標の最大値は前回と一致した。
各ジョブ内で初期座標・速度・セルが A と B で一致し、B の所要時間は A の 6.64〜18.79 倍だった。
前回とは CPU が異なり、S の複合体と M の水溶液では初期状態のハッシュも前回と異なる。
速度比は各行の中でのみ求めた。[再計測 CSV](../benchmarks/results/solvated-review.csv)
に CPU 機種、区間ごとの時間、ピーク RSS、精度、ハッシュを記録した。

## 実重みと参照表で条件を固定する

以下は [Linux の CPU 比較環境](model.md)で行う UMA-M の例。
信頼できる配布元で確認した元ファイルのハッシュを `SHA256` に設定する。
許諾済みの `uma-m-1p1.pt` と 2 つの参照表は `build/real/uma-m/` に置く。
表を使わずに変換したモデルでは、すべてのコマンドから該当する参照表の引数を外す。

```bash
set -e
make prepare-examples
dir=build/real/uma-m
pair=(--checkpoint "$dir/uma-m-1p1.pt" --sha256 "${SHA256:?Set the trusted checkpoint digest}"
      --atom-refs "$dir/iso_atom_elem_refs.yaml" --form-refs "$dir/form_elem_refs.yaml")
python -m tools.uma.convert "${pair[@]}" --model uma-m-1p1 --out "$dir/uma-m-1p1.numa"
python -m tools.uma.reference "${pair[@]}" --system tests/uma/dimer.json --out "$dir/dimer.npz"
python -m tools.uma.compare --model "$dir/uma-m-1p1.numa" --reference "$dir/dimer.npz"
python -m benchmarks.prepare_solvated --inputs build/solvated --model-dir "$dir" \
  --checkpoint uma-m-1p1.pt --converted uma-m-1p1.numa \
  --atom-refs iso_atom_elem_refs.yaml --form-refs form_elem_refs.yaml \
  --fs 1.0 --out "$dir/1fs"
```

`prepare_solvated` の `--checkpoint` は公式の元重み（既定 `fixture.pt`）、
`--converted` は NETUMA02（既定 `model.numa`）。変換時に生成した同名の
`.numa.json` を隣に置く。重みと表の相対パスは `--model-dir` を基準に解決し、
絶対パスも受け付ける。`--inputs` と `--out` の相対パスは実行ディレクトリが基準。
表は変換時と同じファイル名・用途で指定する。2 つの表が同名の場合や、
変換時とファイル名・SHA-256 の組が異なる場合は停止する。
新規の変換では `reference_roles` に表の用途も保存し、引数の取り違えを検出する。
従来の変換済みモデルでは用途を復元できないため、ファイル名とハッシュだけを照合する。

両系を検証してから `ligand.json` と `complex.json` を出力する。両系と A〜D は
同じ刻みを使い、ns/day は 86.4 × 刻み（fs）÷ ms/step で算出する。
`--fs 1.0` は指定例で、実重みでの安定性は未確認。既定は 0.1 fs のままである。
刻みを変えた測定は別の出力先に保存し、異なる刻みの間で高速化率を求めない。
実重みでもこれらは代表系である。短時間の CPU 比較は次のように実行できる。

```sh
python -m benchmarks.solvated_cpu --manifest build/real/uma-m/1fs/complex.json \
  --out build/real/uma-m/1fs/cpu-complex
```

## 承認後の GPU 比較への接続

[手動の実機検証](gpu-tests.md)を同じ重みとネイティブビルドで終えた場合に限り、
[比較手順](benchmark.md)で `mixed.json` の代わりに以下のマニフェストを使える。
[検証用の重みと二量体](../tests/uma/dimer.sh)を準備済みの例を示す。
次の入力準備だけは CPU で実行できる。

```sh
make prepare-examples
for size in s m; do
  python -m benchmarks.prepare_solvated --inputs build/solvated \
    --model-dir "build/dimer/$size" --out "build/dimer/$size"
done
```

オーナーの明示承認と実機検証に合格した後の手動コマンドは次のとおり。

```sh
for pair in 'uma-s-1p2p1 s' 'uma-m-1p1 m'; do
  set -- $pair
  for case in ligand complex; do
    make bench-gpu MODEL="$1" MANIFEST="build/dimer/$2/$case.json" \
      RESULTS="build/timing/$2/$case/fp32-cublaslt"
  done
done
```

実重みでは、同じ元重みと表から作った `dimer.npz` と変換モデルを使って
[検収](gpu-tests.md)をやり直す。固定乱数重みでの合格記録は流用できない。
以下もオーナーの明示承認後に限り、上の実重みの例に対応する機材・環境で実行する。

```sh
set -e
dir=build/real/uma-m
NETERO_GPU_FIXTURE="$PWD/$dir/uma-m-1p1.numa" NETERO_GPU_REFERENCE="$PWD/$dir/dimer.npz" \
  make test-gpu MODEL=uma-m-1p1 OUT="$dir/validation"
for case in ligand complex; do
  make bench-gpu MODEL=uma-m-1p1 OUT="$dir/validation" MANIFEST="$dir/1fs/$case.json" \
    RESULTS="$dir/1fs/timing/$case"
done
```

A・B に加えて C は ytworks 版の MM、D は同版の MM と積分器。予熱 100 ステップ以上、
1,000 ステップ × 5 回で比較する。D は積分条件の同等性を確認するまで参考値とする。
両例とも代表系で、本番比 100 倍の判定には使わない。
MD を単独で試す場合は [実行例](../examples/solvated.py) に `--platform CUDA` を指定し、
必要に応じて `--mm-backend cupotential`、`--integrator cupotential` を加える。

## 入力の出所と再生成

[入力履歴](../examples/data/5yj8/sources.json)に wwPDB ファイルのハッシュを記録した。
5YJ8 の鎖 A のタンパク質と 8W9 の残基 701 を残し、代替位置は A を採用した。
結晶水と硫酸イオンは除いた。タンパク質は pH 7 の設定で水素を追加した。
8W9 の重原子座標は結晶構造、結合と水素名は CCD から取得した。RDKit で水素を補い、
その配座を AmberTools の AM1-BCC の入力に使用した。それぞれ溶媒を追加して中和し、
分割前の MM で最大 40 回の最小化を行った。

8W9 の力場 XML は [OpenFF Sage](https://github.com/openforcefield/openff-forcefields)
のパラメータを 8W9 に割り当て、原子名と型名を整理したもの。
Copyright © 2016 Open Forcefield Group, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。
構造は [wwPDB](https://www.wwpdb.org/about/usage-policies) の公開データに由来する。

任意の再生成には macOS arm64 で使った
[専用環境](../tools/solvated-osx-arm64.lock)を利用できる。計測にはリポジトリの
固定入力を使う。依存ロックから新規に作った環境でも 6 ファイルのバイト一致を確認した。
別環境で生成したデータはハッシュと内容を再確認する。

```sh
mkdir -p build/regen/src
curl -fsSL https://files.rcsb.org/download/5YJ8.pdb -o build/regen/src/5YJ8.pdb
curl -fsSL https://files.rcsb.org/ligands/download/8W9.cif -o build/regen/src/8W9.cif
export CONDA_OVERRIDE_CUDA=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
micromamba create -y -p "$PWD/build/regen/env" -f tools/solvated-osx-arm64.lock
micromamba run -p "$PWD/build/regen/env" python -m tools.rebuild_solvated \
  --src build/regen/src --out build/regen/5yj8
diff -rq examples/data/5yj8 build/regen/5yj8
```
