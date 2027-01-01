# OpenMM の実行例

水溶液中の小分子には `make example-cpu CASE=ligand`、同じ小分子とタンパク質の
複合体には `make example-cpu CASE=complex` を使う。どちらもリガンドの 27 原子を
UMA で扱う。[入力、文献、CPU 比較](../docs/solvated.md)を参照。

## 水二量体の Reference MD

リポジトリ直下から、Python 3.12、OpenMM 8.6.1 とビルド済みの
`openmm-uma` wheel を入れた専用環境で実行する。混合系には
[OpenMM-ML 1.9](https://github.com/openmm/openmm-ml/tree/1.9) も必要。
入力の `examples/water.pdb` は 4 nm の立方体に水分子を 3 個含む。
全系例は中央の水を除いた非周期の二量体で、混合系例は先頭と末尾の
水を UMA、中央の水を TIP3P で扱う。

```sh
mkdir -p build/examples
python -m tools.uma.fixture --model uma-s-1p2p1 --tiny \
  --out build/examples/water.numa
python examples/simulation.py build/examples/water.numa --mode full
python examples/simulation.py build/examples/water.numa --mode mixed
```

どちらも既定で CPU の Reference を明示し、他のプラットフォームを
ロードせず、0.1 fs で 3 ステップ進めてエネルギーを表示する。
`--model uma-m-1p1` も同じ手順で確認できる。
`--tiny` は小さな固定乱数モデルで、物性や性能の評価には使えない。
実モデルはチェックポイントごとに一度だけ [NETUMA02 に変換](../docs/model.md)する。
同じファイルを異なる原子系で共有でき、タスク・電荷・多重度と ML 原子順は
System ごとに指定する。旧ファイルや旧 XML は読み込めない。元の重みを
再変換して System と XML を作り直す。

## 利用コードへの組み込み

```python
from openmm_uma import MLPotential

potential = MLPotential("uma", checkpoint="build/examples/water.numa")
info = potential.createMixedSystem(
    topology, mm_system, [0, 1, 2, 6, 7, 8], task="omol", charge=0, spin=1,
    forceGroup=5, mlLongRange=False, mm_backend="openmm", returnInfo=True,
    geometry_cache_mib=256,
)
```

`info["system"]` と `info["topology"]` を Simulation に渡す。
`returnInfo=False` なら System のみを返す。共有結合の境界では
`info["oldToNew"]` で座標を並べ、新設したリンク水素の仮想サイトに
仮の座標を追加し、`context.computeVirtualSites()` を呼ぶ。追加したリンク水素は
ML 原子リストの末尾に自動的に含まれる。機械的埋め込みは OpenMM-ML
の規則に従う。周期系の `mlLongRange` は明示する。False は MM の
周期像間の静電相互作用を残し、True は ML 領域の PME 寄与を差し引く。
True とリンク原子の併用時は PME 差し引き用の内側の System にも同数の
中性粒子を補う。既定では ML 内の拘束を除去する。
`removeConstraints=False` は元の拘束を残す。

MM 領域の仮想サイトは `element=None` のまま入力できる。
Topology と System に同じ順序で含め、質量をゼロとし、ML 原子の選択範囲や
リンク結合の端点から除く。分割には Topology のコピーを使い、出力では
`oldToNew` に従って元素情報を元に戻す。サイトの電荷や位置の定義は MM に残る。
初期座標には既存の仮想サイトの行も含め、設定後に
`context.computeVirtualSites()` で位置を更新する。

外部登録名は `openmmml.MLPotential("netero-uma", checkpoint=...)`。
既存の `ase` は変更しない。OpenMM-ML の登録モデルを直接使う場合、
元素情報のない MM 仮想サイトを含む分割は
`openmm_uma.api.split_with_virtual_sites(model, topology, mm_system, ml_atoms, **options)`
で実行する。これは `returnInfo=True` を既定とする。登録名 `ase` で
`mlLongRange=True` とリンク原子を併用する場合は、分割直後に
`openmm_uma.ml.fix_link_pme(info["system"])` も呼ぶ。
XML を復元するプロセスでは最初に
`from openmm_uma import UmaForce` を実行し、保存時の絶対パスに
同じ SHA-256 のモデルを用意する。モデルは XML に埋め込まれない。

`createSystem()` と `createMixedSystem()` の既定は `backend="cublaslt"`、
`math_mode="fp32"`、`chunk_size=4096`。辺の処理単位には 512、1024、
2048、4096 を指定できる。Reference は FP32 専用。CUDA の cuBLASLt に限り
`math_mode="tf32"` も明示できるが、その測定は参考値で正式判定から外す。
水二量体と[明示溶媒](../docs/solvated.md)の両方で、`--backend`、`--math-mode`、
`--chunk-size`、`--geometry-cache-mib`、`--fs` を指定できる。刻みは fs 単位の
有限な正数で既定は 0.1。座標設定後に仮想サイトを更新してから速度を初期化する。
実行結果の行には精度、チャンク幅、追加容量の上限、刻みを表示する。

```sh
python examples/simulation.py build/examples/water.numa --mode mixed \
  --math-mode fp32 --geometry-cache-mib 0 --fs 0.1
make prepare-examples
python examples/solvated.py --case complex --checkpoint build/examples/water.numa \
  --math-mode fp32 --geometry-cache-mib 256 --fs 0.1
```

`createSystem()` と `createMixedSystem()` には追加の保存容量を
`geometry_cache_mib` で指定できる。0〜2,147,483,647 の整数を受け付け、
既定は Force と Context の組ごとに 256 MiB。XML v2 に保存し、
この設定を持たない既存の v2 は 256 MiB として復元する。同じ座標の評価内で
Wigner 回転と両向きの CSR を共有し、収まらないチャンクを再計算する。
0 でも実辺数が 1 チャンクに収まれば作業用の領域を共有する。
`NETERO_RECOMPUTE=1` を Context 作成前に指定すると毎回再計算する。
この上限の対象には通常の作業領域、近傍リスト、重みは含まれない。

`UmaForce` の `getGeometryCacheMiB()` は設定した上限を返す。
`getGeometryCacheBytes(context)` は実際の追加確保量をバイトで返す。
`getGeometryCachedChunks(context)`、`getGeometryBuildCount(context)`、
`getGeometryReuseCount(context)` は直近の評価の保存チャンク数、構築回数、
再利用回数を返す。`getFallbackCount(context)` と `getSeparateBiasCount(context)`
はそれぞれ専用積に切り替えた計画と cuBLASLt のバイアス別加算の計画の累計を返す。
計測区間の前後の差からは、初期化時に選択された計画数を確認できない。
CUDA 上の診断には同期待ちが発生し得るため、計測区間の外で取得する。

## オーナーが対象版の GPU 実行を明示承認した後のみ

CUDA wheel と固定した ytworks 版を導入し、手動の承認確認を経た環境で
次を実行する。標準の積分器と改造版積分器を別々に試し、末尾の
レポートで実際に置換した項と実行経路を確認する。このリポジトリの実行例は
[手動検証と同じ承認確認](../docs/gpu-tests.md)を計算ライブラリの読み込み前に行う。
配布する wheel にリポジトリの承認確認は含まれず、Git や開発用の環境変数は不要。
CUDA 利用時には `openmm_uma.load_cuda_plugin()` を一度呼んでから Context を作る。

```sh
python examples/simulation.py build/examples/water.numa --platform CUDA --mode cupotential
python examples/simulation.py build/examples/water.numa --platform CUDA --mode cupotential --integrator cupotential
```
