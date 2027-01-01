# 水二量体の Reference MD

リポジトリ直下から、Python 3.12、OpenMM 8.6.1 とビルド済みの
`openmm-uma` wheel を入れた専用環境で実行する。混合系には
[OpenMM-ML 1.9](https://github.com/openmm/openmm-ml/tree/1.9) も必要。
入力の `examples/water.pdb` は 4 nm の立方体に水分子を 3 個含む。
全系例は中央の水を除いた非周期の二量体で、混合系例は先頭と末尾の
水を UMA、中央の水を TIP3P で扱う。

```sh
mkdir -p build/examples
python -m tools.uma.fixture --model uma-s-1p2p1 --tiny \
  --z 8,1,1,8,1,1 --task omol --charge 0 --spin 1 --out build/examples/water.numa
python examples/simulation.py build/examples/water.numa --mode full
python examples/simulation.py build/examples/water.numa --mode mixed
```

どちらも既定で CPU の Reference を明示し、他のプラットフォームを
ロードせず、0.1 fs で 3 ステップ進めてエネルギーを表示する。
`--model uma-m-1p1` も同じ手順で確認できる。
`--tiny` は小さな固定乱数モデルで、物性や性能の評価には使えない。
実モデルは変換ツールで同じ原子順、電荷、多重度、タスクを指定する。

## 利用コードへの組み込み

```python
from openmm_uma import MLPotential

potential = MLPotential("uma", checkpoint="build/examples/water.numa")
info = potential.createMixedSystem(
    topology, mm_system, [0, 1, 2, 6, 7, 8], task="omol", charge=0, spin=1,
    forceGroup=5, mlLongRange=False, mm_backend="openmm", returnInfo=True,
)
```

`info["system"]` と `info["topology"]` を Simulation に渡す。
`returnInfo=False` なら System のみを返す。共有結合の境界では
`info["oldToNew"]` で座標を並べ、新設したリンク水素の仮想サイトに
仮の座標を追加し、`context.computeVirtualSites()` を呼ぶ。変換時の
原子順にもリンク水素を末尾に含める。機械的埋め込みは OpenMM-ML
の規則に従う。周期系の `mlLongRange` は明示する。False は MM の
周期像間の静電相互作用を残し、True は ML 領域の PME 寄与を差し引く。
True とリンク原子の併用時は PME 差し引き用の内側の System にも同数の
中性粒子を補う。既定では ML 内の拘束を除去する。
`removeConstraints=False` は元の拘束を残す。

外部登録名は `openmmml.MLPotential("netero-uma", checkpoint=...)`。
既存の `ase` は変更しない。XML を復元するプロセスでは最初に
`from openmm_uma import UmaForce` を実行し、保存時の絶対パスに
同じ SHA-256 のモデルを用意する。モデルは XML に埋め込まれない。

## オーナーが対象版の GPU 実行を明示承認した後のみ

CUDA wheel と固定した ytworks 版を導入し、手動の承認確認を経た環境で
次を実行する。標準の積分器と改造版積分器を別々に試し、末尾の
レポートで実際に置換した項と実行経路を確認する。独自の実行コードでは
承認確認後に `openmm_uma.load_cuda_plugin()` を一度呼んでから
CUDA Context を作る。

```sh
python examples/simulation.py build/examples/water.numa --platform CUDA --mode cupotential
python examples/simulation.py build/examples/water.numa --platform CUDA --mode cupotential --integrator cupotential
```
