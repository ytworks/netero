# UMA の変換と CPU 照合

[FAIR-Chem の対象コミット](https://github.com/facebookresearch/fairchem/tree/c08e91316ec1cf4ded774442c5518e7fa7635506/packages/fairchem-core)
の未統合モデルを独立した比較対象にします。実際の利用環境の計測条件 A は別途記録します。
[FAIR-Chem の推論設定](https://facebookresearch.github.io/fairchem/ase-calculator/)
では `md` は TF32 で、`md_high_precision` と共に指定コミットの Nitro が必要です。
[対応機種](https://github.com/facebookresearch/fairchem/blob/c08e91316ec1cf4ded774442c5518e7fa7635506/packages/fairchem-core/src/fairchem/core/models/uma/uma_nitro/__init__.py#L52-L66)
に SM120 はありません。旧 Nitro は import 時に GPU を調べるため CPU 照合では読み込みません。

## ファイルと系の関係

チェックポイントを一度だけ変換します。同じ `.numa` で原子数・元素・順序・電荷・
スピン・タスクの異なる全系と部分系を扱えます。部分系では境界に追加したリンク水素を
含めた順序が入力です。原子番号は 1〜99、全電荷は −100〜100、
スピン多重度の入力値は 0〜100 です。既定値は電荷が 0、
スピンは `omol` が 1、その他が 0 です。OpenMM では両方を明示します。

元のチェックポイントから `NETUMA02` に再変換し、System XML も作り直します。
旧 `NETUMA01` では選択されなかった元素やタスク、統合前のエキスパート重みを
復元できないため、旧ファイルを読み込むと明示的に停止します。

## モデル構成

| 項目 | UMA-S | UMA-M |
|---|---|---|
| [配布名](https://huggingface.co/facebook/UMA#model-checkpoints) | `uma-s-1p2p1` | `uma-m-1p1` |
| 構成の根拠 | [1.2.1 専用の構成](https://github.com/facebookresearch/fairchem/blob/c08e91316ec1cf4ded774442c5518e7fa7635506/packages/fairchem-core/src/fairchem/core/models/uma/uma_nitro/_checkpoints.py#L31-L78) | [論文の表1・7](https://arxiv.org/html/2506.23971v1)、[K10L4](https://github.com/facebookresearch/fairchem/blob/c08e91316ec1cf4ded774442c5518e7fa7635506/packages/fairchem-core/configs/uma/training_release/backbone/K10L4.yaml)、[保存力への調整](https://github.com/facebookresearch/fairchem/blob/c08e91316ec1cf4ded774442c5518e7fa7635506/packages/fairchem-core/configs/uma/training_release/uma_md_conserve_finetune.yaml#L126-L157) |
| 層数、幅、エキスパート数 | 4、128、64 | 10、128、32 |
| 最大次数 L、最大位数 | 2、2 | 4、2 |
| ノード成分数 H、辺成分数 M | 9、9 | 25、19 |
| 距離基底数 B | 32 | 128 |
| 電荷の総和補正 | 各層のスカラー成分 0〜2 | なし |
| 出力 | タスクごとの MoLE | 共有ヘッド |
| タスク | oc20、oc22、oc25、odac、omat、omc、omol | oc20、odac、omat、omc、omol |

この表は固定乱数試験の根拠です。実重みはチェックポイントの構成とテンソルを照合して受理します。
旧 1.1 では `model_id` が欠けるため `backbone.model_version` と全形状を確認します。
S のタスク順は[公式の重み整形処理](https://github.com/facebookresearch/fairchem/blob/c08e91316ec1cf4ded774442c5518e7fa7635506/packages/fairchem-core/src/fairchem/core/scripts/uma_1p2p1_surgery.py#L40-L105)
の 7 出力に対応します。M の[事前学習設定](https://github.com/facebookresearch/fairchem/blob/c08e91316ec1cf4ded774442c5518e7fa7635506/packages/fairchem-core/configs/uma/training_release/uma_md_direct_pretrain.yaml#L30-L56)
からはエキスパート数とタスクを参照し、近傍上限 300 と保存力ヘッドには追加学習設定を用います。
[公式ローダー](https://github.com/facebookresearch/fairchem/blob/c08e91316ec1cf4ded774442c5518e7fa7635506/packages/fairchem-core/src/fairchem/core/common/utils.py#L341-L366)
に合わせ、EMA テンソルの共通接頭辞 `module.` を 0〜2 個まで受け入れ、元の接頭辞を記録します。
未対応のバージョン、直接力ヘッド、未知の演算、未処理の EMA 係数はエラーにします。
非周期の単原子で旧モデルが単原子非対応の場合は公式の孤立原子参照表から元素と電荷で
エネルギーを選び、力をゼロとします。表がなければ停止します。
周期系では同一原子の別の周期像も近傍になり得ます。

[構成検査](../tools/uma/convert.py) は既知の学習・ログ項目と Hydra の生成オプションを
階層ごとに検査し、除外した項目名を `provenance.ignored_options` に残します。
独立した補助出力は、固定した公式の
[`MLP_Stress_Head`](https://github.com/facebookresearch/fairchem/blob/c08e91316ec1cf4ded774442c5518e7fa7635506/packages/fairchem-core/src/fairchem/core/models/uma/escn_md.py#L1328-L1396)
だけを受け付けます。これは埋め込みを読み、応力のみを返します。8 個のテンソルの
形状・型・有限性・ハッシュを検査し `stress_only` と記録します。名称だけが stress の
未知ヘッド、直接力、エネルギーの平均化、余剰テンソルは受け付けません。
利用許諾済みの実ファイルでの互換性は未確認です。

## 参照コードと演算の対応

N は原子数、E は有効辺数、C は幅です。角運動量の基底順はノードで次数ごとの
−ℓ…+ℓ、辺で m = 0, +1, −1, +2, −2 の順に ℓ = |m|…L です。
[変換器](../tools/uma/lower.py) が未統合の EMA テンソルを行優先で順に書き出します。
[形状検査](../src/core/model.cpp)、[座標の処理](../src/core/geometry.h)、
[順逆の演算](../src/core/ops.h)、[層の接続](../src/core/network.h) は C++ と CUDA で共有します。

| FAIR-Chem の実装 | 入出力と計算 | ネイティブでの処理 |
|---|---|---|
| `escn_md.csd_embedding`、`escn_moe.set_MOLE_coefficients`、`nn/mole.py` | 電荷・スピン・タスク埋め込みを射影し SiLU を適用。元素埋め込みの平均と連結。3 段の線形層と SiLU の後で softmax + 0.005 | Context 初期化時に C++ で全エキスパートの重みを加重和。共有バイアスは一度加算。CSD は C 要素のベクトルで保持し、スカラー成分に加算 |
| `graph/radius_graph_pbc.py`、`graph/compute.py` | 原子位置 N×3 と行ベクトルのセルから E×3 の source − target + 周期シフト。0 < 距離² ≤ 36 Å² | 近傍上限 300。超過時は 301 番目の距離² + 0.01 Å² 以下を保持する公式の非厳密規則。候補の余白と実際の辺を分離 |
| `nn/radial.GaussianSmearing`、`RadialMLP` | 0〜6 Å の等間隔 B 個、標準偏差は基底間隔の 2 倍。両端の元素埋め込みを連結して E×(B+2C) | Gaussian と 3 段の全結合。前 2 段に LayerNorm と SiLU。距離依存項を毎回微分 |
| `common/quaternion/wigner_d_hybrid.py`、`nn/execution_backends.py` | 実球面調和関数で辺を +Y へ回転。M×H の回転と H×M の転置 | 角度基準の自由度を固定し、実調和関数から線形変換を再構成。辺フレーム、方向の正規化、順逆回転を座標まで微分。中間の辺表現にはロール角依存性があるため、比較は実験室座標に戻した各層の値で行う |
| `nn/embedding.EdgeDegreeEmbedding` | E×((L+1)C) を m=0 として逆回転 | t = 距離 / 6 で t < 1 のとき 1 − 21t⁵ + 35t⁶ − 15t⁷、以外は 0。包絡を掛け target に加算し 5 で割る |
| `nn/layer_norm.EquivariantRMSNormArraySphericalHarmonicsV2` | N×H×C。ℓ=0 のみ C 方向に中心化。次数ごとの二乗を C(2ℓ+1)(L+1) で除して合計 | ε = 10⁻⁵。逆平方根と次数別係数を全成分に適用し、バイアスは ℓ=0 のみ。各ブロックの前半・後半と最終層に適用 |
| `escn_md_block.Edgewise`、`nn/so2_layers.SO2_Convolution` | 系埋め込みをスカラーに加え、source、target を回転して E×M×2C に連結。1 段目は距離依存重み、2 段目は内部重み | m≠0 の重みは実部 R と虚部 I の順で保持し、実部 Rx − Iy と虚部 Ix + Ry を計算。±m の距離係数は共有。1 段目の m=0 先頭 LC 個がゲート。逆回転と包絡を掛けて集約し残差を加える |
| `SpectralAtomwise`、`GateActivation`、`SO3_Linear` | ノードの ℓ=0 からゲート値を生成。次数ごとに全 m 共通の行列を 2 回適用 | 2 回の間で ℓ=0 に SiLU、他に次数別の sigmoid ゲート。残差後、指定チャネルから (合計 − 電荷) / N を引く |
| `MLP_EFS_Head`、`outputs.compute_energy`、`MLIPPredictUnit._process_outputs` | 最終スカラー N×C に 3 段の線形層、間に SiLU。N×1 の原子エネルギーを FP64 で合計 | タスクの RMSD を掛け平均と元素別参照値の合計を復元。力は −∂E/∂r。単位は eV、eV/Å |

重みの混合、複素積、辺の整列、回転・集約の積和順により
FP32 の丸め差が生じます。学習パラメータへの勾配は計算しません。

## 再現手順

GPU とドライバーを割り当てない Linux x86_64、Python 3.12 の専用仮想環境で
リポジトリのルートから実行します。import 前に PyTorch の CPU 専用 wheel の版と
パス、FAIR-Chem の全 Python ソースと `models/uma/Jd.pt` の SHA-256 を照合します。
照合対象は `fairchem/core` 以下の 231 ファイルです。ファイルの追加や変更がある場合は
変換・参照値生成を中断します。
[照合ワークフロー](../.github/workflows/reference.yml) が固定ソースと依存を準備します。

```sh
sha=c08e91316ec1cf4ded774442c5518e7fa7635506
mkdir -p build/official
curl -fsSL "https://codeload.github.com/facebookresearch/fairchem/tar.gz/$sha" |
  tar -xz -C build/official "fairchem-$sha/packages/fairchem-core/src"
export PYTHONPATH="$PWD/build/official/fairchem-$sha/packages/fairchem-core/src"
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.13.0+cpu
python -m pip install -r tools/uma/requirements-cpu.txt
cmake -S . -B build/core -DNETERO_OPENMM=OFF -DNETERO_TESTS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build/core --parallel 2
python -m unittest discover -s tests/uma -v
bash tests/uma/official.sh uma-s-1p2p1 full build/official/s
bash tests/uma/official.sh uma-m-1p1 full build/official/m
```

`full` は表の形状で重みだけを固定乱数にしたテストです。小規模な動作確認には
`tiny` を指定します。幅 8、エキスパート数 4、基底数 8 となり、層数と角運動量は維持します。
学習済み重みとの一致や本番の性能評価はどちらからも確定できません。
NumPy だけで生成する場合は次のコマンドを使えます。

```sh
python -m tools.uma.fixture --model uma-s-1p2p1 --tiny --out build/model.numa
```

許諾済みの信頼できる実重みを使う場合は、元ファイルと信頼できる配布経路で確認した
SHA-256 を `CHECKPOINT` と `SHA256` に設定します。PyTorch のチェックポイントは
Python オブジェクトの復元を含むので、出所不明のファイルは使わないでください。
`--atom-refs` には `iso_atom_elem_refs.yaml`、`--form-refs` には
`form_elem_refs.yaml` を必要に応じて両方のコマンドに指定します。生成物と認証情報は
リポジトリに登録しません。2 つの表には異なるファイル名を使います。表を渡すと
変換時の JSON と CPU 参照値に用途別のファイル名 `reference_roles` も保存します。
両方に用途情報があれば照合し、旧版には従来のハッシュ照合を適用します。
[明示溶媒の例](solvated.md#実重みと参照表で条件を固定する)では、
同じ重みと表を使って公式 CPU 照合用の二量体と 2 系の比較入力を準備できます。
下記は同じ水分子の例です。

```sh
python -m tools.uma.convert --checkpoint "$CHECKPOINT" --sha256 "$SHA256" \
  --model uma-m-1p1 --out build/model.numa
python -m tools.uma.reference --checkpoint "$CHECKPOINT" --sha256 "$SHA256" \
  --system tests/uma/water.json --out build/water.npz
python -m tools.uma.compare --model build/model.numa --reference build/water.npz
```

## NETUMA02 の保存内容と初期化

バイナリ単体で C++ が初期化できます。隣の `.numa.json` は検証・監査用です。
元のチェックポイントの SHA-256、モデル構成、タスク定数、各テンソル名・形状・型・
ハッシュ・保存位置、変換済みファイル全体の SHA-256 を記録します。
座標、原子番号列、系に固有の混合係数や展開したノード定数は保存しません。

| 区間 | リトルエンディアンでの格納内容 |
|---|---|
| 識別情報 | 8 バイトの `NETUMA02`、モデル名、公式ソースの SHA、元のチェックポイントの SHA-256。文字列は uint32 長と ASCII。NumPy で直接作ったテスト重みは元ファイルのハッシュが空 |
| 構成 | uint32 で L、層数、C、エキスパート数、基底数、近傍上限。次に FP32 のカットオフと uint32 のタスク数 |
| タスク別の定数 | タスク名、FP64 の倍率と平均、元素別参照エネルギー表、非周期単原子表。各表は uint32 件数、行は原子番号と FP64 参照値、または原子番号・電荷と FP32 孤立原子値。電荷 101 は電荷非依存を示す |
| テンソル | uint32 件数。各レコードは名前、uint32 の階数と各次元、uint64 のデータバイト数、FP32 本体。既知の順序・寸法・全値の有限性・末尾を検査 |

通常幅の FP32 本体は S が約 1.09 GiB、M が約 5.20 GiB です。M の固定乱数による
公式照合では `.pt` と `.numa` だけで約 10.5 GiB を必要とします。
変換は PyTorch のファイルマッピングを使いテンソル単位で出力します。
C++ は各エキスパートを最大 65,536 要素ずつ読み、生成した混合係数で加重和を取ります。
共有バイアスに係数を掛けません。S のヘッドはタスクの辞書順で 1 組を選択し、
M は共有ヘッドを読み込みます。各 Context の選択原子の変更には Context を再作成します。
別 Context の作業領域を流用せず、位置・距離・回転・特徴量を毎評価で更新します。

`.npz` は公式 `single_point` の未統合 FP32 の辺、各層、エネルギー、力と入力情報です。
`--fp64` で `single_point_fp64` を選べます。通常幅と縮小幅の両方で、水分子、三斜晶セル、
二量体の照合に同じモデルを使います。縮小幅ではさらに陽イオンと周期的な Si を照合します。
[単体試験](../tests/uma/test_specialization.py) は C++ を直接呼び、監査 JSON を除いた状態で、
全タスクについて CSD、混合係数、統合後の全重み・バイアスを NumPy の計算と照合します。

## 数値基準

[acceptance.json](../acceptance.json) を CPU・GPU で共用します。
層別の絶対許容差 10⁻⁴、相対許容差 10⁻³ は
[公式 MoLE 試験](https://github.com/facebookresearch/fairchem/blob/c08e91316ec1cf4ded774442c5518e7fa7635506/packages/fairchem-core/tests/models/uma/test_escn_mole.py#L65-L100)
に合わせています。出力には別途、エネルギー絶対差 10⁻⁴ eV、原子当たり
3×10⁻⁵ eV、力成分 RMSE 3×10⁻⁵ eV/Å、最大 2×10⁻⁴ eV/Å を同時に課します。
層ごとの FP32 許容差を一つの目安にした暫定上限です。入力依存の差を調べるには
[公式回帰試験](https://facebookresearch.github.io/fairchem/regression-suite/) に倣い、
複数 seed の公式 FP32 と独立の FP64 の差を CPU で記録します。
`official.sh` の `tiny` は同じ重みのまま公式の推論 seed を 41 と 43 に変えた
FP32 同士と、各 FP32 と seed 41 の FP64 を `tools.uma.repeatability` で照合します。
検収前に実系の再現性を確かめ、GPU の結果を見て上限を緩和しません。

[NETUMA02 の CPU 測定値](../tests/uma/cpu-results.json) には
[公式 CPU 照合](https://github.com/ytworks/netero/actions/runs/53096345738)の
各層、エネルギーと力の誤差、重みと変換物のハッシュを保存します。
S・M とも通常幅と縮小版で水、三斜晶セル、水二量体を FP32 で照合します。
縮小版では荷電系と周期材料、FP64 の水、異なる乱数シードの再現性も確認します。
各ジョブで共用するモデルは 1 個です。結果は固定乱数重みのもので、
実際の学習済み重みでの誤差は未確認です。

方向微分は変位 0.01、0.004、0.002 Å の中心差分で照合します。
0.003 eV/Å の上限には差分の打ち切りと FP32 の桁落ちを含めます。
拘束の相対誤差は 10⁻⁵、NVE ドリフトは 10⁻³ eV/原子/ps を上限とします。
拘束は積分器の設定に合わせ、NVE は原子当たり 1 meV/ps の検出を目標とする
個別の検収値です。長時間の物理量と同一座標の出力を分けて評価します。
MD の時間刻みや入力を変えた結果は別系列に保持します。

## OpenMM の水二量体と同じ比較入力

[水二量体](../tests/uma/dimer.json) は `examples/water.pdb` の水分子 1 と 3 を
同じ順序で並べた非周期系です。前記の公式照合用 CPU 環境で、各モデルの固定乱数重みから
ネイティブ形式と公式の参照座標・エネルギー・力を一緒に作れます。

```sh
bash tests/uma/dimer.sh uma-s-1p2p1 build/dimer/s
bash tests/uma/dimer.sh uma-m-1p1 build/dimer/m
export NETERO_GPU_FIXTURE="$PWD/build/dimer/s/model.numa"
export NETERO_GPU_REFERENCE="$PWD/build/dimer/s/dimer.npz"
```

M の場合は両方のパスで `s` を `m` に変更します。実重みの検証では
変換済みの同一モデルを指定し、`tools.uma.reference` に
`--system tests/uma/dimer.json` を指定します。これらのコマンドは CPU 上で
入力だけを準備します。GPU 実行はオーナーの明示的な承認後に限ります。
