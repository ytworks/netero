# オーナー承認後の GPU 検収

承認版 `dec5e3f` は RTX PRO 6000 Blackwell 1 枚で両モデルの公式二量体照合に合格した。
LJPME のエネルギー差が許容値を超えたため、**両モデルとも検収未完了**。
[修正版](plans/2027-01-01-device-ljpme.md)の実機検証には、このチャットで
新しい HEAD のレビュー通過と GPU 実行の明示承認が必要。通常の CI での GPU 試験は収集だけを行う。

## 承認前に CPU だけでできる準備

[公式 CPU 参照の準備](model.md)を済ませ、モデルごとに入力を作る。
次のコマンドは GPU 実行を含まない。

```sh
bash tests/uma/dimer.sh uma-s-1p2p1 build/dimer/s
bash tests/uma/dimer.sh uma-m-1p1 build/dimer/m
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest --collect-only -q \
  tests/gpu/test_native_gpu.py tests/cupo/test_gpu.py
```

参照用の `dimer.npz`、変換済みの `model.numa` と `model.numa.json` を同じ
モデルの組で保管する。NETUMA02 はモデルごとに 1 ファイルで、複数の組成や条件で
共用する。固定乱数は実重みと区別して報告する。
[使用例](../examples/README.md)の NumPy 単体の入力には独立した公式予測と
チェックポイントがないため、公式参照試験には使えない。

[オフラインビルド](../tools/offline.sh)では `build/offline/compiler.log` の
ptxas 出力と `resources.txt` の [cuobjdump 出力](https://docs.nvidia.com/cuda/cuda-binary-utilities/index.html#resource-usage-information-res-usage)をシンボルごとに照合する。
`resources.json` に各 SM120 カーネルのレジスタ数、静的共有メモリ、スタック、
ローカルメモリとスピルの読み書きバイト数を保存する。スピルの有無は
ptxas の報告から判別する。静的検査では実行時の速度や正しさを判定しない。

## 承認後だけ実行する手順

[承認確認コード](../tools/approval.py) は、CI、未承認、未コミットの
変更、指定外の HEAD を計算ライブラリの読み込み前に拒否する。承認対象は
レビュー資料を含む最終コミット。オーナーがこのチャットで対象版と実行許可を
明示した場合だけ、手動実行の担当者がその指示に基づいて
`NETERO_REVIEWED_SHA` に完全な 40 桁の SHA、`NETERO_OWNER_DIRECTIVE` に
「GPU実行承認」に半角空白と同じ SHA を続けた値を設定する。
環境変数は誤起動防止用で、本人確認やチャット承認の代わりにはならない。
リポジトリ直下から実行する。再ビルド、入力やドライバー変更後には再検収する。
この確認は検証・ベンチマークと実行例の起動時に行う。配布版の API は Git や
このリポジトリの承認情報に依存しない。

共有ホストでは Docker の `--gpus "device=$GPU_UUID"` で対象の UUID 1 件だけを渡す。
`CUDA_VISIBLE_DEVICES` だけでは NVML や `nvidia-smi` から他の GPU が見えることがある。
検収コードは見える GPU が 1 枚であることと機種を確認する。

### ネイティブ検収用の環境

Linux x86_64 で CPU 参照生成とは別の Python 3.12 仮想環境を使う。
[CUDA wheel](../README.md#sm120-オフラインビルド)と同じビルドの
`build/offline/provenance.json`、[ytworks 版の wheel](cupotential.md) を配置する。
`CUDA_HOME` は cuBLASLt を含む CUDA 13.4.3 のルートに設定し、Compute Sanitizer も用意する。
共有ライブラリは CUDA 13.4.3 を PyTorch 付属のものより先に検索する。

```sh
python3.12 -m venv build/validation-env
. build/validation-env/bin/activate
unset OPENMM_PLUGIN_DIR PYTHONPATH NETERO_SEPARATE_BIAS NETERO_RECOMPUTE
python -m pip install -r tools/requirements-validation.txt \
  build/offline/openmm_uma-*.whl build/cupo/*-1omm86-*.whl
python -m pip check
export PATH="${CUDA_HOME:?}/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$CUDA_HOME/lib:$VIRTUAL_ENV/lib/python3.12/site-packages/nvidia/cu13/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

[検収環境のロック](../tools/requirements-validation.txt)で NVRTC と nvJitLink は
13.4.92、cuFFT は 12.4.0.43 に固定する。PyPI 既定の `torch==2.13.0` は
`cuda-toolkit==13.0.3` を要求し、ytworks 版の依存と競合する。
[速度比較用の別環境](benchmark.md#代表系の-gpu-比較環境)は検収後に使う。

### モデルごとの検収

手動実行の承認確認を経たうえで `NETERO_GPU_FIXTURE` に `model.numa`、
`NETERO_GPU_REFERENCE` に `dimer.npz` の絶対パスを設定する。
次の手順で試験記録をモデルごとに分ける。再試行時は `OUT` に未作成のディレクトリを
指定し、前回の記録を残す。

```sh
NETERO_GPU_FIXTURE="$PWD/build/dimer/s/model.numa" \
  NETERO_GPU_REFERENCE="$PWD/build/dimer/s/dimer.npz" make test-gpu MODEL=uma-s-1p2p1
NETERO_GPU_FIXTURE="$PWD/build/dimer/m/model.numa" \
  NETERO_GPU_REFERENCE="$PWD/build/dimer/m/dimer.npz" make test-gpu MODEL=uma-m-1p1
```

強制分離や強制再計算が必要な試験では、対象の Context を作る前に試験内で指定する。

`make test-gpu` は最初に `test_official_ef` を単独実行し、公式 CPU 参照との
不一致があれば停止する。通過後は [検証順序](../benchmarks/validation.py) に従い、
全 45 件の先頭で `test_chunk_boundary`（512、1024、2048、4096）と
`test_multichunk_geometry` を実行する。これは [WHILE 内の IF](../src/cuda/engine.cu#L309)
で子グラフに作る条件ハンドルの動作を早く確認するためである。
通常実行との数値一致、再生・再記録回数、保存と再計算の切り替えを確認する。
残りの 40 件には記録用の公式照合も含む。いずれかが失敗した場合は性能比較に進まない。

各モデルの `build/validation/` 配下に環境情報、JUnit XML、Compute Sanitizer
の memcheck、racecheck、synccheck、initcheck のログを保存する。
全検査が完了した場合のみ `qualified.json` が生成される。
改造版の検査項目と出所確認は [cuPotential 検証手順](cupotential.md) に従う。
数値試験とメモリ・同期・競合検査の合格を確認した経路だけを性能比較に進める。

## 試験名と判定

[独自推論・接続試験](../tests/gpu/test_native_gpu.py) 31 件。
各行の括弧内は pytest のパラメータで、完全な実行 ID は収集コマンドで確認できる。
同一スナップショットのエネルギー絶対差と原子当たり差、力の成分 RMSE と
最大誤差の全条件に [固定基準](../acceptance.json) を適用する。

| 試験 | 期待する結果 |
| --- | --- |
| `test_official_ef` | 元ファイルと変換物の SHA-256、参照表、公式ソース、入力を照合。公式 CPU の未統合 FP32 出力と CUDA を直接比較し、3 幅の中心差分でも力の符号と大きさを確認 |
| `test_backend_graph` (single・mixed × custom・cublaslt・cutlass) | 各候補の FP32 で Graph 有無を同じ Reference 出力と比較。力だけ、エネルギーだけ、group 除外、実辺数を確認。有効時のみ捕捉と再生がともに正 |
| `test_separate_bias` (fp32・tf32) | `NETERO_SEPARATE_BIAS=1` で cuBLASLt のバイアス別加算を強制。通常実行と Graph で計画数が正で安定。FP32 の E・F は Reference と照合し、TF32 は代替経路なし、有限性と誤差を別記 |
| `test_invalid_coordinates_recover` (通常実行・Graph) | FP32 の二乗や格子の整数変換であふれる値を入力。通常実行とエネルギー要求時は例外、Graph の力のみでは不正な力を一切加えず次の辺数・再生回数・エネルギー取得で例外。別 Context が影響を受けず、通知後に正常座標で同じ Context が Reference に一致 |
| `test_isolated_lookup_recovery` | 非周期単原子の参照表を含む独立の縮小 UMA-M を固定乱数で用意し、通常実行と Graph 設定の両方で異常座標の通知と復帰を確認。二量体用の重みと区別し SHA-256 を記録 |
| `test_chunk_boundary` (512・1024・2048・4096) | 上限 K に対して辺数を K−2、K、K+2、K−2、0、K−2 に変化。追加容量ゼロ、予約量が K 超でも実辺数が 1 チャンクなら回転と両向き CSR を 1 回だけ構築。通常実行と Graph の辺数・E・F が Reference と一致し、辺数変動で再捕捉しない |
| `test_multichunk_geometry` | 52 原子、2,652 辺を 512 辺ずつ 6 チャンクで処理。追加容量 0、1、256 MiB と強制再計算で E・F、エネルギーのみの結果、確保量、保存数、構築・再利用回数を両経路で確認 |
| `test_isolated_after_periodic` | 1 原子の小セルで 1,188 候補から同距離を含む 304 辺を採用。セル変更で 0、6、0 辺に遷移し、孤立時に前の力が残らない |
| `test_force_only_no_host_sync` | 予熱後の力評価だけの 16 ステップで再生回数が増え、ホスト同期・フォールバック・再捕捉は増えない。最終座標で Reference と一致 |
| `test_generic_model_contexts` | 同じモデルの異なる原子数、元素、電荷、多重度、タスクを交互に評価しても各 Reference と一致 |
| `test_tf32_advisory` | cuBLASLt の明示的な TF32 は有限性のみ判定し、FP32 との差を別記。正式な精度・速度の判定対象外 |
| `test_atom_reordering` (single・mixed) | カットオフで OpenMM の並べ替えを起こす。選択粒子の実際の移動件数が正で、並べ替え後も力の向きと原子順が一致 |
| `test_capacity_and_neighbors` (pairs・cells) | 初期容量 2 で孤立状態から三斜晶の複数周期像へ移行。30 辺を超えても Reference と同数。通常セルでは最小像と 2 ビン境界の折り返しを確認。確保済み領域内の伸長では再捕捉不要 |
| `test_partial_and_rollback` (noncontiguous・link) | ML–MM の力・エネルギーの加算性、非連続の選択と仮想サイト、セル変形と周期像移動、試行前の座標・セルへ復元したときの一致 |
| `test_context_isolation_and_xml` | 複数 Context の座標と再生回数が独立。片方を破棄後も結果が保たれ、XML 復元後に再現 |
| `test_dynamics` (NVE・NVT・NPT) | 11 フレームそれぞれで同じ座標の Reference と照合し、再開後もステップ数が一致。NVE は全エネルギーの回帰傾き、NVT は有限で正の運動エネルギー、NPT は体積変動と拘束相対誤差を確認 |

幾何情報の回数は直近の評価に限る。層数を T、有効チャンク数を C、保存した
チャンク数を S とすると、辺を処理する回数 P はエネルギーのみで T+1、力の要求時は
2(T+1)。構築回数は S+(C−S)P、再利用回数は S(P−1) とする。
1 チャンクだけなら作業用の領域を再利用できる。すべてを保持できない場合は、
作業用の領域を残りのチャンクで上書きするため、追加保存分だけを S に含める。

[改造版 GPU 試験](../tests/cupo/test_gpu.py) 14 件。

| 試験 | 期待する結果 |
| --- | --- |
| `test_ccma_boundary` (settle-shake・1024・1025 × single・mixed) | 単独 MM の拘束、再開と全ステップ Graph の境界を確認。1,025 件では捕捉・再生ともゼロ |
| `test_constraints` (AllBonds・HAngles) | 設定ごとの拘束数、初回ステップと拘束誤差が基準内 |
| `test_ccma_npt` (stock・plugin) | 体積が変化し、拘束と全ステップ Graph の再生が維持される |
| `test_nonbonded` (PME・LJPME) | Ewald 分割、例外とオフセット込みで標準 MM に一致し、置換済み Force の評価回数が正 |
| `test_combined_graph` (eager・graph) | 全ステップ Graph は無効。Graph 有効時には UMA 内部と改造版非結合の両方に再生実績があり、初期と 112 ステップ後に UMA、残余 MM、合計、分解和を個別に照合 |

これらは小系で実装経路を調べる試験。長時間の物理量と実系の速度は
[実装計画](plans/2027-01-01-openmm-uma.md)に沿って別に記録する。
