# 最小限の開発ハーネスとルールの導入

Status: In progress

## 背景

netero は README とライセンスだけの初期状態から始まる。開発者および
コーディングエージェント（Claude Code、Codex など）がセッションをまたいで
同じ手順で作業を始め、決定事項・検証結果・未決事項を引き継げるように、
cuFEP などの開発ハーネスを参考に最小限のルールと自動検査を整える。

## 方針

1. `AGENTS.md` から `CLAUDE.md` を参照し、セッション開始時に読むもの、
   テスト方針、コミット・PR の手順を共有する。`README.md` からも案内する。
2. 重要な変更は `docs/plans/` に日本語で日付付きの計画書を残し、
   目標・現状・変更履歴は `PROGRESS.md` に英語で記録する。
3. Python 3.9+ の標準ライブラリのみで `PROGRESS.md` の構成と行数・件数上限を
   検査するスクリプトと単体テストを用意する。Claude Code の SessionStart フックでは
   警告を出して継続できるようにし、PR と `main` への push では GitHub Actions で
   検査と単体テストを実行する。

## 守る条件

- `PROGRESS.md` の見出しは `## Product`、`## Current Status`、`## Change Log` の
  順とし、上限はそれぞれ本文 25 行、本文 80 行、10 件、ファイル全体 200 行以内とする。
- 過去の Change Log は書き換え・削除せず、上限超過時は最新 5 件を残して古い記録を
  原文のまま `docs/progress/archive/change-log.md` の先頭へ退避する。
- 製品仕様や実行環境はこの PR では決めない。Docker、GPU、アプリ固有の lint や
  分野固有ルール、日英 README の照合は対象外とする。

## 検証

- `python3 scripts/check_progress_size.py` でリポジトリの `PROGRESS.md` を検査する。
- `python3 -m unittest discover -s tests -v` で節の欠落・重複・順序違反、各上限の境界、
  コードブロック内の見出し、CLI 終了コードを確認する。
- 一時ディレクトリで異常な `PROGRESS.md` に対し、検査単体では終了コード 1 を返し、
  `.claude/settings.json` の SessionStart コマンドは警告を出して終了コード 0 を返すことを
  確認する。
- `git diff --check origin/main...HEAD` を確認し、PR 上で CI とレビューを確認する。
