# Firebase Storage エミュレータ運用 Runbook

本ドキュメントは Firebase Storage エミュレータ (port 9199) のデータ永続化運用手順を集約する。

**背景**: エミュレータはデフォルトでデータをメモリ/一時領域に保持するため、プロセス停止でシード画像 (例: `aic-seed/*.jpg` 380 件) が消失する。Qdrant の payload `image_url` がこれらのオブジェクトを参照しているため、消失すると検索結果のサムネイルが全て 404 になる (2026-06-11 に発生実績あり)。`--import` / `--export-on-exit` によるディスク永続化で再発を防ぐ。

- エクスポート先: `./firebase-data/` (.gitignore 済み、git 管理外)
- プロジェクト ID: `demo-no-project` (`.firebaserc` が無いため emulators-only のデフォルト ID。export/import で明示指定する)
- バケット: `demo-image-search.appspot.com` (`.env` の `FIREBASE_STORAGE_BUCKET`)

全シナリオは [reindex.md](reindex.md) と同じ固定構造 (前提条件 / コマンド / 期待ログ / 成功判定 / 失敗時アクション / 成功判定チェックリスト) を持つ。

シナリオ一覧:

| # | シナリオ | 主なコマンド |
|---|---------|-------------|
| 1 | 通常起動 (データ永続化あり) | `firebase emulators:start --import --export-on-exit` |
| 2 | 稼働中エミュレータからの手動エクスポート | `firebase emulators:export` |
| 3 | 健全性確認 (シード画像件数チェック) | `curl .../o?prefix=aic-seed/` |
| 4 | データ消失時の復旧 | `python -m services.ingestion.aic_seeder` |

---

## 1. 通常起動 (データ永続化あり)

### 前提条件

- `firebase-tools` がインストール済み (`firebase --version` が 14.x 以上を返す)
- プロジェクトルートに `firebase.json` が存在する
- `./firebase-data/` に過去のエクスポートが存在する (初回はシナリオ 2 で作成。存在しない場合は `--import` を外して起動し、シード投入後にシナリオ 2 を実施)

### コマンド

```bash
cd /path/to/image-search
firebase emulators:start --project demo-no-project \
  --import=./firebase-data --export-on-exit
```

`--export-on-exit` は引数なしの場合 `--import` と同じディレクトリへ終了時にエクスポートする。

### 期待ログ

```text
storage: Importing objects from ./firebase-data/storage_export
All emulators ready!
```

### 成功判定

- エミュレータ UI (http://127.0.0.1:4001) が開ける
- シナリオ 3 の健全性確認で `aic-seed/` のオブジェクト数が 380 件

### 失敗時アクション

- `Could not find import directory` → `./firebase-data/` が無い。シナリオ 2 (稼働中なら) またはシナリオ 4 (消失済みなら) で作成する
- ポート競合 (`port 9199 is not open`) → `lsof -nP -iTCP:9199 -sTCP:LISTEN` で既存プロセスを特定し、二重起動を解消する
- **注意**: `--export-on-exit` は Ctrl-C 等の正常終了時のみ動作する。`kill -9` や OS クラッシュではエクスポートされないため、シード投入直後はシナリオ 2 の手動エクスポートを必ず実施すること

### 成功判定チェックリスト

- [ ] 起動ログに `Importing objects from ./firebase-data/storage_export` が出ている
- [ ] `All emulators ready!` が出ている
- [ ] 健全性確認 (シナリオ 3) で 380 件を確認した

---

## 2. 稼働中エミュレータからの手動エクスポート

シード画像の投入・更新を行った直後や、`--import` なしで起動してしまったエミュレータを退避する際に使う。エミュレータを止めずに実行できる。

### 前提条件

- エミュレータが稼働中 (Hub が http://127.0.0.1:4400 で応答する)
- エミュレータ起動時のプロジェクト ID を把握している (不明な場合は `ls "$TMPDIR" | grep hub-` で `hub-<project-id>.json` を確認)

### コマンド

```bash
cd /path/to/image-search
firebase emulators:export ./firebase-data --project demo-no-project
```

既存の `./firebase-data/` がある場合は上書き確認プロンプトが出る。CI 等では `--force` を付与する。

### 期待ログ

```text
Found running emulator hub for project demo-no-project at http://127.0.0.1:4400
Exporting data to: .../firebase-data
✔  Export complete
```

### 成功判定

- `./firebase-data/firebase-export-metadata.json` と `./firebase-data/storage_export/` が生成されている
- blob 数がシード件数と一致する

```bash
find ./firebase-data/storage_export/blobs -type f | wc -l   # → 380
```

### 失敗時アクション

- `Did not find any running emulators for project <id>` → プロジェクト ID 不一致。`ls "$TMPDIR" | grep hub-` で実際の ID を確認して `--project` を合わせる
- Hub (4400) が応答しない → エミュレータが `emulators:start` 以外の方式で起動されている可能性。本 Runbook のシナリオ 1 の方式で起動し直す

### 成功判定チェックリスト

- [ ] `✔ Export complete` が出ている
- [ ] `firebase-data/storage_export/blobs/` の件数がシード件数と一致する

---

## 3. 健全性確認 (シード画像件数チェック)

### 前提条件

- エミュレータが稼働中

### コマンド

```bash
curl -s "http://127.0.0.1:9199/v0/b/demo-image-search.appspot.com/o?prefix=aic-seed/" \
  | python3 -c "import sys,json; print(len(json.load(sys.stdin).get('items',[])))"
```

### 期待ログ

```text
380
```

### 成功判定

- 出力がシード投入時の件数 (380) と一致する

### 失敗時アクション

- `0` または接続エラー → データ消失。シナリオ 4 へ
- 380 未満 → 部分消失。シナリオ 4 の差分復旧を検討

### 成功判定チェックリスト

- [ ] `aic-seed/` のオブジェクト数が期待値と一致する

---

## 4. データ消失時の復旧

`firebase-data/` のエクスポートも失われた場合の最終手段。AIC API から画像を再取得する。

**重要**: Qdrant payload の `image_url` は特定のファイル名 (`aic-seed/aic-<id>.jpg`) を参照している。シーダーの選定はランダム性を含むため、単純な再実行では Qdrant 側と同じファイル群になる保証はない。完全復旧には Qdrant payload から必要なオブジェクト ID 一覧を取得し、それに合わせて再取得する必要がある。

### 前提条件

- エミュレータが稼働中 (シナリオ 1 の方式で起動済み)
- `.env` に `FIREBASE_STORAGE_EMULATOR_HOST=127.0.0.1:9199` が設定されている
- ネットワークが AIC API (api.artic.edu) に到達できる

### コマンド

```bash
# 新規シード投入 (Qdrant も再インデックスする前提の場合)
SEED_LIMIT=380 python -m services.ingestion.aic_seeder
```

Qdrant payload との整合を保つ復旧 (既存インデックスを生かす場合) は、Qdrant から `image_url` 一覧を取得し、対象 ID を AIC API から個別取得して同名でアップロードする。環境変数ノブの詳細は `services/ingestion/aic_seeder.py` の docstring を参照。

### 期待ログ

```text
(aic_seeder のアップロード進捗ログ。失敗 0 で完走すること)
```

### 成功判定

- シナリオ 3 の健全性確認で期待件数に一致
- 検索 UI (http://localhost:8000/) でサムネイルが表示される

### 失敗時アクション

- AIC API レート制限 → 時間を置いて再実行
- 復旧完了後、**必ずシナリオ 2 の手動エクスポートを実施**して `firebase-data/` を再作成する

### 成功判定チェックリスト

- [ ] 健全性確認で期待件数に一致した
- [ ] 検索 UI でサムネイルが表示される
- [ ] 復旧後にシナリオ 2 のエクスポートを実施した
