# SEKAI-calc OCR API

プロセカのリザルト画像から判定数とスコアを読み取る、シンプルなOCR APIサーバーです。
[ネネロボ](https://github.com/wamom-question/NENELoBo)のリザルト認識コアを、判定数＋スコアだけに絞って切り出したものです。曲名・難易度・プレイヤー名の認識や認証・キューは含みません。

## できること

- ソロ／マルチ（最大5人）のリザルト画像から PERFECT / GREAT / GOOD / BAD / MISS とスコアを返す
- 前処理を変えて候補を集め、一致と信頼度で選別するので、同じ画像では同じ結果になる
- 低画質・ぼけ画像向けのフォールバック読み取りあり
- `debug=1` で認識領域の可視化画像と試行内容も返す

## API

### POST `/ocr`

画像ファイル（`image`）を `multipart/form-data` で送信します。デバッグ情報が要る場合は `debug=1` をフォームデータに含めてください。

```json
{
  "results": [
    {
      "player": 1,
      "perfect": 1234,
      "great": 56,
      "good": 7,
      "bad": 0,
      "miss": 0,
      "score": 3821
    }
  ]
}
```

- `score` は `PERFECT×3 + GREAT×2 + GOOD×1` で計算されます
- 認識できなかったプレイヤーは `error` キー付きで返ります
- 画像が無い・壊れている場合は 400、大きすぎる場合は 413 を返します

### GET `/healthz`

疎通確認用に `{"status": "ok"}` を返します。

## セットアップ

Docker（推奨）:

```sh
docker compose up --build -d
# http://localhost:5000 で待ち受け
```

ローカル実行（Python 3.12以降、別途 tesseract-ocr が必要）:

```sh
pip install -r requirements.txt
python result-calc.py
```

ポートは環境変数 `PORT`（既定 5000）、アップロード上限は `MAX_UPLOAD_MB`（既定 10）で変えられます。

## 注意事項

- ランクマッチの対戦結果画面には非対応です
- 画像内容や画質によっては認識できない場合があります
- 本ツールは非公式のファンメイドツールです

## ライセンス

MIT License（[LICENSE](LICENSE)）です。自由に使って大丈夫です。ソース公開の義務もありません。
使ったら、クレジット表記（SEKAI-calc の名前とこのリポジトリへのリンク）を入れてもらえると嬉しいです。

なお、切り出し元であるネネロボ本体は GNU AGPL v3 で、こちらの MIT とは別物です。ネネロボ本体のコードを組み込む場合は AGPL の条件がかかります。

ご質問・不具合報告はリポジトリのIssueまでお願いします。
