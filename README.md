# Auto Excitement

短い動画から TRIBEv2 で脳活動を予測し、どの時点で予測値が変わったかを映像・波形・字幕と一緒に見返す実験用ビューアーです。[shi3z/auto-excitement](https://github.com/shi3z/auto-excitement) からフォークしました。

たとえば、場面転換の前後で値が動いた区間を選び、プレビューで残す場面を確認してから FFmpeg 用のコマンドを書き出せます。画面の Excitement などの指標は、モデルの予測を動画内で標準化した値です。視聴者の気持ちや動画の優劣は判定できません。

## このフォークの変更

同じ拡張子の動画を続けて送っても前の動画を上書きしないよう、処理ごとに一時ディレクトリを分けました。ブラウザに返す進捗にはローカルパスや例外のスタックを含めません。

- 接続先は `127.0.0.1:8000` です。認証はありません。同じマシンの別の利用者がアクセスできる環境では、機密の動画を扱わないでください。
- 元動画、変換後の動画、サムネイル、予測データは、処理完了後にアクセスが途絶えて約1時間で削除します。処理中と転送中は削除しません。モデル側のキャッシュや異常終了時の残存ファイルは別途確認してください。
- 過去の版の `static/videos/`、`static/thumbs/`、`static/preds/` は配信対象から外しました。既存ファイルは自動削除しません。
- グラフと脳表面の描画には CDN から Chart.js と Three.js を読み込みます。

## 起動の準備

Python 3.11、FFmpeg、uv、WhisperX と GPU 環境を用意します。[Compute Engine を使う場合の接続手順](GCP_SETUP_GUIDE.md) もあります。

```sh
git clone https://github.com/nomuman/auto-excitement.git
cd auto-excitement
git clone https://github.com/facebookresearch/tribev2.git tribev2-src
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
pip install -e ./tribev2-src
patches/apply.sh
python build_atlas.py
```

日本語モードを使う場合は、追加で次を実行します。

```sh
python -m spacy download ja_core_news_lg
```

WhisperXとuvは別途利用できる状態にしてください。モデルやアトラスの取得には外部通信とディスク容量が必要です。

## 実行

```sh
python server.py
```

`http://127.0.0.1:8000` を開き、映像と音声のある短い動画を選択します。日本語を英訳するモードでは、字幕は英訳と区間単位の時刻を表示します。

## GPU を使わずに確かめる

```sh
uv run --python 3.11 --with fastapi==0.136.1 --with numpy==2.2.6 \
  --with python-multipart==0.0.27 --with httpx==0.28.1 \
  python -m unittest discover -s tests -v
```

[アップロードと配信のテスト](tests/test_uploads.py) はモデルをロードせず、保存先の分離、動画の部分取得、期限切れ、エラー通知を確認します。FFmpeg が PATH にあれば合成動画から波形とサムネイルも作ります。モデルを使った検証には別途 `python smoke_load.py` と `python smoke_predict.py` を実行します。後者はサンプル動画をダウンロードします。

## コードとライセンス

| 場所 | 内容 |
|---|---|
| [server.py](server.py) | FastAPI、推論、指標の計算、進捗の配信 |
| [static/index.html](static/index.html) | グラフ、脳表面、動画カット用UI |
| [build_atlas.py](build_atlas.py) | 脳ネットワークのアトラス生成 |
| [patches](patches) | TRIBEv2・neuralset向けの変更 |
| [smoke_predict.py](smoke_predict.py) | 単体の推論確認用スクリプト |

元READMEはコードをMITとしていますが、このリポジトリにはLICENSEファイルがありません。再配布時は上流の著作権表示と利用条件を確認してください。TRIBEv2とアトラスも、それぞれの利用条件・引用条件に従います。
