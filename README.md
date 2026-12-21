# Auto Excitement

動画のどこを残すか、映像と波形を見ながら決めるツールです。音量を手がかりに探すときはブラウザだけで使えます。TRIBEv2 の予測値を使って場面を比較するには、別途サーバーを起動します。

[shi3z/auto-excitement](https://github.com/shi3z/auto-excitement) のフォークです。

![海辺の列車の映像と、残す3区間を示したタイムライン](docs/editor.png)

## 18秒の見本で試す

1. リポジトリをダウンロードして展開し、[static/index.html](static/index.html) をブラウザで開きます。
2. 「残す区間を再生」を押すと、列車が鉄橋を渡る場面から3区間、合計11秒が流れます。見本のスコアは架空です。
3. 下限を動かして、緑の部分がどう変わるかを見ます。「最短の長さ」を増やすと、短い区間を除けます。
4. 「区間ごとに選ぶ」で真ん中の4.25秒を再生し、「残す」を外します。「残す区間を再生」を押すと、最初の3.75秒と最後の3秒が続けて流れます。
5. 「書き出す」から、選んだ区間の開始・終了時刻を JSON で保存できます。

下限や長さを動かしても、開始と終了が同じ区間はチェックの状態を覚えています。「リセット」で初期状態に戻せます。

映像と音声を含む HTML を1ファイルで持ち歩くには、リポジトリのルートで次を実行します。Python の標準ライブラリだけを使います。

```sh
python3 pack_demo.py > auto-excitement.html
```

## 自分の動画で試す

| 選び方 | 使うデータ | 動画の扱い |
|---|---|---|
| 音量で選ぶ | 0.25秒ごとの音量（RMS） | 端末内で処理。3分以内かつ120 MB以下 |
| TRIBEv2 で予測する | モデルの予測から求めた Excitement | 元の動画を起動中のサーバーへ送信 |

「動画を選ぶ」から音声付きのファイルを開きます。ブラウザで映像か音声を読み取れない場合は、H.264 と AAC の MP4 を試してください。音のない区間は音量の下限を下げても選ばれません。

「書き出す」で FFmpeg コマンドをコピーするか、`keep.sh` を保存します。元動画を `input.mp4` という名前で同じフォルダにコピーし、FFmpeg を使える環境で `sh keep.sh` を実行すると、選んだ部分をつないだ `output_kept.mp4` ができます。同名ファイルがあれば停止します。映像のフレーム境界によって実際の長さにわずかな差が出ます。

## TRIBEv2 を使う場合

予測値は同じ動画の中での変化を比べるための指標です。視聴者の感情や動画の優劣は判定できません。字幕、7つの脳ネットワーク、主成分を再生位置に合わせて見られます。脳表面の予測値は「3Dで見る」を押したときだけ読み込みます。描画には WebGL 2 が必要です。

- `127.0.0.1` または `localhost` で開きます。別のサイトやポートからのブラウザ送信は受け付けません。ユーザー認証はないため、共有マシンで機密の動画を扱わないでください。
- 送信用のファイル名は固定しますが、動画に含まれる撮影情報はサーバーに届きます。送信後に画面を閉じても処理は続きます。
- 解析にはアップロードしたファイルの最初の映像と、音声があれば最初の音声を使います。外部の動画を参照する再生リストや、音声だけのMP4は使えません。MP4への変換に失敗した場合は、モデルに元ファイルを渡さずに停止します。
- 元動画、変換後の動画、サムネイル、予測データは、処理完了後に約1時間アクセスがないと削除します。転送中のファイルは保持します。モデル側のキャッシュや異常終了時の残存ファイルは別途確認してください。
- 過去の版の `static/videos/`、`static/thumbs/`、`static/preds/` は配信対象から外しました。既存ファイルは自動削除しません。

### 起動の準備

音量で選ぶ場合は、この手順を省けます。

GPU で解析する場合は専用の環境を用意し、出所の分かる動画だけを使ってください。[TRIBEv2 の指定](https://github.com/facebookresearch/tribev2/blob/af58661791a351a448a489042a28f6c37e1c14b7/pyproject.toml) と [MoviePy の指定](https://pypi.org/pypi/moviepy/2.2.1/json) で更新できない依存があります。Linux と Python 3.11 で確認した構成では、[PyTorch 2.6.0](https://pypi.org/pypi/torch/2.6.0/json)、[Pillow 11.3.0](https://pypi.org/pypi/pillow/11.3.0/json)、[orjson 3.13.0](https://pypi.org/pypi/orjson/3.13.0/json) に PyPI のセキュリティ情報があります。導入前に各ページの `vulnerabilities` を確認してください。

Python 3.11、FFmpeg、uv、WhisperX と GPU 環境を用意します。[Compute Engine を使う場合の接続手順](GCP_SETUP_GUIDE.md) もあります。

```sh
git clone https://github.com/nomuman/auto-excitement.git
cd auto-excitement
git clone https://github.com/facebookresearch/tribev2.git tribev2-src
git -C tribev2-src checkout --detach af58661791a351a448a489042a28f6c37e1c14b7
python3.11 -m venv venv
source venv/bin/activate
python -m pip install -r requirements-model.txt
python -m pip check
patches/apply.sh
python build_atlas.py
```

`patches/apply.sh` は手元の TRIBEv2 と仮想環境内の neuralset の両方を確認してから、日本語対応の差分を適用します。日本語モードを使う場合は、追加で次を実行します。

```sh
python -m spacy download ja_core_news_lg
```

PyTorch のバージョンは TRIBEv2 の指定に従います。GPU を使う前に、[CUDA が有効か確認](GCP_SETUP_GUIDE.md)してください。モデルやアトラスの取得には外部通信とディスク容量が必要です。

### サーバーの起動

```sh
python server.py
```

`http://127.0.0.1:8000` を開き、「動画を選ぶ」から「TRIBEv2 で予測する」を選択します。日本語を英訳するモードでは、字幕は英訳と区間単位の時刻を表示します。

## テスト

Node.js 22 と Python 3.11 を使います。GPU は不要です。

```sh
node --test tests/*.test.cjs
uv run --isolated --python 3.11 --with-requirements requirements.txt --with httpx2==2.18.1 \
  python -m unittest discover -s tests -v
```

[アップロードと配信のテスト](tests/test_uploads.py) はモデルをロードせず、保存先の分離、動画の部分取得、期限切れ、エラー通知を確認します。FFmpeg が PATH にあれば合成動画から波形とサムネイルも作ります。モデルを使った検証には別途 `python smoke_load.py` と `python smoke_predict.py` を実行します。後者はサンプル動画をダウンロードします。

ブラウザで区間の選択、再生、JSON 保存を確認するには、次の操作で Chromium と WebKit を用意します。

```sh
npm install --prefix .local --no-save playwright@1.65.2
.local/node_modules/.bin/playwright install --only-shell chromium webkit
NODE_PATH="$PWD/.local/node_modules" node tests/check_review.cjs
```

## コードとライセンス

| 場所 | 内容 |
|---|---|
| [server.py](server.py) | FastAPI、推論、指標の計算、進捗の配信 |
| [static/index.html](static/index.html)・[viewer.js](static/viewer.js) | 動画の読み込み、再生と確認 |
| [cuts.js](static/cuts.js) | 音量の計算、区間の抽出、FFmpeg コマンド |
| [timeline.js](static/timeline.js)・[surface.js](static/surface.js) | 時系列と脳表面の描画 |
| [scene.mp4](static/scene.mp4)・[scene.js](static/scene.js) | このデモ用に描いたアニメーション、合成音と架空の指標 |
| [build_atlas.py](build_atlas.py) | 脳ネットワークのアトラス生成 |
| [patches](patches) | TRIBEv2・neuralset向けの変更 |
| [smoke_predict.py](smoke_predict.py) | 単体の推論確認用スクリプト |

元READMEはコードをMITとしていますが、このリポジトリにはLICENSEファイルがありません。再配布時は上流の著作権表示と利用条件を確認してください。TRIBEv2とアトラスも、それぞれの利用条件・引用条件に従います。
