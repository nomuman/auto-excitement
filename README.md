# Auto Excitement

動画のどこを残すか、映像と波形を見ながら決めるツールです。音量を手がかりに探すときはブラウザだけで使えます。TRIBEv2 の予測値を使って場面を比較するには、別途サーバーを起動します。

[shi3z/auto-excitement](https://github.com/shi3z/auto-excitement) のフォークです。

![海辺の列車の映像と、残す3区間を示したタイムライン](docs/editor.png)

## 消したくない一秒が、静かだったら

「外す部分を再生」で気になる一瞬を見つけたら「この1秒を残す」。再生位置の前後0.5秒を固定します。端では内側に寄せ、1秒未満の動画なら全体を残します。下限や最短時間を変えても、候補のチェックを外しても残ります。

固定した時刻の「固定解除」で一つずつ取り消せます。リセットか動画の切り替えで全部解除します。重なる部分は一度だけ再生・書き出し。JSON の `intervals` は最終結果、固定したときだけ追加される `protected_intervals` は手動で残した範囲です。

**Try it offline.** Download the repository, open [static/index.html](static/index.html) and seek to 4.75 s in the sample. Click **Keep this second**. Slide the first threshold all the way up. Your one second survives even when every automatic suggestion disappears. Click its timestamp to unpin it.

## 切ったあと、不自然につながらない？

「つなぎ目を試す」を開くと、残した区間どうしが出会う時刻を選べます。見本の中央を外したら、3.75秒から14秒へ飛ぶところだけを再生してみてください。前後は最大1秒ずつ。固定した1秒を挟めば、新しい二つのつなぎ目を試せます。選択と書き出しはそのままです。ブラウザのシークを使うため、正確な映像・音声のつながりは書き出し後にも確認してください。

**Preview joins** plays up to a second on either side of a single cut. Try removing the middle section of the sample, then check the jump from 3.75 s to 14 s. Browser seeking is approximate. Check the exported video for exact timing.

## 18秒の見本で試す

1. リポジトリをダウンロードして展開し、[static/index.html](static/index.html) をブラウザで開きます。
2. 「選択部分を再生」を押すと、列車が鉄橋を渡る場面から3区間、合計11秒が流れます。見本のスコアは架空です。
3. 下限を動かして、緑の部分がどう変わるかを見ます。「最短時間」を増やすと、短い区間を除けます。
4. 「リセット」で3区間・合計11秒に戻します。「区間を選ぶ」で真ん中の4.25秒を再生し、「残す」を外します。「選択部分を再生」を押すと、最初の3.75秒と最後の3秒、合計6.75秒が続けて流れます。
5. 「外す部分を再生」で、真ん中の場面と下限や最短時間で外れた部分を続けて見られます。残す区間は変わりません。
6. 「書き出す」から、選んだ区間の開始・終了時刻を JSON で保存できます。

下限や長さを動かしても、開始と終了が同じ区間はチェックの状態を覚えています。「リセット」で初期状態に戻せます。

映像と音声を含む HTML を1ファイルで持ち歩くには、リポジトリのルートで次を実行します。Python の標準ライブラリだけを使います。

```sh
python3 pack_demo.py > auto-excitement.html
```

## 自分の動画で試す

| 選び方 | 使うデータ | 動画の扱い |
|---|---|---|
| 音量で選ぶ | 0.25秒ごとの音量（RMS） | 端末内で処理。3分以内かつ120 MB以下 |
| TRIBEv2で予測 | モデルの予測から求めた Excitement | 元の動画を起動中のサーバーへ送信 |

「動画を選ぶ」から音声付きのファイルを開きます。ブラウザで映像か音声を読み取れない場合は、H.264 と AAC の MP4 を試してください。音のない区間は音量の下限を下げても選ばれません。

「書き出す」→「MP4を作る（FFmpeg）」でコマンドをコピーするか、`keep.sh` を保存します。元動画を `input.mp4` という名前で同じフォルダにコピーし、FFmpeg を使える環境で `sh keep.sh` を実行すると、選んだ部分をつないだ `output_kept.mp4` ができます。同名ファイルがあれば停止します。映像のフレーム境界によって実際の長さにわずかな差が出ます。

## TRIBEv2 を使う場合

予測値は同じ動画の中での変化を比べるための指標です。視聴者の感情や動画の優劣は判定できません。「場面から探す」で字幕を選ぶと、文の先頭に移動します。再生位置に合わせて7つの脳ネットワークと主成分も確認できます。脳表面の予測値は「3Dで見る」を押したときだけ読み込みます。描画には WebGL 2 が必要です。

- `127.0.0.1` または `localhost` で開きます。別のサイトやポートからのブラウザ送信は受け付けません。ユーザー認証はないため、共有マシンで機密の動画を扱わないでください。
- 送信用のファイル名は固定しますが、動画に含まれる撮影情報はサーバーに届きます。送信後に画面を閉じても処理は続きます。
- 解析にはアップロードしたファイルの最初の映像と、音声があれば最初の音声を使います。外部の動画を参照する再生リストや、音声だけのMP4は使えません。MP4への変換に失敗した場合は、モデルに元ファイルを渡さずに停止します。
- 元動画、変換後の動画、サムネイル、予測データは、処理完了後に約1時間アクセスがないと削除します。転送中のファイルは保持します。モデル側のキャッシュや異常終了時の残存ファイルは別途確認してください。
- 過去の版の `static/videos/`、`static/thumbs/`、`static/preds/` は配信対象から外しました。既存ファイルは自動削除しません。

### 起動の準備

サーバーを使う場合だけ、Git、patch、FFmpeg、uv、Python 3.11 の最新パッチ版と、C コンパイラ、Python・JPEG・zlib の開発用ヘッダーを用意します。GPU 環境の例は [Compute Engine の手順](GCP_SETUP_GUIDE.md) にあります。出所の分かる動画で試してください。

```sh
git clone https://github.com/nomuman/auto-excitement.git
cd auto-excitement
uv venv --python 3.11 .venv
source .venv/bin/activate
python patches/install.py
python smoke_stack.py
```

既存の環境と別の、新しい仮想環境を使ってください。[インストーラー](patches/install.py) は TRIBEv2、neuralset、exca の配布物をハッシュで照合し、一時フォルダで変更を適用してからインストールします。`requirements-model.txt` だけでは、この3つのローカル版を取得できません。

- 画像処理は PyTorch 2.16.0、torchvision 0.29.2、[Pillow の修正](https://github.com/advisories/GHSA-rr9w-vmjp-9cg9)を含む開発版と [MoviePy の固定リビジョン](https://github.com/Zulko/moviepy/commit/97316f37f6a8d3843abfb53eba8f3bb0ea46a008) を使います。
- exca のキャッシュには Python 標準の `json` を使います。`orjson` の追加は不要です。
- 音声認識は同じ仮想環境の Whisper large-v3 で実行します。以前の WhisperX の時刻とはずれる場合があります。字幕キャッシュは言語と翻訳の有無で分けます。

`smoke_stack.py` は見本の動画、画像変換、キャッシュ、字幕の時刻処理を確認します。モデルの重みは読み込みません。GPU での推論は別途確認してください。

英語と日本語の英訳には `en_core_web_lg`、日本語のまま解析するには `ja_core_news_lg` を使います。必要な言語モデルとアトラスを準備します。

```sh
python -m spacy download en_core_web_lg
python -m spacy download ja_core_news_lg
python build_atlas.py
```

初回はモデルの取得にも通信と空き容量が必要です。Whisper の重みだけで約3.1 GBあります。

### サーバーの起動

```sh
python server.py
```

`http://127.0.0.1:8000` を開き、「動画を選ぶ」から「TRIBEv2で予測」を選択します。日本語の英訳では、発話区間の長さを訳文の単語数で割って表示時刻を推定します。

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
| [patches](patches) | 予測環境のインストールと3つの差分 |
| [smoke_predict.py](smoke_predict.py) | 単体の推論確認用スクリプト |

元READMEはコードをMITとしていますが、このリポジトリにはLICENSEファイルがありません。再配布時は上流の著作権表示と利用条件を確認してください。TRIBEv2とアトラスも、それぞれの利用条件・引用条件に従います。
