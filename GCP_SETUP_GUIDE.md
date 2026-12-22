# Compute Engine の GPU で動画を解析する

一人で実験する場合の構成です。ブラウザとサーバーを SSH のポート転送で接続します。サーバーにはユーザー認証がないため、VM の TCP 8000 番ポートを外部に開放しないでください。

## VM の準備

Google Cloud のプロジェクト、課金設定、利用するリージョンの GPU 割り当てを確認します。[GPU 搭載 VM](https://docs.cloud.google.com/compute/docs/gpus/create-vm-with-gpus) を作る際は、手元から SSH で接続できる構成にします。VM やネットワークの設定は組織の管理方針に合わせてください。

- Linux、Python 3.11、NVIDIA ドライバ、Git、patch、FFmpeg と uv を使います。Pillow のビルドには C コンパイラと Python・JPEG・zlib の開発用ヘッダーも必要です。Debian 系では `build-essential python3-dev libjpeg-dev zlib1g-dev` が目安です。
- モデル、アトラス、依存ライブラリ、処理中の動画とキャッシュを置く容量が必要です。動画の長さやモデル設定で必要なメモリが変わります。
- Spot VM は処理中に停止する可能性があります。再実行できる動画で使ってください。

利用前に [料金計算ツール](https://cloud.google.com/products/calculator) で VM、GPU、ディスク、通信の見積もりを確認してください。

## VM 側で起動する

SSH で VM に入り、`nvidia-smi` と `ffmpeg -version` を確認します。[README の起動準備](README.md#起動の準備) に従ってリポジトリと依存関係を入れ、仮想環境内で GPU が使えることを確認してからモデルを読み込みます。

```sh
python -c "import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available()"
python smoke_load.py
python server.py
```

CUDA が使えない場合は [PyTorch のインストール手順](https://pytorch.org/get-started/locally/) と VM のドライバを確認してください。モデルアクセスの認証が必要な場合は、使用するアカウントでモデルの利用条件を確認し、Hugging Face CLI の対話入力を使います。認証情報を README、コマンド履歴、起動スクリプトへ書き込まないでください。

## 手元のブラウザで開く

手元の端末の別ウィンドウで次を実行します。`PROJECT_ID`、`VM_NAME`、`ZONE` を自分の環境に合わせて置き換えます。

```sh
gcloud compute ssh VM_NAME --project=PROJECT_ID --zone=ZONE -- \
  -N -L 127.0.0.1:8000:127.0.0.1:8000 -o ExitOnForwardFailure=yes
```

トンネルを開いたまま、手元のブラウザで `http://127.0.0.1:8000` を開きます。手元のポートが使用中なら、左側の `8000` を `18000` などに変更し、ブラウザにも同じ番号を指定します。[gcloud compute ssh の引数](https://docs.cloud.google.com/sdk/gcloud/reference/compute/ssh) も参照してください。

## 終了する

1. 必要な結果を手元に残し、VM 側でサーバーを終了します。
2. トンネルを閉じます。過去の版で作った `static/videos/`、`static/thumbs/`、`static/preds/` やモデルのキャッシュが残っていないか確認します。
3. VM を停止し、保持中のディスクや予約済み IP などを確認します。[停止時に残るリソース](https://docs.cloud.google.com/compute/docs/instances/suspend-stop-reset-instances-overview) と請求画面で継続費用を確認してください。
