# QLoRA 図・数式の元ソース

`*.mmd` はガイド中の Mermaid コードの原本です。`formulas.json` は元の LaTeX 数式とモバイル向けの表示表記の対応表です。

PNG は元のノード・エッジ・ラベルを Graphviz で描画し、モバイルで読みやすいよう縦方向に配置しています。対応する PNG は以下のコマンドでローカル再生成できます（外部サービス不要）。依存: Python 3、Pillow、Graphviz の `dot`、Noto Sans CJK JP フォント。

```sh
python docs/qlora_diagrams/render.py
```

`render.py` はこの文書の Mermaid の文法に限定した変換スクリプトです。より一般的な Mermaid を編集に使うときは別途 Mermaid でレンダリングしてください。
