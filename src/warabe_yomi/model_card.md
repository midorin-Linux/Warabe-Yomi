---
license: apache-2.0
language:
- ja
library_name: $library_name
pipeline_tag: text-generation
base_model: $base_model
base_model_relation: $base_relation
datasets:
- Miwa-Keita/zenz-v2.5-dataset
tags:
- japanese
- hiragana
- yomi
- reading
- unsloth
- trl
- sft
$extra_tags---

# $title

漢字かな交じり文を、ひらがなだけの文に変換するモデルです。[Qwen3-4B-Base](https://huggingface.co/Qwen/Qwen3-4B-Base) を LoRA でファインチューニングし、学習データには [zenz-v2.5-dataset](https://huggingface.co/datasets/Miwa-Keita/zenz-v2.5-dataset) の 100 万件を使いました。

$summary

| | リンク |
| --- | --- |
| ソースコード (学習・評価) | [midorin-Linux/Warabe-Yomi](https://github.com/midorin-Linux/Warabe-Yomi) |
| LoRA アダプタ | [midorin-Linux/Warabe-Yomi-4B-LoRA](https://huggingface.co/midorin-Linux/Warabe-Yomi-4B-LoRA) |
| マージ済みモデル | [midorin-Linux/Warabe-Yomi-4B](https://huggingface.co/midorin-Linux/Warabe-Yomi-4B) |

学習には [Unsloth](https://github.com/unslothai/unsloth) と [TRL](https://github.com/huggingface/trl) の `SFTTrainer` を使いました。

A model that converts Japanese text with kanji into hiragana only (including English words, numbers and symbols). Fine-tuned from Qwen3-4B-Base with LoRA on 1M examples of zenz-v2.5-dataset.

| 入力 | 出力 |
| --- | --- |
| 今日は良い天気ですね。 | きょうはよいてんきですね。 |
| 身長177cm。 | しんちょうひゃくななじゅうななせんちめーとる。 |
| 70%溶液 | ななじゅうぱーせんとようえき |
| 引継ぎ支援センターM&A | ひきつぎしえんせんたーえむあんどえー |
| We look forward to having | うぃー るっく ふぉわーど とぅ はびんぐ |

※上の表は学習データの読みの方針を示す例で、モデルの出力ではありません。

## 使い方

ベースモデル (チャット形式ではない) に、次の形式のプロンプトで学習しています。プロンプトの末尾は改行で、出力は `<|endoftext|>` で終わります。

```text
漢字かな交じり文: {入力文}
ひらがな:
```

```python
$load

text = "今日は良い天気ですね。"
inputs = tokenizer(f"漢字かな交じり文: {text}\nひらがな:\n", return_tensors="pt").to(model.device)
# 出力が止まらない暴走を防ぐため、生成長の上限は入力の長さに合わせる
n_input = len(tokenizer(text).input_ids)
out = model.generate(**inputs, max_new_tokens=3 * n_input + 16, do_sample=False)
print(tokenizer.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True))
```

生成長の上限 `3 * 入力のトークン数 + 16` には、評価セットの正解がすべて収まります。

## 読みの方針

- 英語・URL・固有名詞・英数字・記号も含めて、すべてひらがなで読みます。
- 句読点・括弧類・感嘆符・疑問符・中黒・三点リーダー・空白は、読まずにそのまま残します。
- 学習データの読みに残った英単語は CMUdict の発音と [e2k](https://github.com/Patchethium/e2k) で、記号は対応表で読みに置き換えました。それでも英数字や記号が残る例は、学習にも評価にも使っていません。

## 評価

学習データと重ならない $n_eval 件で評価しました (貪欲デコード)。$eval_files

| 指標 | 値 |
| --- | --- |
| CER (文字誤り率) | $cer |
| 完全一致率 | $exact_match |
| ひらがな以外の文字が残った出力の割合 | $non_hiragana_rate |
| 出力の長さの比 (出力 / 正解) | $mean_len_ratio |

CER のうち 0.5 ポイント分は、出力が止まらなかった 1 件 (「え!30倍???????????」) によるものです。評価時の生成長の上限は 256 トークンで、上の使い方のように入力に合わせた上限は設けていません。

## 学習設定

| 項目 | 値 |
| --- | --- |
| ベースモデル | `$base_model` (Qwen/Qwen3-4B-Base を Unsloth が再配布したもの)、bf16 |
| LoRA | r=16、alpha=16、dropout 0、対象は `q_proj` `k_proj` `v_proj` `o_proj` `gate_proj` `up_proj` `down_proj` |
| 学習データ | zenz-v2.5-dataset から 1,000,000 件 |
| 学習 | 1 エポック (6,168 ステップ)、学習率 2e-4 (cosine、warmup 3%)、実効バッチ 32、packing あり、最大長 256 トークン |
| フレームワーク | [Unsloth](https://github.com/unslothai/unsloth) + TRL `SFTTrainer` + PEFT |
| 環境 | NVIDIA GeForce RTX 5060 Ti 16GB、約 8.6 時間 |

## 制限事項

- **暴走**: 同じ文字が長く続く入力で、出力が EOS で止まらないことがあります。生成長の上限を必ず設けてください。
- **知識が必要な読み**: 地名・人名・略語・難読漢字は誤りが多くなります (例: 歩行町、上総町、TSMC)。
- **英単語の読み**: 学習データの英単語の読みは自動で付けたもので、誤りも含みます (例: Before → びふぉーる)。モデルもその読み方を学習しています。
- **数字が残る例は学習していない**: 学習データのうち、読みに数字が残っていた例は除外しました。数字の読みは、データセット自体が読みを付けていた例からのみ学習しています。

## ライセンス

このモデルは Apache-2.0 で公開しています。

学習データの [zenz-v2.5-dataset](https://huggingface.co/datasets/Miwa-Keita/zenz-v2.5-dataset) は CC BY-SA 4.0 (一部のサブセットは ODC-BY など) です。アダプタのリポジトリに含まれる `eval.jsonl` はこのデータセットから作ったもので、CC BY-SA 4.0 に従います。

## 謝辞

学習データとして、Miwa-Keita 氏の [zenz-v2.5-dataset](https://huggingface.co/datasets/Miwa-Keita/zenz-v2.5-dataset) を利用させていただきました。
