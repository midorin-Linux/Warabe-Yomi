"""学習済み yomi の LoRA アダプタと、ベースモデルにマージしたモデルを Hugging Face 公開用に書き出す。

uv run python -m warabe_yomi.export outputs/yomi-qwen3-4b-lora-hira-1000k

<out>/<LoRA のリポジトリ名>/ と <out>/<マージ済みのリポジトリ名>/ にモデルカード付きで書き出す。
マージ前 (ベース + アダプタ) とマージ後のモデルで評価セットの先頭 --n-verify 件を貪欲デコードし、
出力が一致するかを確かめる。アップロードはしない。
"""

import argparse
import json
import shutil
from pathlib import Path
from string import Template

from warabe_yomi.text import prompt, source_text

# 学習に使ったベースモデル。Unsloth が adapter_config.json に別名 (unsloth/Qwen3-4B-Base) を
# 書くことがあるので、公開するアダプタではこの名前に書き換える
BASE_MODEL = "Qwen/Qwen3-4B-Base"
OWNER = "midorin-Linux"
LORA_REPO = "Warabe-Yomi-4B-LoRA"
MERGED_REPO = "Warabe-Yomi-4B"
EOS = "<|endoftext|>"
# アダプタのリポジトリにそのまま入れるファイル (adapter_config.json は書き換えて入れる)
LORA_FILES = [
    "adapter_model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "eval.jsonl",
]
CARD = Path(__file__).with_name("model_card.md")


def max_new_tokens(n_input_tokens: int) -> int:
    """生成長の上限。評価セット 2,000 件の正解 (EOS 込み) はすべてこの範囲に収まる。"""
    return 3 * n_input_tokens + 16


def render_card(kind: str, base_model: str, result: dict) -> str:
    merged = kind == "merged"
    return Template(CARD.read_text(encoding="utf-8")).substitute(
        title=MERGED_REPO if merged else LORA_REPO,
        library_name="transformers" if merged else "peft",
        base_model=base_model,
        base_relation="merge" if merged else "adapter",
        extra_tags="" if merged else "- lora\n- peft\n",
        summary=(
            f"LoRA アダプタ [{OWNER}/{LORA_REPO}](https://huggingface.co/{OWNER}/{LORA_REPO}) を"
            "ベースモデルにマージしたモデルです。PEFT なしで、transformers だけで読み込めます。"
            if merged
            else "LoRA アダプタです。ベースモデルにマージ済みのモデルは"
            f" [{OWNER}/{MERGED_REPO}](https://huggingface.co/{OWNER}/{MERGED_REPO}) で公開しています。"
        ),
        load=(
            "from transformers import AutoModelForCausalLM, AutoTokenizer\n\n"
            f'repo = "{OWNER}/{MERGED_REPO}"\n'
            "tokenizer = AutoTokenizer.from_pretrained(repo)\n"
            'model = AutoModelForCausalLM.from_pretrained(repo, dtype="bfloat16", device_map="auto")'
            if merged
            else "from peft import AutoPeftModelForCausalLM\n"
            "from transformers import AutoTokenizer\n\n"
            f'repo = "{OWNER}/{LORA_REPO}"\n'
            "tokenizer = AutoTokenizer.from_pretrained(repo)\n"
            'model = AutoPeftModelForCausalLM.from_pretrained(repo, dtype="bfloat16", device_map="auto")'
        ),
        eval_files=(
            "評価セットはアダプタのリポジトリ"
            f" ([{OWNER}/{LORA_REPO}](https://huggingface.co/{OWNER}/{LORA_REPO})) の"
            " `eval.jsonl` にあります。"
            if merged
            else "評価セットは、このリポジトリの `eval.jsonl` にあります。"
        ),
        cer=f"{result['cer']:.2%}",
        exact_match=f"{result['exact_match']:.1%}",
        non_hiragana_rate=f"{result['non_hiragana_rate']:.2%}",
        mean_len_ratio=f"{result['mean_len_ratio']:.3f}",
        n_eval=f"{result['n']:,}",
    )


def export_lora(adapter_dir: Path, dst: Path, card: str) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for name in LORA_FILES:
        shutil.copy2(adapter_dir / name, dst / name)
    config = json.loads((adapter_dir / "adapter_config.json").read_text())
    config["base_model_name_or_path"] = BASE_MODEL
    (dst / "adapter_config.json").write_text(json.dumps(config, indent=2) + "\n")
    (dst / "README.md").write_text(card, encoding="utf-8")


def generate(model, tokenizer, texts: list[str]) -> list[str]:
    import torch

    outs = []
    for text in texts:
        enc = tokenizer(prompt(text), return_tensors="pt").to(model.device)
        n_in = len(tokenizer(text).input_ids)
        with torch.no_grad():
            out = model.generate(
                **enc,
                max_new_tokens=max_new_tokens(n_in),
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        outs.append(
            tokenizer.decode(out[0][enc.input_ids.shape[1] :], skip_special_tokens=True)
        )
    return outs


def export_merged(
    adapter_dir: Path, dst: Path, base_model: str, card: str, n_verify: int
) -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rows = [
        json.loads(line)
        for line in (adapter_dir / "eval.jsonl").read_text(encoding="utf-8").splitlines()
    ][:n_verify]
    texts = [source_text(r["prompt"]) for r in rows]
    refs = [r["completion"].removesuffix(EOS) for r in rows]

    tokenizer = AutoTokenizer.from_pretrained(str(adapter_dir))
    base = AutoModelForCausalLM.from_pretrained(
        base_model, dtype=torch.bfloat16, device_map="cuda"
    )
    model = PeftModel.from_pretrained(base, str(adapter_dir))
    model.eval()
    before = generate(model, tokenizer, texts)

    merged = model.merge_and_unload()
    after = generate(merged, tokenizer, texts)

    n_same = sum(a == b for a, b in zip(before, after, strict=True))
    n_ref = sum(a == r for a, r in zip(after, refs, strict=True))
    print(f"マージ前後で一致: {n_same} / {len(texts)} 件")
    print(f"マージ後の出力が正解と一致: {n_ref} / {len(texts)} 件")
    for t, b, a in zip(texts, before, after, strict=True):
        if a != b:
            print(f"  不一致: {t}\n    前: {b}\n    後: {a}")

    dst.mkdir(parents=True, exist_ok=True)
    merged.generation_config.eos_token_id = tokenizer.eos_token_id
    merged.generation_config.pad_token_id = tokenizer.pad_token_id
    merged.save_pretrained(str(dst), safe_serialization=True, max_shard_size="5GB")
    tokenizer.save_pretrained(str(dst))
    (dst / "README.md").write_text(card, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("adapter_dir", type=Path)
    parser.add_argument("--out", type=Path, default=Path("outputs/hf"))
    parser.add_argument("--n-verify", type=int, default=50)
    parser.add_argument(
        "--skip-merge",
        action="store_true",
        help="マージせず、アダプタとモデルカードだけ書き出す (書き出し済みのマージ済みモデルはカードだけ更新)",
    )
    args = parser.parse_args()

    base_model = BASE_MODEL
    result = json.loads((args.adapter_dir / "cer_result.json").read_text())

    export_lora(
        args.adapter_dir, args.out / LORA_REPO, render_card("lora", base_model, result)
    )
    print(f"saved: {args.out / LORA_REPO}")
    if not args.skip_merge:
        export_merged(
            args.adapter_dir,
            args.out / MERGED_REPO,
            base_model,
            render_card("merged", base_model, result),
            args.n_verify,
        )
        print(f"saved: {args.out / MERGED_REPO}")
    elif (args.out / MERGED_REPO).is_dir():
        # マージ済みモデルは書き出し直さず、モデルカードだけ更新する
        card = render_card("merged", base_model, result)
        (args.out / MERGED_REPO / "README.md").write_text(card, encoding="utf-8")
        print(f"updated: {args.out / MERGED_REPO / 'README.md'}")


assert max_new_tokens(1) == 19 and max_new_tokens(30) == 106

if __name__ == "__main__":
    main()
