"""
auto_train.py — Fine-tuning automático periódico

1. Lee las conversaciones guardadas en conversation_history/
2. Si hay suficientes (MIN_CONVERSATIONS_FOR_TRAIN), arma un dataset
3. Hace fine-tuning sobre los adaptadores LoRA existentes
4. Exporta a GGUF y genera instrucciones para Ollama

Uso manual:
  python auto_train.py

Uso automático (cron / launchd):
  0 */6 * * * cd /ruta/a/npc-finetune && .venv/bin/python auto_train.py >> auto_train.log 2>&1
"""

import json
import os
import sys
from pathlib import Path

import torch

from config import (
    CHARACTER_SYSTEM_PROMPT, CHARACTER_NAME,
    OUTPUT_DIR, MODEL_ID, MAX_SEQ_LEN,
    DATASET_FILE, CONVERSATIONS_DIR, GGUF_DIR,
    MIN_CONVERSATIONS_FOR_TRAIN, AUTO_TRAIN_EPOCHS, AUTO_TRAIN_LR,
    LORA_R, LORA_ALPHA, LORA_DROPOUT, TARGET_MODULES,
    BATCH_SIZE, GRAD_ACCUM, WARMUP_RATIO,
)


def get_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    elif torch.cuda.is_available():
        return "cuda"
    return "cpu"


def build_dataset_from_conversations():
    convs_path = os.path.join(CONVERSATIONS_DIR, "conversations.jsonl")
    if not os.path.exists(convs_path):
        print(f"[AUTO] No hay conversaciones en {convs_path}")
        return None

    print(f"[AUTO] Cargando conversaciones desde {convs_path}")
    with open(convs_path, "r") as f:
        all_convs = [json.loads(line) for line in f if line.strip()]

    if len(all_convs) < MIN_CONVERSATIONS_FOR_TRAIN:
        print(f"[AUTO] Solo {len(all_convs)}/{MIN_CONVERSATIONS_FOR_TRAIN} conversaciones. Entrenamiento no necesario aún.")
        return None

    dataset = []
    for conv in all_convs:
        msgs = conv["messages"]
        has_system = any(m["role"] == "system" for m in msgs)

        if has_system:
            filtered = [m for m in msgs if m["role"] != "system"]
            dataset.append({"messages": [{"role": "system", "content": CHARACTER_SYSTEM_PROMPT}] + filtered})
        else:
            dataset.append({"messages": [{"role": "system", "content": CHARACTER_SYSTEM_PROMPT}] + msgs})

    dataset_file = os.path.join(CONVERSATIONS_DIR, "dataset_auto.jsonl")
    with open(dataset_file, "w") as f:
        for example in dataset:
            f.write(json.dumps(example, ensure_ascii=False) + "\n")

    print(f"[AUTO] Dataset generado: {len(dataset)} ejemplos → {dataset_file}")
    return dataset_file


def train(dataset_file: str):
    print(f"\n[AUTO] === Iniciando fine-tuning automático para {CHARACTER_NAME} ===")

    DEVICE = get_device()

    try:
        from unsloth import FastLanguageModel
        UNSLOTH_AVAILABLE = True
    except ImportError:
        UNSLOTH_AVAILABLE = False
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    from datasets import load_dataset
    from trl import SFTTrainer, SFTConfig

    # ── Cargar modelo base o adaptadores existentes ──
    if os.path.exists(os.path.join(OUTPUT_DIR, "adapter_config.json")):
        print(f"[AUTO] Continuando entrenamiento desde adaptadores existentes: {OUTPUT_DIR}")
        if UNSLOTH_AVAILABLE:
            model, tokenizer = FastLanguageModel.from_pretrained(
                model_name=OUTPUT_DIR,
                max_seq_length=MAX_SEQ_LEN,
                dtype=None,
                load_in_4bit=True,
            )
        else:
            tokenizer = AutoTokenizer.from_pretrained(OUTPUT_DIR)
            from transformers import BitsAndBytesConfig

            if DEVICE == "mps":
                print("[INFO] Cargando modelo base en FP16 en MPS")
                base = AutoModelForCausalLM.from_pretrained(
                    MODEL_ID, torch_dtype=torch.float16, device_map="mps",
                )
            else:
                base = AutoModelForCausalLM.from_pretrained(
                    MODEL_ID, torch_dtype=torch.float16, device_map="auto",
                )
            from peft import PeftModel
            model = PeftModel.from_pretrained(base, OUTPUT_DIR)
    else:
        print(f"[AUTO] No hay adaptadores previos. Entrenando desde {MODEL_ID}")
        if UNSLOTH_AVAILABLE:
            model, tokenizer = FastLanguageModel.from_pretrained(
                model_name=MODEL_ID,
                max_seq_length=MAX_SEQ_LEN,
                dtype=None,
                load_in_4bit=True,
            )
        else:
            from transformers import BitsAndBytesConfig
            tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

            if DEVICE == "mps":
                print("[INFO] Cargando modelo en FP16 en MPS")
                model = AutoModelForCausalLM.from_pretrained(
                    MODEL_ID, torch_dtype=torch.float16, device_map="mps",
                )
            elif DEVICE == "cpu":
                bnb_config = BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16,
                )
                model = AutoModelForCausalLM.from_pretrained(
                    MODEL_ID, quantization_config=bnb_config, device_map="cpu",
                )
            else:
                bnb_config = BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
                )
                model = AutoModelForCausalLM.from_pretrained(
                    MODEL_ID, quantization_config=bnb_config, device_map="auto",
                )
                model = prepare_model_for_kbit_training(model)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ── Aplicar/configurar LoRA ──
    if UNSLOTH_AVAILABLE:
        model = FastLanguageModel.get_peft_model(
            model,
            r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
            target_modules=TARGET_MODULES, bias="none",
            use_gradient_checkpointing="unsloth", random_state=42,
        )
    else:
        from peft import LoraConfig, get_peft_model
        lora_config = LoraConfig(
            r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
            target_modules=TARGET_MODULES, bias="none", task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_config)
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable()

    model.print_trainable_parameters()

    # ── Dataset ──
    dataset = load_dataset("json", data_files=dataset_file, split="train")

    def format_fn(example):
        text = tokenizer.apply_chat_template(
            example["messages"], tokenize=False, add_generation_prompt=False,
        )
        return {"text": text}

    dataset = dataset.map(format_fn)
    print(f"[AUTO] Dataset: {len(dataset)} ejemplos")

    # ── Entrenamiento ──
    training_args = SFTConfig(
        output_dir=OUTPUT_DIR,
        num_train_epochs=AUTO_TRAIN_EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        warmup_ratio=WARMUP_RATIO,
        learning_rate=AUTO_TRAIN_LR,
        optim="adamw_torch",
        fp16=False,
        bf16=(DEVICE == "cuda"),
        logging_steps=1,
        gradient_checkpointing=True,
        dataloader_pin_memory=False,
        save_strategy="epoch",
        max_length=MAX_SEQ_LEN,
        dataset_text_field="text",
        packing=False,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=dataset,
        args=training_args,
    )

    print("[AUTO] Entrenando...")
    stats = trainer.train()
    print(f"[AUTO] Loss final: {stats.training_loss:.4f}")

    # ── Guardar ──
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"[✓] Adaptadores actualizados en: {OUTPUT_DIR}")


def reset_conversations():
    path = os.path.join(CONVERSATIONS_DIR, "conversations.jsonl")
    if os.path.exists(path):
        backup = path + ".bak"
        os.rename(path, backup)
        print(f"[AUTO] Conversaciones respaldadas a {backup}")
    print("[AUTO] Las conversaciones usadas para entrenar se reinician (el índice FAISS se reconstruirá)")


def export_to_gguf():
    print("[AUTO] Ejecutando export.py para generar GGUF...")
    sys.path.insert(0, os.path.dirname(__file__))
    import importlib
    spec = importlib.util.spec_from_file_location("export", os.path.join(os.path.dirname(__file__), "export.py"))
    export_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(export_module)

    merged = export_module.merge_lora_with_base()
    f16 = export_module.convert_to_gguf_f16(merged)
    if f16:
        final = export_module.quantize_gguf(f16)
        if final:
            mf = export_module.create_ollama_modelfile(final)
            print(f"\n[AUTO] Para actualizar en Ollama:")
            print(f"  cd {GGUF_DIR}")
            print(f"  ollama create {CHARACTER_NAME.lower().replace(' ', '-')} -f Modelfile")
            print(f"  ollama run {CHARACTER_NAME.lower().replace(' ', '-')}")


if __name__ == "__main__":
    print(f"[AUTO] === Auto-train: {CHARACTER_NAME} ===")

    dataset_file = build_dataset_from_conversations()
    if dataset_file is None:
        print(f"[AUTO] No hay suficientes conversaciones nuevas para entrenar.")
        print(f"[AUTO] Se necesitan al menos {MIN_CONVERSATIONS_FOR_TRAIN}.")
        sys.exit(0)

    train(dataset_file)
    reset_conversations()

    respuesta = input(f"\n[AUTO] ¿Exportar a GGUF y actualizar Ollama? (s/N): ").strip().lower()
    if respuesta == "s":
        export_to_gguf()
    else:
        print(f"[AUTO] Para exportar manualmente: python export.py")
