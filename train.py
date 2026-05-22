"""
train.py — SFT con QLoRA para MacBook Pro M-series (16 GB RAM unificada)

Pipeline:
  Modelo base 4-bit (QLoRA)
    → Adaptadores LoRA (solo estos se entrenan)
      → SFTTrainer (TRL)
        → Guardado de adaptadores (.safetensors)

Librerías clave:
  unsloth   — carga optimizada + implementación de LoRA
  peft      — Parameter-Efficient Fine-Tuning (estándar HuggingFace)
  trl       — SFTTrainer, loop de entrenamiento supervizado
  transformers — tokenizer, modelo base
"""

import os
import torch
from datasets import load_dataset

from config import (
    MODEL_ID, DATASET_FILE, OUTPUT_DIR, MAX_SEQ_LEN,
    LORA_R, LORA_ALPHA, LORA_DROPOUT, TARGET_MODULES,
    BATCH_SIZE, GRAD_ACCUM, LEARNING_RATE, EPOCHS, WARMUP_RATIO,
)

def get_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    elif torch.cuda.is_available():
        return "cuda"
    return "cpu"

DEVICE = get_device()
print(f"[INFO] Dispositivo: {DEVICE}")

try:
    from unsloth import FastLanguageModel
    UNSLOTH_AVAILABLE = True
    print("[INFO] Unsloth disponible")
except ImportError:
    UNSLOTH_AVAILABLE = False
    print("[WARN] Unsloth no disponible — usando transformers + peft")
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

from trl import SFTTrainer, SFTConfig


# ─────────────────────────────────────────────────────────────
# 3. CARGA DEL MODELO EN 4-BIT (QLoRA)
# ─────────────────────────────────────────────────────────────
def load_model_and_tokenizer():
    """
    QLoRA (Quantized LoRA):
      - El modelo BASE se cuantiza a 4 bits → ocupa ~25% de la RAM original.
        Un Llama 3.2 1B en FP16 pesa ~2 GB; en 4-bit NF4 pesa ~0.5 GB.
      - Los ADAPTADORES LoRA viven en bfloat16 (alta precisión).
      - El gradiente fluye: input → [modelo congelado 4-bit] → [LoRA bf16] → loss.

    Tipo de cuantización NF4 (Normal Float 4-bit):
      Diseñado específicamente para LLMs: la distribución de pesos de un
      transformer es aproximadamente normal (gaussiana). NF4 usa más
      "intervalos de cuantización" cerca del cero (donde hay más pesos)
      y menos en los extremos → menor error de cuantización.

    Double quantization:
      Cuantiza también las constantes de cuantización (los "scales"),
      ahorrando ~0.4 bits adicionales por parámetro.
    """
    if UNSLOTH_AVAILABLE:
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name     = MODEL_ID,
            max_seq_length = MAX_SEQ_LEN,
            dtype          = None,       # Auto: bfloat16 en MPS/CUDA moderno
            load_in_4bit   = True,
        )
    else:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

        if DEVICE == "mps":
            # bitsandbytes 4-bit sigue siendo frágil en Apple Silicon. Para
            # validar el pipeline en Mac usamos el modelo base en FP16 + LoRA.
            model = AutoModelForCausalLM.from_pretrained(
                MODEL_ID,
                dtype = torch.float16,
            )
            model.to("mps")
        elif DEVICE == "cpu":
            model = AutoModelForCausalLM.from_pretrained(
                MODEL_ID,
                dtype = torch.float32,
            )
        else:
            # CUDA: mantenemos QLoRA 4-bit.
            bnb_config = BitsAndBytesConfig(
                load_in_4bit              = True,
                bnb_4bit_use_double_quant = True,
                bnb_4bit_quant_type       = "nf4",
                bnb_4bit_compute_dtype    = torch.bfloat16,
            )
            model = AutoModelForCausalLM.from_pretrained(
                MODEL_ID,
                quantization_config = bnb_config,
                device_map          = "auto",
            )
            # Prepara el modelo cuantizado para recibir gradientes en LoRA.
            # Activa los hooks necesarios para que el backward pass funcione
            # con pesos congelados en 4-bit.
            model = prepare_model_for_kbit_training(model)

        model.config.use_cache = False

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return model, tokenizer


# ─────────────────────────────────────────────────────────────
# 4. APLICAR ADAPTADORES LORA
# ─────────────────────────────────────────────────────────────
def apply_lora(model):
    """
    LoRA (Low-Rank Adaptation) — idea central:

    Una capa lineal tiene una matriz de pesos W de dimensión (d × d).
    Actualizar W directamente requiere gradientes de tamaño d².

    LoRA añade: ΔW = B × A   donde A ∈ R^(r×d) y B ∈ R^(d×r), r << d
    Durante el entrenamiento solo A y B son entrenables; W permanece congelada.

    Ejemplo con d=4096, r=16:
      W original : 4096 × 4096 = 16.7 M parámetros
      A + B (LoRA): 4096×16 + 16×4096 = 131 K parámetros (0.8% del total)

    Esto permite entrenar en hardware modesto manteniendo capacidad de adaptación.
    """
    if UNSLOTH_AVAILABLE:
        model = FastLanguageModel.get_peft_model(
            model,
            r                          = LORA_R,
            lora_alpha                 = LORA_ALPHA,
            lora_dropout               = LORA_DROPOUT,
            target_modules             = TARGET_MODULES,
            bias                       = "none",
            # "unsloth" usa gradient checkpointing con recomputación
            # selectiva, más eficiente que el estándar de PyTorch.
            use_gradient_checkpointing = "unsloth",
            random_state               = 42,
        )
    else:
        lora_config = LoraConfig(
            r              = LORA_R,
            lora_alpha     = LORA_ALPHA,
            lora_dropout   = LORA_DROPOUT,
            target_modules = TARGET_MODULES,
            bias           = "none",
            task_type      = "CAUSAL_LM",
        )
        model = get_peft_model(model, lora_config)
        model.enable_input_require_grads()
        if DEVICE != "mps":
            # Gradient Checkpointing:
            # En un transformer normal, el backward pass necesita guardar las
            # activaciones de CADA capa durante el forward para calcular gradientes.
            # Checkpointing descarta esas activaciones y las RECALCULA on-demand.
            # Trade-off: ~30% más tiempo de cómputo, ~60% menos uso de RAM.
            model.gradient_checkpointing_enable()

    model.print_trainable_parameters()
    return model


# ─────────────────────────────────────────────────────────────
# 5. PREPARACIÓN DEL DATASET
# ─────────────────────────────────────────────────────────────
def load_and_format_dataset(tokenizer):
    """
    Cada modelo tiene un "chat template" propio que define cómo se
    formatean los mensajes system/user/assistant en texto plano.

    Llama 3.2 usa el formato ChatML:
      <|im_start|>system
      Eres AXIOM-7...<|im_end|>
      <|im_start|>user
      ¿Estado del soporte vital?<|im_end|>
      <|im_start|>assistant
      Estado crítico...<|im_end|>

    apply_chat_template() aplica ese formato automáticamente
    a partir del campo "messages" del dataset.
    """
    dataset = load_dataset("json", data_files=DATASET_FILE, split="train")

    def format_conversation(example):
        text = tokenizer.apply_chat_template(
            example["messages"],
            tokenize              = False,
            add_generation_prompt = False,
        )
        return {"text": text}

    dataset = dataset.map(format_conversation)
    print(f"[INFO] Dataset: {len(dataset)} ejemplos")
    print(f"[INFO] Ejemplo formateado (primeros 400 chars):\n{dataset[0]['text'][:400]}\n")
    return dataset


# ─────────────────────────────────────────────────────────────
# 6. ENTRENAMIENTO CON SFTTRAINER
# ─────────────────────────────────────────────────────────────
def train(model, tokenizer, dataset):
    """
    SFTTrainer (Supervised Fine-Tuning Trainer) de la librería TRL.

    "Supervised" significa que el modelo aprende a predecir el token siguiente
    para las respuestas del assistant, usando el texto del dataset como
    supervisión (ground truth). No hay RLHF ni reward model aquí.

    Gradient Accumulation:
      Con batch=1 y grad_accum=8, el optimizador no actualiza pesos en
      cada paso. Acumula gradientes durante 8 pasos y luego hace un update.
      Matemáticamente equivalente a batch=8, pero con pico de RAM de batch=1.
    """
    training_args = SFTConfig(
        output_dir                  = OUTPUT_DIR,
        num_train_epochs            = EPOCHS,
        per_device_train_batch_size = BATCH_SIZE,
        gradient_accumulation_steps = GRAD_ACCUM,
        warmup_ratio                = WARMUP_RATIO,
        learning_rate               = LEARNING_RATE,
        optim                       = "adamw_torch",
        fp16                        = False,                  # El dtype se define al cargar el modelo.
        bf16                        = (DEVICE == "cuda"),     # Evita mixed precision no soportado en MPS.
        logging_steps               = 5,
        gradient_checkpointing      = (DEVICE != "mps"),
        dataloader_pin_memory       = False,
        save_strategy               = "epoch",
        max_length                  = MAX_SEQ_LEN,
        dataset_text_field          = "text",
        packing                     = False,                  # Packing concatena ejemplos para mayor eficiencia,
                                                              # pero complica el análisis educativo. Desactivado.
        report_to                   = "none",
    )

    trainer = SFTTrainer(
        model            = model,
        processing_class = tokenizer,
        train_dataset    = dataset,
        args             = training_args,
    )

    print("[INFO] Iniciando entrenamiento SFT...")
    stats = trainer.train()
    print(f"[INFO] Completado — loss final: {stats.training_loss:.4f}")
    return trainer


# ─────────────────────────────────────────────────────────────
# 7. GUARDADO DE ADAPTADORES LORA
# ─────────────────────────────────────────────────────────────
def save_adapters(model, tokenizer):
    """
    save_pretrained() en un modelo PEFT guarda SOLO los adaptadores LoRA,
    NO el modelo base (que puede descargarse de HuggingFace cuando se necesite).

    Archivos generados:
      adapter_config.json        — arquitectura LoRA (r, alpha, target_modules)
      adapter_model.safetensors  — pesos de A y B para cada capa (pocos MB)
      tokenizer.json             — necesario para export.py
      special_tokens_map.json
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"\n[✓] Adaptadores guardados en: {OUTPUT_DIR}")
    print("    → Ejecuta export.py para convertir a GGUF")


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    model, tokenizer = load_model_and_tokenizer()
    model            = apply_lora(model)
    dataset          = load_and_format_dataset(tokenizer)
    trainer          = train(model, tokenizer, dataset)
    save_adapters(model, tokenizer)


# ─────────────────────────────────────────────────────────────
# EXPLICACIÓN TÉCNICA: r (rank) y lora_alpha
# ─────────────────────────────────────────────────────────────
#
# ┌─ r (rank) ──────────────────────────────────────────────────┐
# │ Controla la "capacidad" del adaptador.                      │
# │                                                             │
# │ r=4  → matrices A y B muy pequeñas → poco cambio posible   │
# │         útil para tareas simples (cambio de tono/estilo)    │
# │ r=16 → balance estándar para personalidad de NPC           │
# │ r=64 → mayor capacidad, mayor RAM, para tareas complejas   │
# │         (razonamiento, coding, matemáticas)                 │
# │                                                             │
# │ Parámetros entrenables ∝ 2 × d × r × num_capas             │
# └─────────────────────────────────────────────────────────────┘
#
# ┌─ lora_alpha ────────────────────────────────────────────────┐
# │ Factor de escala aplicado a la actualización:               │
# │                                                             │
# │   W_final = W_frozen + (B × A) × (lora_alpha / r)          │
# │                                                             │
# │ Con alpha=32, r=16: el factor de escala es 32/16 = 2.0      │
# │                                                             │
# │ Intuición: alpha/r es cuánto "peso" tienen los adaptadores  │
# │ respecto al modelo base. alpha=r → escala 1.0 (neutro).     │
# │ alpha=2r → escala 2.0 (los adaptadores influyen el doble).  │
# │                                                             │
# │ Convención alpha = 2×r es un punto de partida seguro.       │
# │ Si el modelo "olvida" demasiado el base, baja alpha.        │
# │ Si no aprende suficientemente la personalidad, súbelo.      │
# └─────────────────────────────────────────────────────────────┘
