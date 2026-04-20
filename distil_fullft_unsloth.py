from unsloth import FastLanguageModel
import os
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoTokenizer, TrainingArguments, Trainer
#from trl import SFTTrainer, SFTConfig
import wandb
import yaml
from huggingface_hub import HfApi, login

# Configuration
config = {
    "project_name": "distil-logits-fullft-unsloth",
    "run_name": "qwen-distillation-fullft",
    "wandb_token" : "268f80a69fb1921adca3a3d65d7960007c651960",
    "dataset": {
        "name": "VanCan23/fever_edited_distill",
        "split": ["train", "validation"],
        # "num_samples": 1000, # Uncomment to limit samples
        "seed": 42
    },
    "models": {
        "teacher": "unsloth/Qwen2-7B-Instruct",
        "student": "unsloth/Qwen2-0.5B-Instruct" # thay bằng : unsloth/Qwen2-1.5B-Instruct nếu dùng 1.5B
    },
    "tokenizer": {
        "max_length": 4096,
        "chat_template": "{% for message in messages %}{% if loop.first and messages[0]['role'] != 'system' %}{{ '<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n' }}{% endif %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
    },
    "unsloth": {
        "max_seq_length": 4096,
        "load_in_4bit": False,  # Full precision for full fine-tuning
        "dtype": torch.bfloat16,  # Use bfloat16 for efficiency
        "use_gradient_checkpointing": "unsloth",  # Unsloth's optimized checkpointing
    },
    "training": {
        "output_dir": "./results_fullft",
        "num_train_epochs": 3,
        "per_device_train_batch_size": 1,  # Smaller for full fine-tuning
        "gradient_accumulation_steps": 8,
        "learning_rate": 2e-4,  # Lower LR for full fine-tuning
        "weight_decay": 0.05,
        "warmup_ratio": 0.1,
        "lr_scheduler_type": "cosine",
        "optim": "adamw_torch_fused",  # Fastest optimizer for full FT
        "resume_from_checkpoint": None,
        "fp16": False,
        "bf16": True,
        "max_grad_norm": 1.0,
        "warmup_steps": 10,
        "group_by_length": True,
        "report_to": "wandb",
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss",
        "gradient_checkpointing": True,

        "logging_steps": 200,
        "save_strategy" : "steps",
        "save_steps": 800,
        "eval_strategy" : "steps",
        "eval_steps": 800,
        "save_total_limit": 3,

        "push_to_hub" : True,
        "hub_model_id" : "VanCan23/distill_checkpoint",
        "hub_strategy" : "checkpoint"
          # Essential for memory
    },
    "distillation": {
        "temperature": 2.0,
        "alpha": 0.5
    },
    "model_config": {
        "use_flash_attention": True  # Keep flash attention
    },
    "huggingface": {
        "push_to_hub": True,
        "hub_model_id": "VanCan23/qwen-1.5b-distilled-fullft",  # Change this!
        "hub_token": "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",  # Leave None to use HF_TOKEN env variable
        "private": False,
        "commit_message": "Full fine-tuning complete - distilled model",
    },
    # "spectrum": {
    #     "layers_to_unfreeze": "/workspace/spectrum/snr_results.yaml"
    # }
}

# Login and Initialize WandB
wandb.login( key=config['wandb_token'])
wandb.init(
    project=config["project_name"],
    name=config["run_name"],
    config=config,
    tags=["distillation", "unsloth", "full-finetuning", "qwen"]
)

# Login to HuggingFace Hub
if config["huggingface"]["push_to_hub"]:
    print("Logging in to HuggingFace Hub...")
    if config["huggingface"]["hub_token"]:
        login(token=config["huggingface"]["hub_token"])
    else:
        login()  # Use cached credentials or HF_TOKEN env var
    print(f"✓ Will push model to: {config['huggingface']['hub_model_id']}")

os.environ['WANDB_PROJECT'] = config["project_name"]

print("Loading dataset...")
train_dataset = load_dataset(config["dataset"]["name"], split=config["dataset"]["split"][0])
val_dataset = load_dataset(config["dataset"]["name"], split=config["dataset"]["split"][1])
#train_dataset = train_dataset.shuffle(seed=config["dataset"]["seed"])
if "num_samples" in config["dataset"]:
    train_dataset = train_dataset.select(range(config["dataset"]["num_samples"]))

print(f"Train Dataset loaded: {len(train_dataset)} samples")
print(f"Validation Dataset loaded: {len(val_dataset)} samples")

# Load tokenizers
print("Loading tokenizers...")
teacher_tokenizer = AutoTokenizer.from_pretrained(config["models"]["teacher"])

# Load student model with Unsloth (NO LoRA - Full Fine-tuning)
print("Loading student model with Unsloth optimizations...")
student_model, student_tokenizer = FastLanguageModel.from_pretrained(
    model_name=config["models"]["student"],
    max_seq_length=config["unsloth"]["max_seq_length"],
    load_in_4bit=config["unsloth"]["load_in_4bit"],
    dtype=config["unsloth"]["dtype"],
)

# IMPORTANT: We do NOT call get_peft_model() for full fine-tuning!
# Just enable gradient checkpointing for memory efficiency
if config["unsloth"]["use_gradient_checkpointing"]:
    FastLanguageModel.for_training(student_model)  # Prepare for training with Unsloth optimizations

print("✓ Student model loaded for FULL FINE-TUNING (all parameters trainable)")

# Apply chat template
student_tokenizer.chat_template = config["tokenizer"]["chat_template"]

# Load teacher model
print("Loading teacher model...")
teacher_model, _ = FastLanguageModel.from_pretrained(
    model_name=config["models"]["teacher"],
    max_seq_length=config["unsloth"]["max_seq_length"],
    load_in_4bit=config["unsloth"]["load_in_4bit"],
    dtype=config["unsloth"]["dtype"],
)

teacher_model.eval()
for param in teacher_model.parameters():
    param.requires_grad = False

print("✓ Teacher model loaded (frozen for inference)")

# Check trainable parameters
trainable_params = sum(p.numel() for p in student_model.parameters() if p.requires_grad)
all_params = sum(p.numel() for p in student_model.parameters())
print(f"\nTrainable parameters: {trainable_params:,} / {all_params:,} ({100 * trainable_params / all_params:.2f}%)")
wandb.config.update({"trainable_params": trainable_params, "all_params": all_params})

'''def sharegpt_format(example):
    conversations = example['conversations']
    message = []
    
    if isinstance(conversations, list):
        for conversation in conversations:
            if isinstance(conversation, dict):
                if conversation.get('from') == 'human':
                    message.append({"role": "user", "content": conversation.get('value', '')})
                elif conversation.get('from') == 'gpt':
                    message.append({"role": "assistant", "content": conversation.get('value', '')})
                elif conversation.get('from') == 'system':
                    message.insert(0, {"role": "system", "content": conversation.get('value', '')})

    if not any(msg.get('role') == 'system' for msg in message):
        message.insert(0, {"role": "system", "content": "You are a helpful assistant."})

    text = student_tokenizer.apply_chat_template(message, tokenize=False, add_generation_prompt=False)
    return {"text": text}

print("Preprocessing dataset...")
original_columns = dataset.column_names
dataset = dataset.map(sharegpt_format, remove_columns=original_columns)'''

def tokenize_function(examples):
    # return student_tokenizer(
    #     examples["text"], 
    #     truncation=True, 
    #     max_length=config["tokenizer"]["max_length"], 
    #     padding="max_length"
    # )
    outputs = student_tokenizer(
        examples["text"], 
        truncation=True, 
        max_length=config["tokenizer"]["max_length"], 
        padding="max_length"
    )
    # ← QUAN TRỌNG: Thêm labels cho Trainer
    outputs["labels"] = outputs["input_ids"].copy()
    return outputs

tokenized_train_dataset = train_dataset.map(
    tokenize_function, 
    batched=True, 
    num_proc=4, 
    remove_columns=["text"]
)
tokenized_val_dataset = val_dataset.map(
    tokenize_function, 
    batched=True, 
    num_proc=4, 
    remove_columns=["text"]
)
# tokenized_dataset = tokenized_dataset.train_test_split(test_size=0.1, seed=config["dataset"]["seed"])
tokenized_train_dataset.set_format(type='torch', columns=['input_ids', 'attention_mask', 'labels']) # code gốc k có 2 dòng set_format() này
tokenized_val_dataset.set_format(type='torch', columns=['input_ids', 'attention_mask', 'labels'])

'''print(f"Training samples: {len(tokenized_dataset['train'])}")
print(f"Validation samples: {len(tokenized_dataset['test'])}")'''

# Optional: Spectrum layer freezing
if "spectrum" in config and "layers_to_unfreeze" in config["spectrum"]:
    print("Applying Spectrum layer freezing...")
    def freeze_student_spectrum(model, unfrozen_layers_file):
        with open(unfrozen_layers_file, 'r') as file:
            unfrozen_layers = yaml.safe_load(file)['unfrozen_parameters']
        
        frozen_count = 0
        unfrozen_count = 0
        for name, param in model.named_parameters():
            if not any(layer in name for layer in unfrozen_layers):
                param.requires_grad = False
                frozen_count += 1
            else:
                param.requires_grad = True
                unfrozen_count += 1
        
        print(f"✓ Frozen {frozen_count} parameters, unfrozen {unfrozen_count} parameters")
        
        # Update trainable params count
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        print(f"Trainable after Spectrum: {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)")
        wandb.config.update({"spectrum_trainable_params": trainable})

    freeze_student_spectrum(student_model, config["spectrum"]["layers_to_unfreeze"])
else:
    print("No Spectrum configuration - all layers trainable")

def pad_logits(student_logits, teacher_logits):
    # Safety check
    if student_logits is None or teacher_logits is None: 
        raise ValueError(
            f"Logits cannot be None!  "
            f"Student: {type(student_logits)}, Teacher: {type(teacher_logits)}"
        )
    
    student_size = student_logits.size(-1)
    teacher_size = teacher_logits.size(-1)
    
    if student_size < teacher_size:
        # Pad student logits
        pad_size = teacher_size - student_size
        student_logits = F.pad(student_logits, (0, pad_size), value=float('-inf'))
    elif teacher_size < student_size: 
        # Pad teacher logits  
        pad_size = student_size - teacher_size
        teacher_logits = F.pad(teacher_logits, (0, pad_size), value=float('-inf'))
    
    return student_logits, teacher_logits
'''def pad_logits(student_logits, teacher_logits):
    student_size, teacher_size = student_logits.size(-1), teacher_logits.size(-1)
    if student_size != teacher_size:
        pad_size = abs(student_size - teacher_size)
        pad_tensor = torch.zeros(
            (*teacher_logits.shape[:-1], pad_size), 
            dtype=teacher_logits.dtype, 
            device=teacher_logits.device
        )
        if student_size < teacher_size:
            return torch.cat([student_logits, pad_tensor], dim=-1), teacher_logits
        else:
            return student_logits, torch.cat([teacher_logits, pad_tensor], dim=-1)
    return student_logits, teacher_logits'''

'''class LogitsTrainer(Trainer): # code gốc là SFTTrainer
    def __init__(self, *args, teacher_model=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.teacher_model = teacher_model
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        device = next(model.parameters()).device
        inputs = {k: v.to(device) if hasattr(v, 'to') else v for k, v in inputs.items()}
        self.teacher_model = self.teacher_model.to(device)
        
        student_model = model.module if hasattr(model, 'module') else model
        teacher_model = self.teacher_model.module if hasattr(self.teacher_model, 'module') else self.teacher_model

        student_outputs = student_model(**inputs) 
        with torch.no_grad():
            teacher_outputs = teacher_model(**inputs) 

        custom_loss, kd_loss, ce_loss = self.distillation_loss(
            model, 
            student_outputs.logits, 
            teacher_outputs.logits, 
            inputs, 
            student_outputs.loss
        )
        
        # Enhanced WandB logging
        if self.state.global_step % config["training"]["logging_steps"] == 0:
            wandb.log({
                "train/total_loss": custom_loss.item(),
                "train/kd_loss": kd_loss.item(),
                "train/ce_loss": ce_loss.item(),
                "train/kd_weight": config["distillation"]["alpha"],
                "train/ce_weight": 1 - config["distillation"]["alpha"],
                "train/temperature": config["distillation"]["temperature"],
                "train/learning_rate": self.optimizer.param_groups[0]['lr'],
                "train/epoch": self.state.epoch,
                "train/global_step": self.state.global_step,
            }, step=self.state.global_step)
        
        return (custom_loss, student_outputs) if return_outputs else custom_loss

    def distillation_loss(self, model, student_logits, teacher_logits, inputs, original_loss):
        device = next(model.parameters()).device
        student_logits, teacher_logits = pad_logits(
            student_logits.to(device), 
            teacher_logits.to(device)
        )
        
        temperature = config["distillation"]["temperature"]
        alpha = config["distillation"]["alpha"]
        
        student_logits_scaled = student_logits / temperature
        teacher_logits_scaled = teacher_logits / temperature

        loss_kd = F.kl_div(
            F.log_softmax(student_logits_scaled, dim=-1),
            F.softmax(teacher_logits_scaled, dim=-1),
            reduction='batchmean'
        ) * (temperature ** 2) / config["tokenizer"]["max_length"]

        combined_loss = alpha * loss_kd + (1 - alpha) * original_loss
        
        return combined_loss, loss_kd, original_loss'''

class LogitsTrainer(Trainer):
    def __init__(self, *args, teacher_model=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.teacher_model = teacher_model
    
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        device = next(model.parameters()).device
        inputs = {k: v.to(device) if hasattr(v, 'to') else v for k, v in inputs.items()}
        self.teacher_model = self.teacher_model.to(device)
        
        student_model = model.module if hasattr(model, 'module') else model
        teacher_model = self.teacher_model.module if hasattr(self.teacher_model, 'module') else self.teacher_model

        # ====== FIX:  Tách labels ra để đảm bảo logits được trả về ======
        labels = inputs.pop("labels", None)
        
        # Forward pass để lấy logits
        student_outputs = student_model(**inputs)
        with torch.no_grad():
            teacher_outputs = teacher_model(**inputs)
        
        # ====== DEBUG: Kiểm tra outputs ======
        if student_outputs.logits is None:
            raise ValueError("Student model returned None logits!  Check model configuration.")
        if teacher_outputs.logits is None:
            raise ValueError("Teacher model returned None logits! Check model configuration.")
        
        # Tính CE loss manually nếu cần
        if labels is not None:
            # Shift logits và labels cho causal LM
            shift_logits = student_outputs. logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            
            # Tính Cross-Entropy loss
            loss_fct = torch.nn.CrossEntropyLoss(ignore_index=-100)
            ce_loss = loss_fct(
                shift_logits.view(-1, shift_logits.size(-1)), 
                shift_labels.view(-1)
            )
        else:
            ce_loss = torch.tensor(0.0, device=device)

        # Distillation loss
        custom_loss, kd_loss = self.distillation_loss(
            student_outputs.logits, 
            teacher_outputs.logits, 
            ce_loss
        )
        
        # Logging
        if self.state.global_step % config["training"]["logging_steps"] == 0:
            wandb.log({
                "train/total_loss": custom_loss.item(),
                "train/kd_loss": kd_loss.item(),
                "train/ce_loss": ce_loss.item(),
                "train/learning_rate": self.optimizer.param_groups[0]['lr'] if self.optimizer else 0,
                "train/global_step": self.state.global_step,
            }, step=self.state.global_step)
        
        # Đặt lại labels vào inputs (nếu cần cho return_outputs)
        inputs["labels"] = labels
        
        return (custom_loss, student_outputs) if return_outputs else custom_loss

    def distillation_loss(self, student_logits, teacher_logits, ce_loss):
        # Pad logits nếu vocab size khác nhau
        student_logits, teacher_logits = pad_logits(student_logits, teacher_logits)
        
        temperature = config["distillation"]["temperature"]
        alpha = config["distillation"]["alpha"]
        
        # KL Divergence loss
        student_logits_scaled = student_logits / temperature
        teacher_logits_scaled = teacher_logits / temperature

        loss_kd = F.kl_div(
            F.log_softmax(student_logits_scaled, dim=-1),
            F.softmax(teacher_logits_scaled, dim=-1),
            reduction='batchmean'
        ) * (temperature ** 2)

        # Combined loss
        combined_loss = alpha * loss_kd + (1 - alpha) * ce_loss
        
        return combined_loss, loss_kd        

# Training arguments
training_arguments = TrainingArguments(**config["training"])

print("\nCreating trainer...")
trainer = LogitsTrainer(
    model=student_model,
    train_dataset=tokenized_train_dataset,
    eval_dataset=tokenized_val_dataset,
    args=training_arguments,
    tokenizer= student_tokenizer,
    teacher_model=teacher_model, # code gốc k có dòng này
    # max_seq_length=config["tokenizer"]["max_length"],
    # dataset_text_field="text",
)


#trainer.teacher_model = teacher_model

print("\n" + "="*50)
print("🚀 Starting FULL FINE-TUNING with Unsloth optimizations")
print("="*50 + "\n")

# Train
trainer.train(resume_from_checkpoint=config["training"]["resume_from_checkpoint"])

print("\n✓ Training complete! Saving model...")
output_dir = config["training"]["output_dir"]
final_model_dir = f"{output_dir}/final_model"

# Save the complete model locally
trainer.save_model(output_dir)
print(f"✓ Model saved to: {output_dir}")

# Save in a clean format for inference
print("Saving model for inference...")
student_model.save_pretrained(final_model_dir)
student_tokenizer.save_pretrained(final_model_dir)
print(f"✓ Inference model saved to: {final_model_dir}")

# Push to HuggingFace Hub
if config["huggingface"]["push_to_hub"]:
    print(f"\n{'='*60}")
    print(f"📤 Pushing model to HuggingFace Hub...")
    print(f"{'='*60}\n")
    
    try:
        from huggingface_hub import HfApi
        api = HfApi(token=config["huggingface"]["hub_token"])
        
        # Create repo if it doesn't exist
        try:
            api.create_repo(
                repo_id=config["huggingface"]["hub_model_id"],
                private=config["huggingface"]["private"],
                exist_ok=True
            )
            print(f"✓ Repository ready: {config['huggingface']['hub_model_id']}")
        except Exception as e:
            print(f"Note: {e}")
        
        # Push the complete fine-tuned model
        print("\nUploading model files...")
        api.upload_folder(
            folder_path=final_model_dir,
            repo_id=config["huggingface"]["hub_model_id"],
            commit_message=config["huggingface"]["commit_message"],
        )
        
        print(f"\n✅ Successfully pushed to HuggingFace Hub!")
        print(f"\n📦 Your model is available at:")
        print(f"   🌟 https://huggingface.co/{config['huggingface']['hub_model_id']}")
        
        # Log to WandB
        wandb.log({
            "huggingface_model_url": f"https://huggingface.co/{config['huggingface']['hub_model_id']}",
        })
        
    except Exception as e:
        print(f"\n❌ Error pushing to HuggingFace Hub: {e}")
        print(f"Model is still saved locally in: {output_dir}")
        import traceback
        traceback.print_exc()

wandb.finish()
print("\n✅ All done! Check your WandB dashboard and HuggingFace profile.")
