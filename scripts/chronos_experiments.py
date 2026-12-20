# ==============================================================================
# Chronos (Zero-Shot, LoRA, & Full Fine-Tuning) Unified Experiment Pipeline (v2)
# Project: Satellite & Space Debris Orbit Error Forecasting (SGP4 Residuals)
# ==============================================================================
# Run in Google Colab with a T4 GPU:
#   !pip install -q chronos-forecasting peft transformers accelerate pandas pyarrow
#   %run chronos_experiments_unified-v2.py
#
# Key v2 improvements:
#   - Saves results to chronos_experiments_val.csv after EVERY single run
#   - Automatically skips experiments already saved in the CSV if Colab restarts
#   - Saves model checkpoints for Small_FullFT & Base_LoRA_plateau for test eval
#   - Frees GPU memory between runs to prevent T4 OOM errors
# ==============================================================================

import gc
import json
import os
import time
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from peft import LoraConfig, PeftModel, get_peft_model, TaskType
from chronos import ChronosPipeline

# ------------------------------------------------------------------------------
# 1. Configuration & Data Loading
# ------------------------------------------------------------------------------
DATA_DIR = "/content"
NORM_PATH = os.path.join(DATA_DIR, "normalization.json")
CHRONOS_PATH = os.path.join(DATA_DIR, "chronos_daily_series.parquet")
PAIRS_PATH = os.path.join(DATA_DIR, "pairs.parquet")

VAL_CSV = os.path.join(DATA_DIR, "chronos_experiments_val.csv")
TEST_CSV = os.path.join(DATA_DIR, "chronos_experiments_test.csv")
CKPT_DIR = os.path.join(DATA_DIR, "chronos_checkpoints")
os.makedirs(CKPT_DIR, exist_ok=True)

with open(NORM_PATH, "r") as f:
    norm_data = json.load(f)

y_std = np.array(norm_data["y_std"], dtype=np.float32)
y_mean = np.array(norm_data.get("y_mean", [0.0, 0.0, 0.0]), dtype=np.float32)

df_chronos = pd.read_parquet(CHRONOS_PATH)
df_pairs = pd.read_parquet(PAIRS_PATH)

# Ensure chronological order per object
df_chronos = df_chronos.sort_values(["norad", "date"]).reset_index(drop=True)
chronos_by_norad = {
    norad: group.reset_index(drop=True)
    for norad, group in df_chronos.groupby("norad")
}

train_pairs = df_pairs[df_pairs["split"] == "train"].copy()
val_pairs = df_pairs[df_pairs["split"] == "val"].copy()
test_pairs = df_pairs[df_pairs["split"] == "test"].copy()

print(
    f"Loaded {len(df_chronos):,} daily rows | "
    f"Pairs -> Train: {len(train_pairs):,}, Val: {len(val_pairs):,}, Test: {len(test_pairs):,}"
)


# ------------------------------------------------------------------------------
# 2. Incremental Save & Resume Helpers
# ------------------------------------------------------------------------------
def load_existing_experiments(csv_path):
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        return set(df["Experiment"].tolist()), df.to_dict("records")
    return set(), []


def save_result_row(csv_path, row_dict):
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        df = df[df["Experiment"] != row_dict["Experiment"]]
        df = pd.concat([df, pd.DataFrame([row_dict])], ignore_index=True)
    else:
        df = pd.DataFrame([row_dict])
    df.to_csv(csv_path, index=False)
    print(f"  -> [Saved] '{row_dict['Experiment']}' written to {csv_path}")


def cleanup_gpu(*objs):
    for obj in objs:
        del obj
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ------------------------------------------------------------------------------
# 3. Dataset & Collate Function
# ------------------------------------------------------------------------------
class OrbitErrorDataset(Dataset):
    """Builds (context_sequence, target_sequence) samples for R, T, N channels."""

    def __init__(self, pairs_df, series_dict, context_len=64, pred_len=64):
        self.samples = []
        for _, row in pairs_df.iterrows():
            df_obj = series_dict[row["norad"]]
            i = int(row["i"])
            start = max(0, i - context_len + 1)

            for col in ["resR", "resT", "resN"]:
                ctx = df_obj.loc[start:i, col].values.astype(np.float32)
                tgt = df_obj.loc[i + 1 : i + pred_len, col].values.astype(np.float32)
                if len(tgt) < pred_len:
                    pad_len = pred_len - len(tgt)
                    fill_val = tgt[-1] if len(tgt) > 0 else 0.0
                    tgt = np.concatenate(
                        [tgt, np.full(pad_len, fill_val, dtype=np.float32)]
                    )
                self.samples.append((ctx, tgt))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def collate_fn(batch):
    max_ctx = max(len(c) for c, _ in batch)
    ctxs, tgts = [], []
    for c, t in batch:
        pad = np.full(max_ctx - len(c), np.nan, dtype=np.float32)
        ctxs.append(np.concatenate([pad, c]))
        tgts.append(t)
    return torch.tensor(np.array(ctxs)), torch.tensor(np.array(tgts))


# ------------------------------------------------------------------------------
# 4. Evaluation Helpers (All 6 Proposal Metrics)
# ------------------------------------------------------------------------------
def compute_metrics(preds_km, targets_km, infer_ms=0.0):
    err = preds_km - targets_km
    mae_c = np.mean(np.abs(err), axis=0)
    rmse_c = np.sqrt(np.mean(err ** 2, axis=0))
    dist = np.sqrt(np.sum(err ** 2, axis=1))
    return {
        "R_MAE": float(mae_c[0]),
        "T_MAE": float(mae_c[1]),
        "N_MAE": float(mae_c[2]),
        "R_RMSE": float(rmse_c[0]),
        "T_RMSE": float(rmse_c[1]),
        "N_RMSE": float(rmse_c[2]),
        "3D_MAE": float(np.mean(dist)),
        "3D_RMSE": float(np.sqrt(np.mean(dist ** 2))),
        "Max_Err": float(np.max(dist)),
        "Infer_ms": float(infer_ms),
    }


def evaluate_sgp4_baseline(eval_pairs, name="Plain_SGP4"):
    """Plain SGP4 baseline corresponds to predicting zero error correction."""
    targets_km = eval_pairs[["eR", "eT", "eN"]].values
    zeros_km = np.zeros_like(targets_km)
    metrics = compute_metrics(zeros_km, targets_km, infer_ms=0.0)
    metrics["Experiment"] = name
    metrics["Sec_per_Epoch"] = 0.0
    return metrics


def evaluate_chronos(pipeline, eval_pairs, series_dict, context_len=64):
    pipeline.model.model.eval()
    preds = []
    t0 = time.perf_counter()

    with torch.no_grad():
        for _, row in eval_pairs.iterrows():
            df_obj = series_dict[row["norad"]]
            i = int(row["i"])
            dt_days = int(round(row["dt_days"]))
            start = max(0, i - context_len + 1) if context_len is not None else 0

            pred_coords = []
            for col in ["resR", "resT", "resN"]:
                ctx = torch.tensor(
                    df_obj.loc[start:i, col].values, dtype=torch.float32
                )
                fc = pipeline.predict(
                    ctx, prediction_length=dt_days, limit_prediction_length=False
                )
                pred_coords.append(fc[0, :, -1].mean().item())
            preds.append(pred_coords)

    infer_ms = ((time.perf_counter() - t0) * 1000.0) / len(eval_pairs)
    preds_km = np.array(preds) * y_std + y_mean
    targets_km = eval_pairs[["eR", "eT", "eN"]].values
    return compute_metrics(preds_km, targets_km, infer_ms=infer_ms)


def run_zeroshot(name, model_id, eval_pairs, context_len=64):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipeline = ChronosPipeline.from_pretrained(
        model_id, device_map=device, torch_dtype=torch.bfloat16
    )
    metrics = evaluate_chronos(
        pipeline, eval_pairs, chronos_by_norad, context_len=context_len
    )
    metrics["Experiment"] = name
    metrics["Sec_per_Epoch"] = 0.0
    print(
        f"[{name}] 3D MAE: {metrics['3D_MAE']:.4f} km | "
        f"3D RMSE: {metrics['3D_RMSE']:.4f} km | "
        f"Max: {metrics['Max_Err']:.4f} km | "
        f"Latency: {metrics['Infer_ms']:.2f} ms/query"
    )
    cleanup_gpu(pipeline)
    return metrics


# ------------------------------------------------------------------------------
# 5. Unified Training + Validation Runner (LoRA & Full Fine-Tuning)
# ------------------------------------------------------------------------------
def run_experiment(
    name,
    model_id="amazon/chronos-t5-small",
    use_lora=True,
    lora_r=16,
    context_len=64,
    lr=1e-3,
    schedule="cosine",
    data_frac=1.0,
    epochs=3,
    batch_size=32,
    save_ckpt=False,
):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipeline = ChronosPipeline.from_pretrained(
        model_id, device_map=device, torch_dtype=torch.bfloat16
    )
    pred_len = pipeline.model.config.prediction_length

    if use_lora:
        cfg = LoraConfig(
            task_type=TaskType.SEQ_2_SEQ_LM,
            r=lora_r,
            lora_alpha=2 * lora_r,
            lora_dropout=0.05,
            target_modules=["q", "v"],
        )
        pipeline.model.model = get_peft_model(pipeline.model.model, cfg)

    sub_train = (
        train_pairs.sample(frac=data_frac, random_state=42)
        if data_frac < 1.0
        else train_pairs
    )
    ds = OrbitErrorDataset(
        sub_train, chronos_by_norad, context_len=context_len, pred_len=pred_len
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)

    optimizer = torch.optim.AdamW(pipeline.model.model.parameters(), lr=lr)
    if schedule == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs
        )
    elif schedule == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=1
        )
    else:
        scheduler = None

    pipeline.model.model.train()
    epoch_times = []
    for ep in range(epochs):
        t0 = time.perf_counter()
        total_loss = 0.0
        for ctx_b, tgt_b in loader:
            optimizer.zero_grad()
            in_ids, attn, scale = pipeline.tokenizer.context_input_transform(ctx_b)
            labels, l_mask = pipeline.tokenizer.label_input_transform(tgt_b, scale)
            labels[l_mask == 0] = -100
            loss = pipeline.model.model(
                input_ids=in_ids.to(device),
                attention_mask=attn.to(device),
                labels=labels.to(device),
            ).loss
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(loader)
        if schedule == "cosine":
            scheduler.step()
        elif schedule == "plateau":
            scheduler.step(avg_loss)

        ep_s = time.perf_counter() - t0
        epoch_times.append(ep_s)
        print(f"[{name}] Epoch {ep + 1}/{epochs} | Loss: {avg_loss:.4f} | {ep_s:.1f}s")

    metrics = evaluate_chronos(
        pipeline, val_pairs, chronos_by_norad, context_len=context_len
    )
    metrics["Experiment"] = name
    metrics["Sec_per_Epoch"] = float(np.mean(epoch_times))
    print(
        f"[{name}] Val 3D MAE: {metrics['3D_MAE']:.4f} km | "
        f"3D RMSE: {metrics['3D_RMSE']:.4f} km | "
        f"Max: {metrics['Max_Err']:.4f} km"
    )

    if save_ckpt:
        ckpt_path = os.path.join(CKPT_DIR, name)
        os.makedirs(ckpt_path, exist_ok=True)
        pipeline.model.model.save_pretrained(ckpt_path)
        print(f"  -> [Checkpoint] Saved '{name}' to {ckpt_path}")

    cleanup_gpu(pipeline, ds, loader, optimizer)
    return metrics


def load_pipeline_for_test(model_id, ckpt_name=None):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipeline = ChronosPipeline.from_pretrained(
        model_id, device_map=device, torch_dtype=torch.bfloat16
    )
    if ckpt_name is not None:
        ckpt_path = os.path.join(CKPT_DIR, ckpt_name)
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(
                f"Checkpoint '{ckpt_path}' not found. Re-run '{ckpt_name}' with save_ckpt=True."
            )
        # Check if LoRA adapter or full T5 weights
        if os.path.exists(os.path.join(ckpt_path, "adapter_config.json")):
            pipeline.model.model = PeftModel.from_pretrained(
                pipeline.model.model, ckpt_path
            )
        else:
            from transformers import AutoModelForSeq2SeqLM

            pipeline.model.model = AutoModelForSeq2SeqLM.from_pretrained(
                ckpt_path, torch_dtype=torch.bfloat16
            ).to(device)
    return pipeline


# ------------------------------------------------------------------------------
# 6. Systematic Validation Sweep (Saves After Every Single Run)
# ------------------------------------------------------------------------------
if __name__ == "__main__":
    done_val, _ = load_existing_experiments(VAL_CSV)
    print(f"Already completed in {VAL_CSV}: {sorted(done_val)}")

    # Define all validation experiments in order
    # (name, runner_fn)
    val_plan = [
        ("Plain_SGP4", lambda: evaluate_sgp4_baseline(val_pairs, name="Plain_SGP4")),
        (
            "Small_ZeroShot",
            lambda: run_zeroshot(
                "Small_ZeroShot", "amazon/chronos-t5-small", val_pairs, context_len=64
            ),
        ),
        (
            "Base_ZeroShot",
            lambda: run_zeroshot(
                "Base_ZeroShot", "amazon/chronos-t5-base", val_pairs, context_len=64
            ),
        ),
        # LoRA Rank Sweep (r = 4, 16, 64)
        (
            "Small_LoRA_r4",
            lambda: run_experiment("Small_LoRA_r4", use_lora=True, lora_r=4, epochs=3),
        ),
        (
            "Small_LoRA_r16",
            lambda: run_experiment("Small_LoRA_r16", use_lora=True, lora_r=16, epochs=3),
        ),
        (
            "Small_LoRA_r64",
            lambda: run_experiment("Small_LoRA_r64", use_lora=True, lora_r=64, epochs=3),
        ),
        # Context Window & LR Schedule Sweep (Best r = 64)
        (
            "Small_LoRA_r64_ctx32",
            lambda: run_experiment(
                "Small_LoRA_r64_ctx32", lora_r=64, context_len=32, epochs=3
            ),
        ),
        (
            "Small_LoRA_r64_ctx128",
            lambda: run_experiment(
                "Small_LoRA_r64_ctx128", lora_r=64, context_len=128, epochs=3
            ),
        ),
        (
            "Small_LoRA_r64_constant",
            lambda: run_experiment(
                "Small_LoRA_r64_constant", lora_r=64, schedule="constant", epochs=3
            ),
        ),
        (
            "Small_LoRA_r64_plateau",
            lambda: run_experiment(
                "Small_LoRA_r64_plateau", lora_r=64, schedule="plateau", epochs=3
            ),
        ),
        # Training Data Fraction Sweep (10% and 50% vs 100%)
        (
            "Small_LoRA_r64_plateau_data10",
            lambda: run_experiment(
                "Small_LoRA_r64_plateau_data10",
                lora_r=64,
                schedule="plateau",
                data_frac=0.1,
                epochs=3,
            ),
        ),
        (
            "Small_LoRA_r64_plateau_data50",
            lambda: run_experiment(
                "Small_LoRA_r64_plateau_data50",
                lora_r=64,
                schedule="plateau",
                data_frac=0.5,
                epochs=3,
            ),
        ),
        # Full Fine-Tuning Without LoRA (Chronos-Small)
        (
            "Small_FullFT",
            lambda: run_experiment(
                "Small_FullFT",
                use_lora=False,
                lr=1e-4,
                schedule="cosine",
                epochs=3,
                save_ckpt=True,
            ),
        ),
        # Chronos-Base (200M) + LoRA (Winning Configuration)
        (
            "Base_LoRA_plateau",
            lambda: run_experiment(
                "Base_LoRA_plateau",
                model_id="amazon/chronos-t5-base",
                use_lora=True,
                lora_r=64,
                schedule="plateau",
                batch_size=16,
                epochs=3,
                save_ckpt=True,
            ),
        ),
    ]

    for exp_name, fn in val_plan:
        if exp_name in done_val:
            print(f"[Skip] '{exp_name}' already saved in {VAL_CSV}.")
            continue
        print(f"\n>>> Starting '{exp_name}'...")
        metrics = fn()
        save_result_row(VAL_CSV, metrics)

    val_df = pd.read_csv(VAL_CSV).sort_values("3D_RMSE")
    print("\n=== Validation Sweep Results (Sorted by 3D RMSE) ===")
    print(
        val_df[
            [
                "Experiment",
                "R_MAE",
                "T_MAE",
                "N_MAE",
                "3D_MAE",
                "3D_RMSE",
                "Max_Err",
                "Sec_per_Epoch",
                "Infer_ms",
            ]
        ].to_string(index=False)
    )

    # --------------------------------------------------------------------------
    # 7. Final Unseen Test Set Evaluation (Saves After Every Single Run)
    # --------------------------------------------------------------------------
    print("\n=== Final Test Set Evaluation (15% Test Split) ===")
    done_test, _ = load_existing_experiments(TEST_CSV)

    if "Plain_SGP4" not in done_test:
        m_sgp4_test = evaluate_sgp4_baseline(test_pairs, name="Plain_SGP4")
        save_result_row(TEST_CSV, m_sgp4_test)

    test_models = [
        ("Small_ZeroShot", "amazon/chronos-t5-small", None),
        ("Base_ZeroShot", "amazon/chronos-t5-base", None),
        ("Small_FullFT", "amazon/chronos-t5-small", "Small_FullFT"),
        ("Base_LoRA_plateau", "amazon/chronos-t5-base", "Base_LoRA_plateau"),
    ]

    for label, model_id, ckpt_name in test_models:
        if label in done_test:
            print(f"[Skip] Test eval for '{label}' already saved in {TEST_CSV}.")
            continue
        print(f">>> Evaluating '{label}' on Test Split...")
        pipe = load_pipeline_for_test(model_id, ckpt_name=ckpt_name)
        m_test = evaluate_chronos(pipe, test_pairs, chronos_by_norad, context_len=64)
        m_test["Experiment"] = label
        m_test["Sec_per_Epoch"] = 0.0
        save_result_row(TEST_CSV, m_test)
        cleanup_gpu(pipe)

    test_df = pd.read_csv(TEST_CSV).sort_values("3D_RMSE")
    print("\n=== Final Test Split Results (Sorted by 3D RMSE) ===")
    print(
        test_df[
            [
                "Experiment",
                "R_MAE",
                "T_MAE",
                "N_MAE",
                "R_RMSE",
                "T_RMSE",
                "N_RMSE",
                "3D_MAE",
                "3D_RMSE",
                "Max_Err",
                "Infer_ms",
            ]
        ].to_string(index=False)
    )
