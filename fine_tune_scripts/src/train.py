from models.diff_model import diff_model
from model_trainer import model_trainer
import os
# [Option A] Used to seed every process so the control and shifted runs see the same data order
import random
import numpy as np
import torch





def train():
    # [Option A] Which arm of the experiment this job is. Set from the SLURM script
    # (TIME_SHIFT=1.0 for the control run, TIME_SHIFT=2.0 for the shifted run) so the
    # same train.py is used for both runs and only this one value differs.
    time_shift = float(os.environ.get("TIME_SHIFT", "1.0"))

    # [Option A] Same seed for both runs: same data order and the same random t/noise
    # draws (the shift is a fixed transform of the same draws). Results are not bit-exact
    # on GPUs, but this removes most run-to-run randomness as a confound.
    seed = int(os.environ.get("SEED", "0"))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # [Option A] totalSteps is ABSOLUTE in this code (the checkpoint resumes at step
    # 675,000). Instead of writing 679_000 by hand, set the fine-tune length here and
    # totalSteps is computed after the checkpoint is loaded (see "Optional model loading").
    finetune_steps = 4_000
    # batchSize = 140 # Stage 1
    # batchSize = 40 # Stage 2
    # batchSize = 13 # Stage 3
    # [Option A] Per-GPU batch. A100 40GB: 16 with accumulation_steps = 2 (effective 32).
    #            A100 80GB: 32 with accumulation_steps = 1 (effective 32).
    # Effective batch per optimizer step = batchSize * accumulation_steps * (number of model GPUs)
    batchSize = 16
    accumulation_steps = 2
    inCh = 16

    # # Training with up to 16 GPUs
    # loader_to_model_gpu = {
    #         0: [2, 3, 4],
    #         1: [5, 6, 7],
    #         8: [10, 11, 12],
    #         9: [13, 14, 15],
    #         16: [18, 19, 20],
    #         17: [21, 22, 23],
    #         24: [26, 27, 28],
    #         25: [29, 30, 31],
    #     }

    # Training with only 2 GPUs
    # [Option A] One job = 2 GPUs: GPU 0 loads/encodes data (VAE, Gemma, ModernBERT, CLIP),
    # GPU 1 trains. With 4 GPUs you could use { 0: [1, 2, 3] } (3x faster, but the effective
    # batch also triples, so halve/third batchSize or accumulation_steps to keep it at 32),
    # or run the two arms at the same time as two separate 2-GPU jobs.
    loader_to_model_gpu = {
           0: [1],
       }

    class_dim = 768
    patch_size = 2
    num_blocks = 19
    dim = int(64*num_blocks)
    hidden_scale = 4.0
    num_heads = num_blocks
    attn_type = "softmax_flash"
    MLP_type = "swiglu" # gelu or swiglu
    device = "gpu"
    # [Option A] One wandb run name per arm, e.g. ..._shift1.0 and ..._shift2.0
    wandb_name = f"optionA_finetune512_shift{time_shift}"
    wandb_log_gradients = False # Turn this off to prevent wandb from hogging gpu memory (illegal memory accesses will occur when memory usage isn't maximum)
    log_steps = 10
    # [Option A] Your fine-tuning subset (square 512x512 slice of
    # gmongaras/CC12M_and_Imagenet21K_Recap_Highqual_512) and its bucket index from
    # src/create_indices.py. Both runs must use exactly the same files.
    bucket_indices_path = "data/bucket_indices_512_ft.npy"
    data_parquet_folder = "data/ft_512_subset"
    # [Option A] Stage 2 settings: 512 max res, RoPE scale relative to the 256 pretraining.
    # Do not change max_res_orig: it sets the RoPE interpolation the checkpoint was trained with.
    max_res = 512 # Max res in pixel space, not latent space
    max_res_orig = 256
    # The original paper used 0.464 because 0.464*0.464*0.464 ~= 0.1 for three parts.
    # We want to mask about 10% of the time. Since there's only one pooled, that's just 0.1
    # and since there's two parts to the big embedding, that would be about 0.316
    null_prob_pooled = 0.1
    null_prob_gemma = 0.316
    null_prob_bert = 0.316
    # [Option A] Fine-tuning LR. Pretraining used 1e-4 at an effective batch of ~480;
    # with batch 32 and a pretrained model, 1e-5 is a safer starting point (2e-5 at most).
    lr = 1e-5
    use_lr_scheduler = False
    # [Option A] EMA must be able to move within a 4k-step run.
    # Memory ~ ema_update_freq / (1 - ema_decay) steps: 100/0.01 = 10,000 (old) vs 10/0.005 = 2,000 (new).
    # Evaluate both the EMA weights (model_ema_*.pkl) and the raw weights (model_*.pkl).
    ema_update_freq = 10
    ema_decay = 0.995
    # [Option A] Warmup now counts from the start of the fine-tune (see model_trainer.py)
    warmup_steps = 250
    checkpoint_MLP = True
    checkpoint_attn = True
    positional_encoding = "RoPE2d" # "absolute" or "RoPE" or "NoPE" or "RoPE2d" or "RoPE2dV2"
    kv_merge_attn = False
    qk_half_dim = False
    text_loss_weight = 0.0 # Zero for no text loss
    # [Option A] New wandb run, fresh AdamW state, and a fresh warmup for the fine-tune.
    # Set all three back to False only when RESUMING one of your own fine-tune checkpoints.
    reset_wandb = True
    reset_optim = True
    reset_scheduler = True

    # [Option A] Each save writes model (5 GB) + EMA (5 GB) + optimizer (10 GB) = ~20 GB.
    # 1000 -> 4 saves per run (~80 GB per run). Delete optim_*.pkl from finished runs if space is short.
    numSaveSteps = 1000
    saveDir = f"models/optionA_finetune512_shift{time_shift}"

    # [Option A] Start both runs from the same pretrained checkpoint (step 675,000):
    #   model_675000s.pkl       - the raw ("fast") training weights. Download it from the
    #                             checkpoint's Hugging Face page (only the EMA file is local now).
    #   model_ema_675000s.pkl   - the EMA weights, used to initialize the new EMA copy.
    # Alternative if you can't download the raw weights: set loadFile to the EMA file too.
    # optimFile/schedulerFile/scalerFile are not needed because the optimizer, scheduler and
    # grad scaler are reset for the fine-tune.
    # To RESUME a fine-tune: point loadDir to saveDir, use your latest *_<step>s files, and
    # set reset_wandb/reset_optim/reset_scheduler = False.
    loadModel = True
    loadDir = "models/datav3_attempt5_8GPU_SoftFlash_RoPE2d_2AccSteps_40batchsize_stage2"
    loadFile = "model_675000s.pkl"
    load_ema_file = "model_ema_675000s.pkl"
    loadDefFile = "model_params_675000s.json"
    optimFile = None
    schedulerFile = None
    scalerFile = None



    ### Model Creation
    model = diff_model(
        inCh=inCh,
        class_dim=class_dim,
        patch_size=patch_size,
        dim=dim,
        hidden_scale=hidden_scale,
        num_heads=num_heads,
        attn_type=attn_type,
        MLP_type=MLP_type,
        num_blocks=num_blocks,
        checkpoint_MLP=checkpoint_MLP,
        checkpoint_attn=checkpoint_attn,
        positional_encoding=positional_encoding,
        max_res_orig=max_res_orig,
        max_res=max_res,
        update_max_res=True,
        kv_merge_attn=kv_merge_attn,
        qk_half_dim=qk_half_dim,
        text_loss=(text_loss_weight > 0.0),
        device=device,
    )

    # Optional model loading
    if loadModel == True:
        model.loadModel(loadDir, loadFile, loadDefFile)

    # [Option A] Absolute end step = checkpoint step (675,000 from the params json) + fine-tune length
    totalSteps = model.start_step + finetune_steps
    print(f"[Option A] time_shift={time_shift}  start_step={model.start_step}  totalSteps={totalSteps}")

    # Train the model
    trainer = model_trainer(
        diff_model=model,
        batchSize=batchSize,
        accumulation_steps=accumulation_steps,
        totalSteps=totalSteps,
        lr=lr,
        ema_update_freq=ema_update_freq,
        ema_decay=ema_decay,
        warmup_steps=warmup_steps,
        use_lr_scheduler=use_lr_scheduler,
        saveDir=saveDir,
        numSaveSteps=numSaveSteps,
        null_prob_pooled=null_prob_pooled,
        null_prob_gemma=null_prob_gemma,
        null_prob_bert=null_prob_bert,
        text_loss_weight=text_loss_weight,
        load_ema_file=None if loadModel==False or load_ema_file==None else loadDir+os.sep+load_ema_file,
        optimFile=None if loadModel==False or optimFile==None else loadDir+os.sep+optimFile,
        schedulerFile=None if loadModel==False or schedulerFile==None else loadDir+os.sep+schedulerFile,
        scalerFile=None if loadModel==False or scalerFile==None else loadDir+os.sep+scalerFile,
        use_amp=True,
        wandb_name=wandb_name,
        wandb_log_gradients=wandb_log_gradients,
        reset_wandb=reset_wandb,
        reset_optim=reset_optim,
        log_steps=log_steps,
        device=device,
        loader_to_model_gpu = loader_to_model_gpu,
        bucket_indices_path = bucket_indices_path,
        data_parquet_folder = data_parquet_folder,
        max_res=max_res,
        # [Option A] New arguments
        time_shift=time_shift,
        reset_scheduler=reset_scheduler,
    )
    trainer.train()





if __name__ == '__main__':
    train()
