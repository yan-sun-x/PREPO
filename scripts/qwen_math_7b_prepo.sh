set -x

export VLLM_ATTENTION_BACKEND=XFORMERS

GPU_NUM=32
GPU_PER_NODE=8
NNODES=$((GPU_NUM/GPU_PER_NODE))
train_files="['./data/dapo_math/train.parquet', 'data/lighteval-math/train.parquet']"
test_files="['./data/math500/test.parquet','./data/aime2024/test.parquet', './data/aime2025/test.parquet', 'data/olympiadbench/test.parquet']"
project_name='prepo'
mkdir -p data-log/$project_name
experiment_name='qwen_math_7b_prepo'

python -u -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_files="$train_files" \
    data.val_files="$test_files" \
    data.train_batch_size=1280 \
    +data.dynamic_low_to_high_ppl=True \
    +data.real_train_batch_size=256 \
    +actor_rollout_ref.actor.relative_entropy=True \
    data.val_batch_size=8 \
    data.max_prompt_length=1536 \
    data.max_response_length=2560 \
    actor_rollout_ref.model.path=Qwen/Qwen2.5-Math-7B\
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=64 \
    actor_rollout_ref.actor.user_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=4096 \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.kl_loss_coef=0.00 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.actor.entropy_coeff=0.0 \
    actor_rollout_ref.rollout.max_num_batched_tokens=4096 \
    actor_rollout_ref.rollout.log_prob_usedynamic_bsz=True \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=4096 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.7 \
    actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.rollout.seed=42 \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=4096 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.rollout.val_kwargs.n=4 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.rollout.val_kwargs.top_p=0.7 \
    actor_rollout_ref.rollout.val_kwargs.temperature=1 \
    algorithm.kl_ctrl.kl_coef=0.000 \
    trainer.critic_warmup=0 \
    trainer.logger=['console','wandb','tensorboard'] \
    trainer.project_name=$project_name \
    trainer.experiment_name=$experiment_name \
    trainer.n_gpus_per_node=$GPU_PER_NODE \
    trainer.nnodes=$NNODES \
    trainer.default_local_dir=log/$project_name/$experiment_name/ckpt \
    trainer.input_data_dir=log/$project_name/$experiment_name/input \
    trainer.output_data_dir=log/$project_name/$experiment_name/output \
    trainer.save_freq=50 \
    trainer.test_freq=10 \
    +trainer.val_before_train=False \
    +trainer.max_steps=1001 \
    trainer.total_epochs=2000 \
    | tee log/$project_name/$experiment_name.log