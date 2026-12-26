
def get_config():
   return  {
        "batch_size": 8,
        "seq_len": 128,
        "stride": 2,
        "num_epochs": 10,
        "grad_accumulation_steps": 4,
        "experiment_name": "gpt2_experiment",
        "num_workers": 0,
        "lr": 3e-4,
        "min_learning_rate": 3e-5,
        "warmup_steps": 10
    }