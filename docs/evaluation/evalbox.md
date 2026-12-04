## How to run the Eval Box

Choose the Evaluation-Box config and the checkpoint ID to evaluate:
```
asp_eval_box_prepare_data --config-name dev_box
asp_eval_box_run --config-name dev_box checkpoint_run_id=49180
asp_eval_box_collect_results --config-name dev_box
```

The above command finetunes the pretrained checkpoint with Run ID 49180 on each finetuning CONFIG listed in dev_box.yaml. Each finetuning config must point to a dataset and set the model and hardware in its defaults (e.g. `/model/unet_b_lw_dec@model` and `/hardware/1gpu12cpu@hardware`), along with all other parameters for finetuning. The box does not pass a model or hardware config to the jobs.

### Box config keys

| Key | Description |
|---|---|
| `walltime` | Required. Slurm `--time` of every job, e.g. `"12:59:00"` or `"3-00:00:00"` |
| `default_hardware` | Hardware config used to request CPUs and GPUs from the scheduler. A task's `hardware` overrides it. The job itself runs with the hardware of its finetuning config, so keep the two the same |
| `folds` | Folds to finetune each task on, one job per fold, passed as `data.fold`. Can also be set per task. Without it each task runs the fold of its config |
| `test_checkpoint` | `best` or `last`, passed to every job. Without it each finetuning config's own `test_checkpoint` is used |
| `script` | Entry point to run instead of the default, e.g. `asp_attentive_probe`. Can also be set per task |

### Environment Variable 

Submitting jobs to HPCs often involve some environment setup. The ```ASPARAGUS_EVAL_BOX_ENV_CMD``` is a flexible Environment Variable that can contain multiple lines of environment setup. It will be run in the beginning of any job started using the eval box. For example, loading a conda environment could look like this ```ASPARAGUS_EVAL_BOX_ENV_CMD="source ~/miniconda3/etc/profile.d/conda.sh ; conda activate asparagus "```. And, if required, additional module loads or similar could be appended, as long as each line is separated by " ; ".

### Slurm

For Slurm (currently only supported scheduler) the Eval Box will automatically populate a job script ```submit_slurm.sh``` for each downstream task and submit them individually.

By default the ```submit_slurm.sh``` looks something like this but can and should be adapted if e.g. certain nodes should be selected or avoided:
```bash
#!/bin/bash 
sbatch <<EOT
#!/bin/bash
#SBATCH --job-name=EvalBox
#SBATCH --ntasks=1 
#SBATCH --cpus-per-task=$1
#SBATCH -p gpu --gres=gpu:$2
#SBATCH --time=$5
#SBATCH --mem=30GB
#SBATCH --exclude=hendrixgpu06fl,hendrixgpu09fl,hendrixgpu10fl,hendrixgpu17fl,hendrixgpu18fl,hendrixgpu19fl

nvidia-smi
$3
$4
EOT
```

Using the example in the top $1 and $2 are read from the hardware config (12 CPUs and 1 GPU, respectively). $3 is read from the ```ASPARAGUS_EVAL_BOX_ENV_CMD``` environment variable to set up your environment (see [Enviroment Variable](#environment-variable)).  $4 is the Asparagus training command and $5 is the box config's `walltime`. The eval box will automatically select the appropriate one and populate it with the contents of the finetuning config.
